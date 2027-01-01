#include "model/inkling2/share.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <ranges>
#include <stdexcept>
#include <utility>

#include "kernels/attention/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "model/inkling2/expert_forms.h"
#include "model/inkling2/lists.h"
#include "model/inkling2/prompt.h"
#include "model/settings.h"
#include "mqb/blocks/gpu_state.h"
#include "mqb/blocks/row_moves.h"
#include "mqb/loader/load.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/serve/rooms.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::inkling2 {
namespace {
using common::ExpertFpFormat;
using mqb::blocks::allocate, mqb::blocks::gpu_state::bytes, mqb::blocks::zero;

// One expert's gate and up, `inter` of its width, as s4 blocks (experts/prompt_int8_shared.cl): a 136-word tile a 16 columns and
// 64 k, then the outer scale.
size_t s4_expert_bytes(uint32_t inter) {
  return (size_t(2 * inter / 16) * (D::hidden / 64) * 136 + 1) * kWord;
}

ScratchOf<size_t> scratch_sizes(const Part& p, uint32_t inter, size_t m) {
  ScratchOf<size_t> s;
  s.residual = m * D::hidden * 6 * kF32;
  s.block_bank = m * D::hidden * (D::layers / D::block_layers + 1) * kF32;
  s.messages = m * (D::core_end - D::core_start) * 4 * D::hidden * kF32;
  s.controller = m * (D::hidden * 12 * kF32 + 3 * D::controller_rank * kBf16);
  s.inputs = m * 3 * D::hidden * kBf16;
  s.projections = m * (2 * p.q_n() + p.rel_n() + 64) * kF32;
  s.full_taps = m * 2 * 64 * kF32;
  s.attention_parts = m * p.q_heads() * kPartitions * (D::head_dim + 2) * kF32;
  s.attn_output = m * p.q_n() * kBf16;
  s.routes = m * D::visit_count * 32 * kWord;
  s.expert_union = m * D::top_k * 2 * kWord;
  s.expert_hidden = m * D::top_k * inter * kBf16;
  s.expert_output = m * D::top_k * D::hidden * kF32;
  s.pending_conv = m * D::visit_count * 2 * (p.kv_n() + D::hidden) * kF32;
  s.logits = m * D::head_rows * kF32;
  s.argmax_parts = m * Share::best_id(1).part_row();
  s.head_scratch = mqb::blocks::CandidateHead{.K = D::hidden, .N = D::head_rows}.scratch_bytes();
  return s;
}

PromptOf<size_t> prompt_sizes(const D& d, const Part& p, uint32_t inter, const Shape& shape) {
  const size_t m = shape.prompt_rows, pairs = m * D::top_k;
  // each expert's sorted rows pad to whole tiles
  const size_t sorted = (pairs + D::experts * (kPromptExpertTile - 1) + kPromptExpertTile - 1) / kPromptExpertTile *
                        kPromptExpertTile;
  constexpr size_t widest = 2 * size_t(D::hidden);   // the widest K a prompt linear reads: the controllers'
  PromptOf<size_t> s;
  s.residual = 6 * m * D::hidden * kF32;
  s.block_bank = (D::layers / D::block_layers) * m * D::hidden * kF32;
  s.messages = 4 * m * D::hidden * kF32;
  s.controller = m * (12 * D::hidden * kF32 + 3 * D::controller_rank * kBf16);
  s.inputs = 3 * m * D::hidden * kBf16;
  s.projections = m * (2 * p.q_n() + p.rel_n() + 64) * kF32;
  s.conv = 2 * m * (p.kv_n() + D::hidden) * kF32;
  s.full_taps = 2 * m * 64 * kF32;
  s.attention = m * p.q_n() * kBf16;
  s.linear_slab = 4 * size_t(D::hidden) * kPromptSlab * kBf16;   // a whole q product's columns on one card
  s.linear_tail_input = 256 * widest * kBf16;
  s.linear_tail_output = 256 * kPromptSlab * kF32;
  s.route_logits = m * D::experts * kF32;
  s.routes = m * 32 * kWord;
  s.expert_counts = D::experts * (m / kPromptExpertTile) * kWord;
  s.expert_header = (4 + D::experts + 1) * kWord;
  s.expert_rows = sorted * kWord;
  s.expert_pairs = pairs * kWord;
  s.expert_items = (sorted / kPromptExpertTile) * 4 * kWord;
  s.expert_inputs = sorted * D::hidden * kBf16;
  s.expert_hidden = sorted * inter * kBf16;
  s.expert_output = sorted * D::hidden * kF32;
  if (shape.forms.int8(ProductKind::Attention)) {
    using namespace mqb::prefill;
    // where the glue writes its streams' rows itself, the three of them lie one after another
    const bool glue = fp32_op(kInkMix, !p.split()) || fp32_op(kInkCtrl, !p.split());
    s.int8_rows = m * (glue ? std::max<size_t>(D::q_n, 3 * D::hidden) : D::q_n);
    s.int8_scales = p.split() ? m * (D::hidden / 64) * kF32 : m * (glue ? 3 : 1) * kF32;
    if (fp32_op(kInkWo, !p.split())) s.int8_f32 = m * D::q_n * kF32;
  }
  if (p.split()) {
    s.sum_part = m * D::hidden * (kF32 + kBf16);   // the fp32 rows, then the form they cross in
    s.sum_landing = 2 * (p.cards - 1) * m * D::hidden * kBf16;   // two landings of every other card's rows
  }
  s.image = shape.images() / shape.lanes * StateLayout(d, p, 1).bytes();
  return s;
}

}  // namespace

StateLayout::StateLayout(const D& d, const Part& part, uint32_t cards) {
  const size_t heads = size_t(cards) * part.kv_n();
  const std::array<size_t, kTensors> size{
      d.window_visits * kWindowRows * heads * kBf16,  d.window_visits * kWindowRows * heads * kBf16,
      D::visit_count * kHistory * heads * kF32,       D::visit_count * kHistory * heads * kF32,
      size_t(D::visit_count) * kHistory * D::hidden * kF32, size_t(D::visit_count) * kHistory * D::hidden * kF32};
  for (uint32_t t = 0; t < kTensors; ++t) begin[t + 1] = begin[t] + size[t];
}

Shape shape_of(const CopyAsk& ask, uint32_t cards) {
  const bool own = ask.drafter == mqb::speculation::kDSpark;
  const Lists lists = lists_of(ask.kv == KvForm::Int8, mqb::andermatt::lists_ask(ask, kInkling2, cards));
  mqb::prefill::Cut cut = mqb::prefill::cut_of(kInkling2, cards, ask.pass, ask.deterministic);
  return {.requests = ask.requests, .max_len = ask.max_len, .pool_pages = ask.pool_pages,
          .lanes = cut.lanes,
          .prompt_rows = ask.chunk_rows, .kv8 = ask.kv == KvForm::Int8,
          .forms = mqb::blocks::PromptForms::of(kInkling2, cards, ask.pass, ask.deterministic),
          .taps = own || !ask.taps.layers.empty(), .own_drafter = own,
          .trees = lists.has(Form::KeepTree), .step_rows = most_rows(lists.rows), .cut = std::move(cut)};
}

static mqb::speculation::TapRows tap_rows(const Shape& shape) {
  return shape.taps ? mqb::speculation::TapRows{kTapVisits, uint32_t(kTapVisits.size()), D::hidden} : mqb::speculation::TapRows{};
}
mqb::speculation::TappedSteps::Facts step_taps(const Shape& shape) {
  // a drafter's list may read kRows rows from the first one a request kept on
  return {.rows = tap_rows(shape), .most = shape.taps ? shape.step_rows : 0, .past = kRows - 1};
}
mqb::speculation::TappedPrompts::Facts prompt_taps(const Shape& shape) {
  // a visit's last launch leaves every row of a chunk beside the rows it writes for the next visit
  return {.rows = tap_rows(shape), .cut = shape.cut, .room = Units::room_of(shape), .every_row = true};
}

bool trees_built(const Part& p, bool kv8, const std::function<bool(const std::string&)>& built) {
  using common::ExpertFpFormat;
  const std::string rows = "_ROWS";
  std::vector<std::string> of{std::string(kernels::residual::kConvMix) + rows, std::string(p.split() ?
      kernels::residual::kTpConvMix : kernels::residual::kConvMix) + rows,
                              (p.split() ?
                                  std::string(kernels::attention::kTpPrepRelative) : std::string(kernels::attention::kPrepRelative) + "_FUSED") +
                                  (kv8 ? "_KV8" : "") + rows};
  for (const uint32_t m : kTreeRows) {
    for (const bool window : {true, false}) {
      const bool int8 = kv8 && !window;   // the rings are bf16
      of.push_back(p.split() ? kernels::attention::tp_step_window_rows(m, window,
          int8) : kernels::attention::step_window_rows(m, window, int8));
    }
    if (p.split()) continue;   // a card's part of a sum reads no neighbour
    of.push_back(kernels::linear::o_proj_conv_rows(m));
    for (const ExpertFpFormat f : {ExpertFpFormat::Nvfp4, ExpertFpFormat::Mxfp8}) of.push_back(kernels::experts::fp4_rows(m, f));
  }
  return built(mqb::blocks::RowMover::kKernel) &&
         std::ranges::all_of(kTreeRows, [&](uint32_t m) { return built(far_attention(p, m, kv8, true)); }) &&
         std::ranges::all_of(of, [&](const std::string& name) { return built(name + kTreeForm); });
}

std::array<Int8Linear, 6> int8_linears(const Part& p) {
  return {{{"attn.wq_du.weight", D::hidden, p.q_n()},
           {"attn.gate_attn.weight", D::hidden, p.q_n()},
           {"attn.wk_dv.weight", D::hidden, p.kv_n()},
           {"attn.wv_dv.weight", D::hidden, p.kv_n()},
           {"attn.wo_ud.weight", p.q_n(), D::hidden},
           {"attn.wr_du.weight", D::hidden, p.rel_n()}}};
}

mqb::mnemosyne::PoolRows pool_layout(const D& d, const Shape& shape, const Part& part) {
  using mqb::mnemosyne::RowOf;
  const size_t row = part.kv_n() * (shape.kv8 ? 1 : kBf16), scale = shape.kv8 ? part.kv_heads() * kBf16 : 0;
  return {shape.pool_pages * mqb::mnemosyne::kKvPage,
          {{.layers = d.full_visits, .tensors = {{RowOf::K, row}, {RowOf::V, row}, {RowOf::KScales, scale}, {RowOf::VScales, scale}}}},
          {{.holds = {RowOf::K}}, {.holds = {RowOf::V}}, {.holds = {RowOf::KScales}}, {.holds = {RowOf::VScales}}}};
}

Sizes sizes(const D& d, size_t loaded, const Shape& shape, const Part& part) {
  Sizes out;
  const mqb::experts::Facts experts = routed_of(d, shape.forms.int8(ProductKind::Experts));
  const uint32_t inter = mqb::experts::widest(experts, part.cards);
  out.lanes = shape.lanes;
  if (shape.forms.int8(ProductKind::Attention))
    for (const Int8Linear& w : int8_linears(part)) out.weights.prompt_int8 += D::layers * w.bytes();
  if (shape.forms.int8(ProductKind::Experts))
    for (uint32_t l = 0; l < D::layers; ++l)
      if (d.expert_format[l] == ExpertFpFormat::Nvfp4 && mqb::experts::lies(experts, l, part.cards).on(part.rank))
        out.weights.prompt_experts += D::experts * s4_expert_bytes(mqb::experts::widths(experts, l, part.cards).inter);
  const mqb::mnemosyne::PoolRows full = pool_layout(d, shape, part);
  out.kv = {full.bytes(0), full.bytes(1), full.bytes(2), full.bytes(3)};
  StateOf<size_t>& s = out.state;
  const size_t n = shape.requests;
  s.ring_k = s.ring_v = n * d.window_visits * kRing * part.kv_n() * kBf16;
  s.conv_k = s.conv_v = n * D::visit_count * kHistory * part.kv_n() * kF32;
  s.conv_attn = s.conv_mlp = n * D::visit_count * kHistory * D::hidden * kF32;
  s.page_table = n * mqb::mnemosyne::kv_pages(shape.max_len) * kWord;
  s.words = sizeof(Words);
  out.scratch = scratch_sizes(part, inter, shape.step_rows);
  out.scratch.last_rows = shape.requests * D::hidden * kBf16;
  if (shape.own_drafter) {
    out.scratch.own_draft = own_draft_bytes(shape.max_len);
    own_draft_state(s, d, shape, part);
  }
  out.prompt = prompt_sizes(d, part, inter, shape);
  using Group = mqb::serve::Rooms::Group;
  out.all = mqb::serve::Rooms(kInkling2, part.cards, shape.requests, shape.max_len, shape.pool_pages)
                .weights(loaded + bytes(out.weights))
                .once(Group::Kv, out.kv)
                .once(Group::State, out.state)
                .once(Group::Scratch, out.scratch)
                .each_lane(Group::Scratch, out.prompt)
                .taps(step_taps(shape), prompt_taps(shape))
                .memory();
  out.all.int8 = shape.forms.kinds;
  return out;
}

std::string far_attention(const Part& part, uint32_t rows, bool kv8, bool tree) {
  return kernels::attention::step_window_halves(rows <= kRows ? kRows : kStepRows, part.split(), kv8, tree);
}

Share::Share(l0::Context& c, const D& d, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const Shape& s, const Part& p)
    : ctx(c), desc(d), shape(s), part(p), full(pool_layout(d, s, p)),
      to_load_(table_of(loaded_, d, s.own_drafter, mqb::experts::residence(routed_of(d, false), p.rank, p.cards), {p.rank, p.cards}, std::move(checkpoint))),
      size(sizes(d, to_load_->bytes(mqb::loader::Place::Card), s, p)),
      weights(allocate<WeightsOf>(c, size.weights)), kv(allocate<KvOf>(c, size.kv)),
      state(allocate<StateOf>(c, size.state)), scratch(allocate<ScratchOf>(c, size.scratch)),
      experts(routed_of(d, s.forms.int8(ProductKind::Experts)), {p.rank, p.cards}) {
  mqb::loader::allocate(*to_load_, ctx);
  for (auto& [name, at] : to_load_->places()) {
    const std::string_view of = name;
    tensors_.emplace(of.starts_with("mtp:") && of != kFold ? of.substr(4) : of, at);
  }
  if (const auto fold = tensors_.find(std::string(kFold)); fold != tensors_.end()) {
    auto* const at = static_cast<std::byte*>(fold->second.at);
    tensors_.emplace("markov_head.fold.weight",
                     mqb::loader::Table::Placed{at, at + kFoldScales, kFoldBias, D::markov_rank, D::head_rows});
    tensors_.emplace("markov_head.fold.bias", mqb::loader::Table::Placed{at + kFoldBias, nullptr, size_t(D::head_rows) * kF32});
  }
  for (uint32_t i = 0; i < size.lanes; ++i) prompt.push_back(allocate<PromptOf>(ctx, size.prompt));
  step_taps = {ctx, inkling2::step_taps(shape)};
  prompt_taps = {ctx, inkling2::prompt_taps(shape)};
  words_host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sizeof(Words));
  pages_host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, size.state.page_table);
  std::construct_at(words_host->as<Words>());
  std::memset(pages_host->ptr(), 0, pages_host->size());
  auto list = l0::CmdList::immediate(ctx);   // what a request's first step reads of a state nobody wrote
  zero(list, kv);
  zero(list, state);
}

const void* Share::head_weight(const std::string& name, size_t first, size_t width) const {
  return static_cast<const float*>(weight(name)) + first * width;
}

View Share::view(uint32_t request) const {
  return {&card_words().own[request], request * ring_stride(), request * conv_kv_stride(), request * conv_h_stride(),
          state.page_table->as<uint32_t>() + size_t(request) * pages_a_request()};
}

mqb::blocks::CacheRows Share::cache(const Inkling2Visit& v, const View& view) const {
  if (!v.window) return mqb::blocks::cache_rows(full.layer(full_at(), 0, v.kv_slot));
  const size_t off = view.ring + size_t(v.kv_slot) * kRing * part.kv_n() * kBf16;
  return {at(state.ring_k, off), at(state.ring_v, off)};
}
std::array<void*, 4> Share::full_at() const { return {at(kv.full_k), at(kv.full_v), at(kv.full_k_scale), at(kv.full_v_scale)}; }

mqb::blocks::BestId Share::best_id(uint32_t rows) {
  const std::string argmax = kernels::head::argmax_rows(rows);
  return {.first = argmax, .second = argmax, .columns = D::head_rows};
}
mqb::blocks::BestIds Share::best_ids() { return {std::string(kernels::drafter::kHeadCandidates), D::head_rows, kBest}; }
mqb::blocks::CandidateHead Share::candidate_head() const {
  const std::string name = kRoot + "unembed.weight";
  return {.K = D::hidden, .N = D::head_rows, .head = weight(name), .scales = scales(name),
          .coarse = loaded_.model.coarse.ptr(), .select = std::string(kernels::drafter::kHeadCandidates)};
}

mqb::blocks::Matrix Share::matrix(const std::string& name) const {
  using Form = mqb::blocks::Matrix::Form;
  const auto& w = tensor(name);
  return {.form = w.scales ? Form::Int8 : Form::Bf16, .K = w.K, .N = w.N, .data = weight(name),
          .scales = w.scales ? scales(name) : nullptr};
}

void Share::linear(const Into& into, const std::string& name, uint32_t rows, const void* input, void* output) {
  using mqb::blocks::StepFacts;
  const mqb::blocks::Matrix w = matrix(name);
  // The full visits' 64-column tap projections take the one-row kernel at every width, their K split.
  const StepFacts::OneRow taps{.always = StepFacts::kEveryList, .input_split = kernels::linear::kTapKSplit};
  mqb::blocks::StepProduct{.w = w, .facts = {.one_row = w.N == kernels::linear::kTapColumns ? taps : StepFacts::OneRow{},
                                             .tiling = kernels::linear::bf16_tiling(w.N)}, .list = {.rows = rows}}
      .record(kernels, into, input, output);
}

void Share::loaded() {
  to_load_.reset();
  if (weights.prompt_int8) rotate_linears();
  if (weights.prompt_experts) rotate_experts();
  place_experts();
  if (shape.own_drafter) upload_own_draft(*this);
}

// The int8 pass's linears rotated and quantised again, from the int8 weights the decode lists read (linear/prompt_int8_rot256.cl).
void Share::rotate_linears() {
  auto list = l0::CmdList::immediate(ctx);
  const Into into{list};
  auto* to = weights.prompt_int8->as<std::byte>();
  list.fill(to, 0, weights.prompt_int8->size());   // the columns past N
  for (uint32_t l = 0; l < D::layers; ++l)
    for (const Int8Linear& w : int8_linears(part)) {
      const std::string name = inkling2_layer_prefix(l) + w.name;
      contract_assert(tensor(name).K == w.K && tensor(name).N == w.N && tensor(name).scales != nullptr);
      launch(into, "linear_prompt_int8_rot256_K" + std::to_string(w.K), "linear_prompt_int8_rot256_weight", 16, w.N, 1, weight(name), scales(name), to,
             to + size_t(w.K) * w.columns(), w.columns());
      using mqb::blocks::Matrix;
      turned.emplace(name, Matrix{.form = Matrix::Form::Words, .K = w.K, .N = w.N, .data = to, .scales = to + size_t(w.K) * w.columns(),
                                  .of = w.columns(), .hadamard = mqb::blocks::RotatedRows::kShort});
      to += w.bytes();
    }
}

mqb::experts::Facts routed_of(const D& d, bool int8) {
  mqb::experts::Facts of{.experts = D::experts, .chosen = D::top_k, .hidden = D::hidden, .inter = D::inter, .int8 = int8};
  for (const ExpertFpFormat f : d.expert_format) of.layers.push_back(&expert_form(f));
  return of;
}

void Share::place_experts() {
  std::vector<mqb::experts::Routed::Slots> layers;
  for (uint32_t l = 0; l < D::layers; ++l) {
    const std::string mlp = inkling2_layer_prefix(l) + "mlp.";
    const bool here = experts.here(l);
    layers.push_back({.up = here ? weight(mlp + "experts.w13_weight") : nullptr, .down = here ? weight(mlp + "experts.w2_weight") : nullptr,
                      .up8 = s4_experts[l], .bias = weight(mlp + "gate.bias")});
  }
  experts.placed(ctx, {}, layers);
}

// The NVFP4 layers' gate and up rotated and quantised to s4 (a step every kPrefillExpertS4Step k), from the blocks the
// decode lists keep reading.
void Share::rotate_experts() {
  auto list = l0::CmdList::immediate(ctx);
  const Into into{list};
  auto* to = weights.prompt_experts->as<std::byte>();
  for (uint32_t l = 0; l < D::layers; ++l) {
    if (desc.expert_format[l] != ExpertFpFormat::Nvfp4 || !experts.here(l)) continue;
    const uint32_t inter = experts.widths(l).inter;
    launch(into, "linear_prompt_int8_rot256_K" + std::to_string(D::hidden), "linear_prompt_int8_rot256_weight_int4", 16, 2 * inter, D::experts,
           weight(inkling2_layer_prefix(l) + "mlp.experts.w13_weight"), to, 2 * inter, kernels::experts::kPromptSharedS4Step);
    s4_experts[l] = to;
    to += size_t(D::experts) * s4_expert_bytes(inter);
  }
}

}  // namespace model::inkling2
