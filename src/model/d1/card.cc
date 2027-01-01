#include "model/d1/card.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "common/bf16.h"
#include "common/json.h"
#include "kernels/attention/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "model/d1/int8_export.h"
#include "model/d1/tensors.h"
#include "model/settings.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"
#include "l0/cmdlist.h"
#include "l0/launches.h"
#include "mqb/blocks/control.h"
#include "mqb/blocks/linear.h"
#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/gemm.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/inputs.h"

namespace model::d1 {

using mqb::prefill::arg_val;
using mqb::prefill::GemmBatch;
using mqb::prefill::PtrArg;
using mqb::blocks::Endings;
using mqb::blocks::Operand;

namespace {
uint32_t pad256(uint32_t n) { return (n + 255) / 256 * 256; }
// The rows one launch of the head takes: a request that asks more has further launches.
constexpr uint32_t kHeadRows = 256;
}  // namespace

// The layer linears as their launches read them, whole tiles of 256 columns.
struct Card::Layer {
  mqb::blocks::Matrix mix_in, mix_out, w13, w2;
};

// The logits of a run's head rows as they come off the card, and as they are handed back.
struct Card::Head {
  struct Batch {
    uint32_t rows = 0, ldc = 0;
    const float* sums = nullptr;   // [rows][ldc], host memory
  };
  std::vector<Batch> batches;
  std::vector<uint32_t> column;       // of each logit handed back, in its row
  std::vector<uint32_t> per_row;      // the logits a head row hands back
  std::vector<uint16_t> logits;
};

std::vector<uint32_t> set_spans(std::span<const int32_t> sets, uint32_t rows) {
  std::vector<uint32_t> span(size_t(rows) * 2, 0);
  for (uint32_t r = 0; r < rows;) {
    uint32_t e = r + 1;
    if (sets.empty() || sets[r] < 0) {   // a state row sees every row
      span[2 * r + 1] = rows;
      r = e;
      continue;
    }
    while (e < rows && sets[e] == sets[r]) ++e;
    for (uint32_t t = r; t < e; ++t) {
      span[2 * t] = r;
      span[2 * t + 1] = e;
    }
    r = e;
  }
  return span;
}

Card::Card(l0::Context& ctx, const std::string& snapshot, mqb::prefill::Pass pass, uint32_t rows)
    : ctx_(ctx),
      d_(model::lfm3_desc(mqb::loader::read_json(mqb::loader::resolve_snapshot(snapshot) + "config.json"))),
      forms_(mqb::blocks::PromptForms::of(kD1, 1, pass)),
      rows_(pad256(rows)),
      kc_(ctx) {
  static_assert(kRunRows == kernels::window_text::kRows);
  if (d_.hidden != kernels::window_text::kHidden || d_.qkvg_n() != kernels::window_text::kQkvN || d_.window !=
      kernels::window_text::kWindow)
    throw std::runtime_error("d1: the kernels are built for d1-Omni-2B's widths");
  const uint32_t H = d_.hidden, I = d_.inter;
  const std::string dir = mqb::loader::resolve_snapshot(snapshot);
  const bool int8 = forms_.int8(ProductKind::Linears);   // the linears lie in our export
  const Sizes sizes{.d = d_, .int8 = int8};
  const auto fill = [&](mqb::loader::Table table, const char* name) {
    mqb::loader::Table* const tables[] = {&table};
    l0::Context* const cards[] = {&ctx_};
    mqb::loader::load(tables, cards, {.name = name, .cache = {}});
    weight_bytes_ += table.bytes(mqb::loader::Place::Card);
  };
  fill(table_of(w_, sizes, mqb::loader::Checkpoint::open(dir)), "d1");
  if (int8) {
    const std::string folder = mqb::loader::resolve_snapshot(int8_source(d_).export_repo, kInt8File);
    check_int8_export(folder + kInt8File, d_);
    fill(int8_table_of(w_, sizes, mqb::loader::Checkpoint::open(folder)), "d1's int8 linears");
  }
  const auto lin = [&](const mqb::loader::Slot& s, uint32_t K, uint32_t N) {
    using mqb::blocks::Matrix;
    if (!int8) return Matrix{.form = Matrix::Form::Dense, .K = K, .N = pad256(N), .data = s.ptr()};
    return Matrix{.form = Matrix::Form::Words, .K = K, .N = pad256(N), .data = s.ptr(),
                  .scales = s.as<uint8_t>() + size_t(up1024(K)) * up1024(N), .of = up1024(N), .hadamard = mqb::blocks::kRotation};
  };
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const Linears& s = w_.layers[l].linears;
    const bool conv = d_.kinds[l] == model::Lfm3Layer::Conv;
    layers_.push_back({.mix_in = lin(s.mix_in, H, conv ? 3 * H : d_.qkvg_n()), .mix_out = lin(s.mix_out, conv ? H : d_.q_n(), H),
                       .w13 = lin(s.w13, H, 2 * I), .w2 = lin(s.w2, I, H)});
  }
  ctrl_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Shared, sizeof(mqb::blocks::Control));
  std::memset(ctrl_->ptr(), 0, ctrl_->size());

  b_ = mqb::blocks::allocate(ctx_, rows_of(d_, forms_, rows_));
}

Card::~Card() = default;

mqb::blocks::PromptProduct Card::product(const mqb::blocks::Matrix& w, uint32_t C, const l0::Mem& x) const {
  const auto at = [](const mqb::blocks::Buffer& m) { return m ? m->ptr() : nullptr; };
  mqb::blocks::ProductFacts facts;
  // linear_prompt_bf16_short up to C x ld = 2^20 outputs, linear_prompt_bf16 past it: over the whole N with no dequant linear_prompt_bf16 wins far
  // below kPfSmallMaxRows (lfm3_kernels_test --bench-linears, card 0, us small / linear_prompt_bf16: gate||up 125 / 139 at 64
  // rows, 246 / 140 at 128, 1706 / 484 at 1024; conv in_proj 41 / 70 at 128, 82 / 65 at 200; out_proj and down
  // (ld 2048) small to 512 rows, 34 / 62 and 134 / 220, linear_prompt_bf16 from 768, 115 / 58 and 506 / 207;
  // q||k||v||gate alone turns at 200, 73 / 52, and keeps the small tile to 315 rows). Bitwise the same either way.
  facts.dense.small_most = std::min(mqb::prefill::kPfSmallMaxRows, (1u << 20) / w.N);
  // over int8 rows the sums stored as bf16 for the conv, the attention prep and the sandwich: half the bytes written and read, the
  // same words those readers make of fp32 sums
  facts.turned = mqb::blocks::Sums::Bf16;
  facts.quantiser = kernels::linear::quant_fma_variant(w.K);
  facts.grouped = true;   // a wave reads a weight column block once for 8 row blocks
  facts.split = at(b_.sk);   // w2 at 256 rows is 16 work-groups on 32 cores
  // R_K's signs for the K turned
  const mqb::loader::Slot& signs = up1024(w.K) == up1024(d_.hidden) ? w_.signs_hidden : w_.signs_inter;
  return Product::of(forms_, ProductKind::Linears, w, C, {.bf16 = x.ptr(), .values = at(b_.xq), .scales = at(b_.xs), .signs = signs.ptr()}, facts);
}

void Card::linear(Product p, uint32_t C, l0::Mem& out, bool gated) {
  if (gated) p.gate = mqb::prefill::silu_gate(*cx_, kc_, C, p.without_table());
  p.record(mqb::prefill::block_kernels(kc_), mqb::prefill::block_launches(*cx_), C, pad256(C), out.ptr());
}

RowsOf<size_t> rows_of(const model::Lfm3Desc& d, const mqb::blocks::PromptForms& forms, uint32_t rows) {
  using mqb::blocks::Matrix, mqb::blocks::Operand;
  const bool int8 = forms.int8(ProductKind::Linears);
  // the widest linear's rows: w2's
  const Operand::Bytes turned = Operand::bytes(forms.rows_of(ProductKind::Linears, Matrix::Form::Words), pad256(rows), d.inter);
  const size_t R = pad256(rows), H = d.hidden, V = pad256(d.vocab);
  return {.ids = R * 4,
          .resid = R * H * 2,
          .x = R * H * 2,
          .part = R * 3 * H * 4,   // in_proj's 6144 columns, the widest fp32 output
          .y = R * H * 2,
          .h = R * d.inter * 2,
          .aq = R * d.q_n() * 2,
          .k = R * d.kv_n() * 2,
          .v = R * d.kv_n() * 2,
          .gate = R * d.q_heads * 4,
          .span = R * 8,
          .seg = R * 16,
          .sumsq = size_t(kernels::window_text::kG) * kRunRows * 4,
          .xq = turned.values,
          .xs = turned.scales,
          .sk = int8 ? mqb::blocks::Int8Product::kSplitBytes : 0,
          .head_idx = (size_t(kHeadRows) + d.vocab) * 4,
          .head_x = size_t(kHeadRows) * H * 2,
          .head_w = V * H * 2,
          .logits = size_t(kHeadRows) * V * 4};
}

static FamilyCard::Memory memory_of(const model::Lfm3Desc& d, const mqb::blocks::PromptForms& forms, uint32_t rows, size_t weights) {
  return {.weights = weights, .scratch = mqb::blocks::gpu_state::bytes(rows_of(d, forms, rows)), .int8 = forms.kinds};
}
FamilyCard::Memory Card::memory() const { return memory_of(d_, forms_, rows_, weight_bytes_); }

FamilyCard::Memory Card::plan(const model::Lfm3Desc& d, mqb::prefill::Pass pass, uint32_t rows) {
  Weights w;
  const mqb::blocks::PromptForms forms = mqb::blocks::PromptForms::of(kD1, 1, pass);
  const Sizes sizes{.d = d, .int8 = forms.int8(ProductKind::Linears)};
  size_t weights = table_of(w, sizes, nullptr).bytes(mqb::loader::Place::Card);
  if (sizes.int8) weights += int8_table_of(w, sizes, nullptr).bytes(mqb::loader::Place::Card);
  return memory_of(d, forms, rows, weights);
}

// ---- the prompt units -------------------------------------------------------------------------------------------------

mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  cx_.emplace(ctx_, *prompt.compute);
  return *this;
}
mqb::prefill::Room Card::room(mqb::prefill::Pass) const { return {.rows = rows_, .requests = kD1.requests_a_card, .sets = true, .reads = true}; }

template <class T>
T* Card::stage(size_t n) {
  host_.push_back(std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, std::max<size_t>(n, 1) * sizeof(T)));
  return host_.back()->as<T>();
}

void Card::begin(const mqb::prefill::Plan&, std::span<const mqb::prefill::Run> runs) {
  dropped();
  runs_ = runs;
}
void Card::dropped() {
  runs_ = {};
  heads_.clear();
  host_.clear();
}
void Card::head(uint32_t) { throw std::logic_error("d1: it writes no ids, so a prompt of it has no next one"); }

// A chunk is one unit: its rows staged, then every layer.
bool Card::unit(const mqb::prefill::Chunk& chunk, uint32_t, At&) {
  const uint32_t H = d_.hidden, M = kRunRows, G = kernels::window_text::kG, C = chunk.rows;
  const bool segs = chunk.parts.size() > 1;
  uint32_t* const span = stage<uint32_t>(size_t(C) * 2);
  uint32_t* const seg = segs ? stage<uint32_t>(size_t(C) * 4) : nullptr;
  uint32_t state = 0;   // of a lone run
  for (const mqb::prefill::Part& p : chunk.parts) {
    const mqb::prefill::Run& run = runs_[p.run];
    if (p.pos != 0 || p.rows != run.ids.size()) throw std::logic_error("d1: a run lies in one chunk, from its first row on");
    const std::vector<uint32_t> sees = set_spans(run.sets, p.rows);
    for (size_t i = 0; i < sees.size(); ++i) span[size_t(p.row0) * 2 + i] = sees[i] + p.row0;
    state = run.sets.empty() ? p.rows : uint32_t(std::ranges::find_if(run.sets, [](int32_t n) { return n >= 0; }) - run.sets.begin());
    for (uint32_t r = p.row0; segs && r < p.row0 + p.rows; ++r) {
      const uint32_t row[4] = {p.row0, p.row0 + p.rows, p.row0 + state, 0};
      std::ranges::copy(row, seg + size_t(r) * 4);
    }
  }
  cx_->copy(b_.ids->ptr(), chunk.ids, size_t(C) * 4);
  cx_->copy(b_.span->ptr(), span, size_t(C) * 8);
  if (segs) cx_->copy(b_.seg->ptr(), seg, size_t(C) * 16);
  auto* ctrl = ctrl_->as<mqb::blocks::Control>();   // one chunk is in flight at a time
  ctrl->pos = 0;
  ctrl->n_active = C;

  auto go = [&](const std::string& v, const char* e, uint32_t gx, uint32_t gy, uint32_t gz,
                std::initializer_list<mqb::prefill::KernelArg> args) { cx_->launch(kc_(v, e), gx, gy, gz, args); };
  // a step that leaves the rows `x` of the product behind it, by the one of its kernels that does: `args`, where the rows go, `more`
  auto leave = [&](const Endings& step, const Operand& x, mqb::blocks::ArgList args, const mqb::blocks::ArgList& more = {}) {
    x.out(args, C);
    args.more(more.all());
    const mqb::blocks::Ending& e = x.of(step);
    mqb::blocks::run_list(mqb::prefill::block_kernels(kc_), mqb::prefill::block_launches(*cx_), {e.binary, e.entry, 0, e.groups, C}, args.all());
  };
  // a SEGS build's launch: `args`, then the row table
  auto go_seg = [&](const std::string& v, const char* e, uint32_t gx, uint32_t gy, uint32_t gz,
                    std::initializer_list<mqb::prefill::KernelArg> args) {
    std::vector<mqb::prefill::KernelArg> a(args);
    if (segs) a.push_back(PtrArg(b_.seg->ptr()));
    cx_->launch(kc_(v, e), gx, gy, gz, std::span<const mqb::prefill::KernelArg>(a));
  };
  // the fused norms below 1024 rows with 4 sub-groups a 1024-block (more lanes a row), from 1024 rows 1
  const unsigned hsg = C < 1024 ? 4 : 1;
  // part [C][H], which `before` left -> a, Σa²; resid += post_norm(a); x = next(resid) in one launch
  auto sandwich = [&](const Product& before, const mqb::loader::Slot& post, const mqb::loader::Slot& next, const Operand& x) {
    leave({{kernels::residual::sandwich_norm_variant(hsg, before.leaves() == mqb::blocks::Sums::Bf16), "residual_prompt_sandwich_norm"},
           {kernels::residual::window_norm_quant_variant(true, hsg), "residual_prompt_sandwich_norm_quant"}},
          x, mqb::blocks::args(b_.part->ptr(), b_.resid->ptr(), post.ptr(), next.ptr()));
  };

  go(kernels::embedding::window_embed_variant(), "embedding_prompt", 1, C, 1,
     {PtrArg(b_.ids->ptr()), PtrArg(w_.embed.ptr()), PtrArg(b_.resid->ptr()), arg_val(C)});
  mqb::prefill::files_over(*cx_, chunk, b_.resid->ptr(), size_t(H) * 2);   // the files' rows over the embedding of theirs
  // the first norm: the kernel that leaves int8 rows takes the residual's sums itself, the one for bf16 rows reads them
  const Operand first = product(layers_[0].mix_in, C, *b_.x).x;
  const mqb::loader::Slot& norm0 = w_.layers[0].norm_op;
  if (first.form == Operand::Form::Bf16) {
    go(kernels::residual::window_fold_variant(false), "residual_prompt_fold", G, C, 1,
       {PtrArg(b_.part->ptr()), PtrArg(b_.resid->ptr()), PtrArg(b_.sumsq->ptr()), arg_val(M)});
    go(kernels::residual::window_norm_variant(), "residual_step_window_norm", kernels::window_text::kNormW, C, 1,
       {PtrArg(b_.sumsq->ptr()), PtrArg(b_.resid->ptr()), PtrArg(norm0.ptr()), PtrArg(b_.x->ptr())});
  } else {
    leave({{}, {kernels::residual::window_norm_quant_variant(false, hsg), "residual_prompt_fold_norm_quant"}}, first,
          mqb::blocks::args(b_.part->ptr(), b_.resid->ptr(), norm0.ptr()), mqb::blocks::ArgList{}.num(M));
  }
  for (size_t l = 0; l < layers_.size(); ++l) {
    const Layer& L = layers_[l];
    const LayerWeights& W = w_.layers[l];
    const model::Lfm3Layer kind = d_.kinds[l];
    cx_->layer(uint32_t(l));
    const Product mix_in = product(L.mix_in, C, *b_.x), up = product(L.w13, C, *b_.x);
    Product mix_out = product(L.mix_out, C, *b_.y), down = product(L.w2, C, *b_.h);
    const bool part_bf16 = mix_in.leaves() == mqb::blocks::Sums::Bf16;
    linear(mix_in, C, *b_.part);
    if (kind == model::Lfm3Layer::Conv) {
      // the kernel that leaves int8 rows: 4 sub-groups a block below 8k rows (the taps tap-major and the hardware bf16 convert)
      mqb::blocks::ArgList more;
      if (mix_out.x.form == Operand::Form::Bf16) more.num(C);
      if (segs) more.ptr(b_.seg->ptr());
      leave({{kernels::residual::short_conv_variant(part_bf16, segs), "residual_short_conv", H / kernels::window_text::kConvWg},
             {kernels::residual::short_conv_quant_variant(C < 8192 ? 4 : 1, segs), "residual_short_conv_quant"}},
            mix_out.x, mqb::blocks::args(b_.part->ptr(), W.conv_taps.ptr()), more);
    } else {
      const bool sliding = kind == model::Lfm3Layer::Sliding;
      // one sub-group a head, q out as bf16
      go_seg(kernels::residual::window_prep_variant(part_bf16, segs), "residual_step_window_prep", 1, C, 1,
         {PtrArg(ctrl_->ptr()), PtrArg(b_.part->ptr()), PtrArg(W.qk_norm.ptr()),
          PtrArg((sliding ? w_.rope_sliding : w_.rope_full).ptr()), PtrArg(b_.aq->ptr()), PtrArg(b_.k->ptr()),
          PtrArg(b_.v->ptr()), PtrArg(b_.gate->ptr())});
      // the query in the lane, 16 rows a sub-group, faster than the 8-row form; the lossless pass's window keeps the 8-row
      // form, whose sum order is closer to fp32 there
      const bool qlane = !sliding || forms_.int8_pass();
      const uint32_t rpw = qlane ? kernels::window_text::kSetRpw : kernels::window_text::kRpw;
      go_seg(!sliding ? kernels::attention::window_flash_set_variant(false, segs)
             : qlane  ? kernels::attention::window_flash_rows_variant(segs)
                      : kernels::attention::window_flash_variant(true, segs),
             "attention_prompt_window", (C + rpw - 1) / rpw,
         d_.kv_heads, d_.q_heads / d_.kv_heads / kernels::window_text::kHpw,
         {PtrArg(b_.aq->ptr()), PtrArg(b_.k->ptr()), PtrArg(b_.v->ptr()), PtrArg(b_.y->ptr()), arg_val(0u), arg_val(C),
          arg_val(segs ? 0u : state), PtrArg(b_.span->ptr()), PtrArg(b_.gate->ptr())});
      mix_out.makes_rows();
    }
    linear(mix_out, C, *b_.part);
    sandwich(mix_out, W.norm_post_op, W.norm_ffn, up.x);
    linear(up, C, *b_.h, true);
    down.makes_rows();
    linear(down, C, *b_.part);
    if (l + 1 == layers_.size()) sandwich(down, W.norm_post_ffn, w_.final_norm, {.K = H, .at = {.bf16 = b_.x->ptr()}});   // the head's
    else sandwich(down, W.norm_post_ffn, w_.layers[l + 1].norm_op, product(layers_[l + 1].mix_in, C, *b_.x).x);
  }
  return false;
}

// Behind the chunk's layers: the hidden rows as they lie in x, and the head over the rows asked, kHeadRows a launch -
// their rows gathered (the embedding's gather over x: a row index is below kRunRows, inside its bound of the
// vocabulary), the ids asked likewise with their embedding rows, and the GEMM over those alone: each logit is the whole
// head's, its column's sums in the same order.
mqb::prefill::PromptUnits::ReadOut Card::read(const mqb::prefill::Chunk&, const mqb::prefill::Part& part, const mqb::prefill::Reads& reads) {
  const uint32_t H = d_.hidden;
  cx_->layer(l0::Launches::kNone);
  ReadOut out;
  if (!reads.hidden.empty()) {
    uint16_t* const to = stage<uint16_t>(reads.hidden.size() * H);
    for (size_t j = 0; j < reads.hidden.size(); ++j)
      cx_->copy(to + j * H, b_.x->as<uint16_t>() + size_t(part.row0 + reads.hidden[j]) * H, size_t(H) * 2);
    out.hidden = to;
  }
  if (reads.prefix != 0) {
    uint16_t* const to = stage<uint16_t>(size_t(reads.prefix) * H);
    cx_->copy(to, b_.x->as<uint16_t>() + size_t(part.row0) * H, size_t(reads.prefix) * H * 2);
    out.prefix = to;
  }
  if (reads.head.empty()) return out;
  heads_.push_back(std::make_unique<Head>());
  Head& head = *heads_.back();
  for (size_t j0 = 0; j0 < reads.head.size(); j0 += kHeadRows) {
    const uint32_t nh = uint32_t(std::min<size_t>(kHeadRows, reads.head.size() - j0));
    const auto asks = [&](size_t j) {
      return reads.head_ids.empty() ? std::span<const uint32_t>() : reads.head_ids[j0 + j];
    };
    bool whole = false;   // a row asks the whole vocabulary: the others read their columns of it
    std::vector<uint32_t> cols;
    for (uint32_t j = 0; j < nh; ++j) {
      whole = whole || asks(j).empty();
      cols.insert(cols.end(), asks(j).begin(), asks(j).end());
    }
    std::ranges::sort(cols);
    cols.erase(std::ranges::unique(cols).begin(), cols.end());
    const uint32_t N = whole ? d_.vocab : uint32_t(cols.size()), ldc = pad256(N);
    uint32_t* const idx = stage<uint32_t>(nh + (whole ? 0 : N));
    for (uint32_t j = 0; j < nh; ++j) idx[j] = part.row0 + reads.head[j0 + j];
    if (!whole) std::ranges::copy(cols, idx + nh);
    cx_->copy(b_.head_idx->ptr(), idx, (size_t(nh) + (whole ? 0 : N)) * 4);
    const auto gather = [&](const uint32_t* rows, const void* from, const l0::Mem& to, uint32_t n) {
      cx_->launch(kc_(kernels::embedding::window_embed_variant(), "embedding_prompt"), 1, n, 1,
                  {PtrArg(rows), PtrArg(from), PtrArg(to.ptr()), arg_val(n)});
    };
    gather(b_.head_idx->as<uint32_t>(), b_.x->ptr(), *b_.head_x, nh);
    if (!whole) gather(b_.head_idx->as<uint32_t>() + nh, w_.embed.ptr(), *b_.head_w, N);
    const GemmBatch gb{nh, H, N, 1, H, H, ldc, 0, 0, 0};
    mqb::prefill::gemm_l0(*cx_, kc_, gb, b_.head_x->as<uint16_t>(), whole ? w_.embed.as<uint16_t>() : b_.head_w->as<uint16_t>(),
                     b_.logits->as<float>(), true);
    float* const sums = stage<float>(size_t(nh) * ldc);
    cx_->copy(sums, b_.logits->ptr(), size_t(nh) * ldc * 4);
    head.batches.push_back({nh, ldc, sums});
    for (uint32_t j = 0; j < nh; ++j) {
      const std::span<const uint32_t> ids = asks(j);
      head.per_row.push_back(ids.empty() ? d_.vocab : uint32_t(ids.size()));
      for (const uint32_t id : ids)
        head.column.push_back(whole ? id : uint32_t(std::ranges::lower_bound(cols, id) - cols.begin()));
      for (uint32_t id = 0; ids.empty() && id < d_.vocab; ++id) head.column.push_back(id);
    }
  }
  head.logits.resize(head.column.size());
  out.logits = head.logits.data();
  return out;
}

// The walk has ended: the logits it left in host memory, rounded to bf16 in the order asked.
void Card::end(const mqb::prefill::Plan&, std::span<const uint32_t>) {
  for (const auto& head : heads_) {
    size_t at = 0, row = 0;
    for (const Head::Batch& b : head->batches)
      for (uint32_t j = 0; j < b.rows; ++j, ++row)
        for (uint32_t k = 0; k < head->per_row[row]; ++k, ++at)
          head->logits[at] = common::f32_to_bf16(b.sums[size_t(j) * b.ldc + head->column[at]]);
  }
}

}  // namespace model::d1
