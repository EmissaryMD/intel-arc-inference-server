// The form of block drafters in bf16 as their release ships them, in halves on two cards that both write the model's
// tapped rows, beside a bf16 embedding and an int8 output head: every kernel takes its rows from a row table, whatever
// their number, and a request alone is a table with one block. The layers' o and down sums cross inside the list; each
// card leaves the best ids of its half of the head's rows, which the host joins and walks. A layer without a window
// reads its context by position (PositionRows).
#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/bf16.h"
#include "kernels/drafter/kernels.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"
#include "mqb/speculation/dflash/dflash_sizes.h"
#include "mqb/speculation/kinds/dflash/block.h"
#include "mqb/speculation/kinds/dflash/bytes.h"
#include "mqb/speculation/kinds/dflash/forms.h"
#include "mqb/speculation/kinds/dflash/tensors.h"

namespace mqb::speculation::dflash {
namespace {

using Build = kernels::drafter::RowsBuild;

// The kernels of a checkpoint's shape; null: the build has none.
const Build* built_for(const DFlashDesc& d) {
  for (const Build& b : kernels::drafter::kRowsBuilds) {
    const kernels::drafter::Shape& s = b.whole;
    if (d.hidden == s.H && d.inter == s.I && d.q_heads == s.NH && d.kv_heads == s.NKV && d.head_dim == s.HD && d.block == s.M &&
        d.vocab == s.vocab && d.layers == b.layers && d.whole_layers() == b.whole_layers && d.taps.size() == s.ntaps &&
        d.eps == b.eps && d.conv_group == s.group && d.conv_taps == s.ctaps && d.sel_rank == s.rank && d.sel_top_k == b.picks &&
        d.out_mult == 1.0f && d.softcap == 0.0f &&
        std::ranges::all_of(d.window, [&](uint32_t w) { return w == s.win || w == 0; }) &&
        std::ranges::all_of(d.causal, [&](bool c) { return c == s.causal; }))
      return &b;
  }
  return nullptr;
}

// A card's half.
struct Dims {
  const Build& build;
  DFlashDesc whole, d;   // the drafter's; the card's
  uint32_t rank = 0, requests = 1;
  bool pairs = false;

  uint32_t head_rows() const { return whole.vocab / 2; }
  bool gives_rows() const { return rank == 0; }
  uint32_t rows() const { return drafts().back().rows; }

  std::vector<DraftList> drafts() const {
    std::vector<DraftList> v;
    for (uint32_t blocks = 1; blocks <= build.rows / whole.block; blocks *= 2) {
      v.push_back({.rows = blocks * whole.block, .blocks = blocks, .holds = blocks, .deepest = whole.block, .table_rows = build.rows});
      if (blocks >= requests) break;
    }
    return v;
  }
  std::vector<FollowList> follows() const {
    std::vector<FollowList> v;
    for (uint32_t rows = kernels::drafter::kM; rows <= build.rows; rows *= 2)
      v.push_back({.rows = rows, .blocks = kernels::drafter::kSeqsWide, .stride = build.rows, .table_rows = build.rows});
    return v;
  }
  Values values() const {
    Values v;
    v.name = "DFlash 2";
    v.desc = whole;
    v.drafts = drafts();
    v.follows = follows();
    v.rows = build.rows;
    v.picks = build.picks;
    v.shares = true;
    v.together = true;
    v.whole_block = true;
    v.pairs = pairs;
    return v;
  }
  // `rows` tapped rows of a follow list and the draft rows go through the same memory.
  std::vector<Entry> scratch() const {
    const size_t R = build.rows, H = d.hidden, drafted = rows() - 1, chunks = packed4_top_chunks(head_rows());
    using S = Scratch;
    std::vector<Entry> v{
        {&S::rope, 2 * size_t(d.head_dim / 2) * 4},   // the angles' steps; none, for a layer whose heads are not turned
        {&S::resid, R * H * 4},
        {&S::h, R * H * 4},
        {&S::x, R * H * 2},
        {&S::xa, R * std::max<size_t>({H, d.q_n(), d.inter}) * 2},
        {&S::gout, R * std::max<size_t>({H, d.qkv_n(), d.gate_up_n()}) * 4},
        {&S::co, R * d.kproj_n() * 4},
        {&S::q, R * d.q_n() * (4 + 6)},   // fp32, then its bf16 split in three
        {&S::kb, R * d.kv_n() * 4},
        {&S::vb, R * d.kv_n() * 4},
        {&S::part, size_t(d.q_heads) * build.context_parts * R * (d.head_dim + 2) * 4},
        {&S::kv, d.layers * R * 2 * d.kv_n() * 4},
        {&S::logits, drafted * head_rows() * 4},
        {&S::top, drafted * chunks * build.picks * 8},
        {&S::cand, drafted * build.picks * 4},
        {&S::unary, drafted * build.picks * 4}};
    if (gives_rows()) v.push_back({&S::hid, R * d.sel_rank * 4});
    return v;
  }
  size_t weight_bytes() const {   // the codebooks lie in host memory, where the walk is
    const DFlashBytes b = dflash_weight_bytes(d, whole.hidden, DraftFormat::Bf16);
    return b.linears + b.small - (gives_rows() ? 0 : dflash_linear_bytes(d.hidden, d.sel_rank, DraftFormat::Bf16));
  }
};
Dims dims(const Build& build, const DFlashDesc& d, std::span<Taps* const> cards, const Load& load, uint32_t rank) {
  return {.build = build, .whole = d, .d = dflash_tp_card_desc(d), .rank = rank, .requests = cards[0]->requests(), .pairs = load.pairs};
}

blocks::StepLinear step(blocks::Matrix w) { return {.w = w, .tiles = true}; }
blocks::StepLinear step(const Slot& w) { return step(blocks::matrix(w)); }
// Its outputs [first, N) alone.
blocks::StepLinear behind(const Slot& w, uint32_t first) {
  blocks::Matrix m = blocks::matrix(w);
  m.data = at(m.data, dflash_linear_bytes(m.K, first, DraftFormat::Bf16));
  m.N -= first;
  return step(m);
}

struct Held {   // a card's
  Weights w;
  std::unique_ptr<l0::Mem> mask_row;   // fp32 [hidden]
};

Body body_of(const Held& held, const Dims& s, const Scratch& t) {
  const Weights& w = held.w;
  const void* const still = at(t.rope->ptr(), size_t(s.d.head_dim / 2) * 4);
  Body b;
  b.fc = step(w.fc);
  b.hidden_norm = w.hidden_norm.ptr();
  b.final_norm = w.final_norm.ptr();
  b.qk_norm = w.qk_norm.ptr();
  b.rope = t.rope->ptr();
  b.mask = held.mask_row->ptr();
  if (s.gives_rows()) b.sel_proj = step(w.sel_proj), b.pred = w.pred.ptr(), b.succ = w.succ.ptr();
  for (uint32_t i = 0; i < w.layers.size(); ++i) {
    const LayerWeights& L = w.layers[i];
    b.layers.push_back({.qkv = step(L.qkv), .o = step(L.o), .gate_up = step(L.gate_up), .down = step(L.down),
                        .down_shared = step(L.down), .kv = behind(L.qkv, s.d.q_n()), .attn_kproj = step(L.attn_kproj),
                        .mlp_kproj = step(L.mlp_kproj), .attn_base = L.attn_base.ptr(), .mlp_base = L.mlp_base.ptr(),
                        .in_norm = L.norms.ptr(), .post_norm = L.norms.as<float>() + s.d.hidden,
                        .rope = s.d.rope[i] ? nullptr : still, .whole = s.d.window[i] == 0});
  }
  return b;
}

class RowsForm final : public Form {
 public:
  bool fits(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load, std::string* why) const override {
    const Build* const b = built_for(d);
    if (!b) return false;   // another form's shapes
    const auto no = [&](const std::string& what) {
      if (why) *why = what;
      return false;
    };
    if (gptq(*mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(std::string(load.path)))))
      return no("its kernels read the bf16 release, not a quantised export");
    if (cards.size() != 2 || !std::ranges::all_of(cards, [](Taps* c) { return c->here(); }))
      return no("its kernels are built for two cards that both have the model's tapped rows");
    const TapRows t = cards[0]->rows();
    if (t.block != 0 || t.hidden != d.hidden || t.slots != d.taps.size())
      return no("the model's tapped rows are not " + std::to_string(d.taps.size()) + " slots of " + std::to_string(d.hidden) +
                " values side by side");
    for (uint32_t c = 0; c < cards.size(); ++c) {
      const Embedding e = cards[c]->embedding();
      if (!e.table || e.table.bits != 16 || e.table.K != d.hidden || e.table.N < d.vocab || e.norm)
        return no("it embeds its rows by a bf16 table of its vocabulary");
      const Head h = cards[c]->head();
      if (h.exact.bits != 8 || !h.exact.scales || h.exact.K != d.hidden || h.rows != d.vocab / 2 || h.first != c * h.rows)
        return no("it ranks its candidates by an int8 output head whose rows are halved between the cards");
      if (d.whole_layers() != 0 && cards[c]->position_rows().row_bytes != size_t(d.whole_layers()) * d.kv_n() * 2)
        return no("the model holds no rows by position for its layers that read the whole context");
    }
    for (const char* name : {b->prep, b->context, b->reduce, b->wide, b->candidates, b->sum})
      if (!blocks::KernelSet::built(name)) return no("the build does not hold its kernels");
    return true;
  }

  std::vector<Plan> plan(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load) const override {
    std::vector<Plan> v;
    for (uint32_t r = 0; r < cards.size(); ++r) {
      const Dims s = dims(*built_for(d), d, cards, load, r);
      v.push_back({s.weight_bytes() + total(s.scratch()), {r * s.d.kv_heads, s.d.kv_heads}, places(s.drafts(), s.requests)});
    }
    return v;
  }

  model::CrossingAsk crossings(const DFlashDesc& d, std::span<Taps* const>, const Load&) const override {
    return {.landings = {rows_landing(built_for(d)->rows, d.hidden)}};
  }

  std::vector<std::unique_ptr<Recorder>> make(std::span<l0::Context* const> ctx, std::span<Taps* const> cards,
                                              std::span<const model::CardSeat> own, const Load& load) const override {
    const auto files = mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(std::string(load.path)));
    const DFlashDesc d = dflash_desc_from_config(files->config());
    const Build& build = *built_for(d);
    check_dflash_target(d, {"the model", d.num_target_layers ? d.num_target_layers : d.taps.back() + 1, d.hidden, d.vocab,
                            d.taps.back() + 1});
    std::vector<std::shared_ptr<Held>> held;
    std::vector<mqb::loader::Table> tables;
    for (uint32_t r = 0; r < cards.size(); ++r) {
      held.push_back(std::make_shared<Held>());
      tables.push_back(table_of(held[r]->w, d, {.packing = Packing::Bf16, .selector = r == 0, .walks = false}, {r, 2}, files));
    }
    std::vector<mqb::loader::Table*> of;
    for (mqb::loader::Table& t : tables) of.push_back(&t);
    mqb::loader::load(of, ctx, {.name = "DFlash 2 drafter"});

    std::vector<std::unique_ptr<Recorder>> out;
    uint64_t key = 0;
    for (uint32_t r = 0; r < cards.size(); ++r) {
      const Dims s = dims(build, d, cards, load, r);
      Held& h = *held[r];
      Memory memory{*ctx[r], tables[r].bytes(mqb::loader::Place::Card)};
      l0::CmdList now = l0::CmdList::immediate(*ctx[r]);
      const auto put = [&](void* to, const std::vector<float>& v) { now.copy(to, v.data(), v.size() * 4); };

      const std::vector<float> mask = mask_of(now, *files, d, cards[r]->embedding());
      h.mask_row = memory.make(mask.size() * 4);
      put(h.mask_row->ptr(), mask);
      if (memory.bytes != s.weight_bytes())
        throw std::logic_error("speculation::dflash: the weights take " + std::to_string(memory.bytes) + " B, and the plan counted " +
                               std::to_string(s.weight_bytes()));
      if (r == 0) {
        std::vector<uint8_t> norms(h.w.hidden_norm.bytes() + h.w.final_norm.bytes());
        now.copy(norms.data(), h.w.hidden_norm.ptr(), h.w.hidden_norm.bytes());
        now.copy(norms.data() + h.w.hidden_norm.bytes(), h.w.final_norm.ptr(), h.w.final_norm.bytes());
        key = drafter_key(d, DraftFormat::Bf16, norms.data(), norms.size());
      }

      Parts p;
      p.scratch = memory.scratch(s.scratch());
      std::vector<float> angles = inv_freq(d.theta, d.head_dim);
      angles.resize(2 * angles.size(), 0.0f);
      put(p.scratch.rope->ptr(), angles);
      p.values = s.values();
      p.values.key = key;
      p.shape = build.whole;
      p.shape.NH = s.d.q_heads, p.shape.NKV = s.d.kv_heads, p.shape.I = s.d.inter;
      p.heads = {r * p.shape.NKV, p.shape.NKV};
      p.body = body_of(h, s, p.scratch);
      p.drafts.assign(p.values.drafts.size(), {.prep = build.prep, .reduce = build.reduce, .context = build.context,
                                               .context_parts = build.context_parts});
      p.follows.assign(p.values.follows.size(),
                       {.norm = {build.prep, "drafter_prep_norm"}, .store = build.prep, .context = build.context});
      p.wide_kernels = build.wide;
      p.wide_context = build.context;
      p.wide = bf16_wide(*ctx[r], p.shape, p.body.fc.w.K);
      p.sum = rows_sum(own[r].landings[0], d.hidden, build.sum);
      const Head head = cards[r]->head();
      p.ranking = rows_ranking(step({.form = blocks::Matrix::Form::Int8, .K = head.exact.K, .N = head.exact.N,
                                     .data = head.exact.data, .scales = head.exact.scales}),
                               build.candidates);
      p.ends = Ends::Shares;
      p.first = head.first;
      p.gives_rows = s.gives_rows();
      p.bytes = memory.bytes;
      p.weights = held[r];
      out.push_back(make_block(*ctx[r], *cards[r], std::move(p)));
    }
    return out;
  }

 private:
  // The mask's row: the checkpoint's own, or the model's embedding row, wherever that lies.
  static std::vector<float> mask_of(l0::CmdList& now, const mqb::loader::Checkpoint& files, const DFlashDesc& d, const Embedding& e) {
    std::vector<float> row = own_mask(files, d);
    if (!row.empty()) return row;
    std::vector<uint16_t> bf16(d.hidden);
    now.copy(bf16.data(), at(e.table.data, size_t(d.mask_id) * bf16.size() * 2), bf16.size() * 2);
    for (const uint16_t x : bf16) row.push_back(common::bf16_to_f32(x));
    return row;
  }
};

}  // namespace

const Form& rows_form() {
  static const RowsForm f;
  return f;
}

}  // namespace mqb::speculation::dflash
