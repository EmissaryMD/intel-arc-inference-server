#include "model/qwen4/plan.h"

#include <algorithm>
#include <format>
#include <memory>
#include <stdexcept>
#include <utility>

#include "kernels/kernels.h"
#include "model/qwen4/layout.h"
#include "model/qwen4/checkpoint.h"
#include "model/flash_next/ngram/reader.h"
#include "model/flash_next/ngram/table.h"
#include "model/qwen4/card.h"
#include "model/qwen4/units.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/experts/start.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/loader/once.h"
#include "mqb/loader/snapshot.h"
#include "mqb/speculation/speculation_engine.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/row_moves.h"
#include "mqb/blocks/top_logits.h"

namespace model::qwen4 {
namespace {
namespace gs = mqb::blocks::gpu_state;

template <class S>
void add(DevicePlan& p, const S& sizes) {
  p.kv += gs::bytes(sizes, gs::Group::Kv);
  p.state += gs::bytes(sizes, gs::Group::State);
  p.scratch += gs::bytes(sizes, gs::Group::Scratch);
}

mqb::experts::Budget budget(const Model& m, const std::array<size_t, kQ4TpCards>& bytes, uint32_t rows) {
  return expert_budget(m.desc, m.placement, shares(m, rows), bytes);
}

// The best ids of a list's first rows are read in the scratch of the buffers its logits lie in.
bool best_fits(const Model& m, uint32_t rows) {
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Qwen4ExpDesc c = m.cards > 1 ? q4_tp_card(m.desc, r) : m.desc;
    const Qwen4ExpDesc& wide = m.head && r == mqb::fiber::UbersMeerFiber::drafter_card(m.cards) ? m.desc : c;
    if (mqb::blocks::TopLogits::variant(c.vocab, c.vocab_used).empty()) return false;
    // a request's own buffers, or the row stage that a list of more rows runs on (a stage is no narrower than they are)
    const uint32_t of = rows <= m.request_rows() ? m.request_rows() : stage_rows(rows);
    if (mqb::blocks::TopLogits::scratch_bytes(c.vocab, rows) > scratch_sizes(wide, m.max_len, of).attn_part) return false;
  }
  return true;
}

uint32_t widest_chunk(const Model& m) {
  const bool bf16_scales = m.ngram && m.ngram->scale() == Q4PleScale::Bf16;
  return pf_widest_built(m.desc, m.placement.tp, bf16_scales, mqb::blocks::KernelSet::built);
}
}  // namespace

Options options_of(const CopyAsk& ask, const Settings& settings) {
  Options o;
  o.host_experts = mqb::experts::host_mode(*settings.experts, ask.options);
  o.prompt_rows = ask.chunk_rows;
  o.weights_cache = ask.weights_cache;
  for (const CopyAsk::Option& x : ask.options) {
    if (x.name == "n-gram-location") {
      if (x.value != "ssd" && x.value != "ram" && x.value != "auto")
        throw std::invalid_argument(std::format("n-gram-location: '{}' is none of ssd, ram, auto", x.value));
      o.rows_on_drive = x.value != "ram";   // auto: until the start has settled it (mqb/serve/host_table.h)
    }
  }
  return o;
}

uint32_t Model::request_rows() const { return head || trees || cards > 1 ? kWideRows : kDfRows; }
uint32_t Model::tap_rows() const {
  if (!taps) return 0;
  return std::max(request_rows(), lists.stages.empty() ? 0u : lists.stages.back());
}

Lists table_of(const Model& m, const CopyAsk& ask, bool host) {
  return lists_of(m.desc, {.cards = m.cards, .requests = ask.requests, .head = m.head, .draft_most = ask.draft_most,
                           .trees = m.trees,
                           .host_experts = host, .deterministic = ask.deterministic, .step_rows = ask.step_rows,
                           .best = [&](uint32_t rows) { return best_fits(m, rows); }, .built = mqb::blocks::KernelSet::built});
}

Model model_of(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t cards) {
  Model m;
  const auto files = mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(std::string(checkpoint.dir)));
  m.desc = mqb::loader::once(files, [](const auto& files, bool kv8, bool pf8) { return checkpoint_desc(files->dir(), kv8, pf8); },
                             ask.kv == KvForm::Int8, ask.pass == mqb::prefill::Pass::L0Int8);
  if (m.desc.has_ple())
    m.ngram = mqb::loader::once(files, [](const auto& files) { return std::make_shared<const Q4PleHost>(q4_ple_dir(files->dir())); });
  m.options = options_of(ask, q4_settings(m.desc));
  m.desc.seqs = ask.requests;
  m.desc.pool_pages = ask.pool_pages;
  m.desc.mrope = ask.media;
  m.max_len = ask.max_len;
  m.cards = cards;
  m.cut = mqb::prefill::cut_of(q4_settings(m.desc), cards,
                              m.desc.pf_int8 ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0, ask.deterministic);
  m.placement = cards > 1 ? Q4Placement::tp2(m.desc) : Q4Placement::one(m.desc);
  m.head = mqb::speculation::wants_head(ask.drafter);
  m.taps = mqb::speculation::wants_taps(ask.drafter);
  if (m.taps) {
    if (ask.taps.layers.empty() || ask.taps.window == 0)
      throw std::invalid_argument("the drafter names no layers to read, or no positions");
    m.tap_layers.assign(ask.taps.layers.begin(), ask.taps.layers.end());
    m.tap_window = ask.taps.window;
    m.trees = ask.draft_trees && !ask.deterministic && !m.desc.dense() && mqb::blocks::RowMover::built();
  }
  // The plan is made for the table with every shared step. Where experts end up in host memory after the load, a table
  // of fewer lists takes its place (Copy).
  m.lists = table_of(m, ask, false);
  if (m.trees && m.lists.tree_rows() == 0) {   // no build of theirs: chains, on the rows a chain needs
    m.trees = false;
    m.lists = table_of(m, ask, false);
  }
  m.desc.draft_trees = m.trees;
  // A pool that starts below one request's cap: what grows with a request's length comes with the pages.
  if (ask.pool_pages != 0 && ask.pool_pages < mqb::mnemosyne::kv_pages(ask.max_len)) {
    m.desc.pool_long = std::max(m.request_rows(), kWideRows);
    for (const uint32_t rows : m.lists.stages) m.desc.pool_long = std::max(m.desc.pool_long, rows);
  }
  return m;
}

std::vector<DevicePlan> shares(const Model& m, uint32_t prompt_rows) {
  const Qwen4ExpDesc& one = m.desc;
  std::vector<DevicePlan> out;
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Qwen4ExpDesc c = m.cards > 1 ? q4_tp_card(one, r) : one;
    const Q4Placement p = Q4Placement::one(c);
    const bool head = m.head && r == mqb::fiber::UbersMeerFiber::drafter_card(m.cards);   // the MTP head lies whole on one card
    DevicePlan x;
    x.device = r;
    x.end = c.layers;
    x.mtp = head;
    x.weights = q4_device_weight_bytes(c, p, 0, true, head && m.cards == 1) +
                (head && m.cards > 1 ? q4_mtp_bytes(one) : 0);
    x.rope = one.pool_long ? 0 : one.rope_table_bytes(m.max_len);   // else the pool's
    // a request: its state, its rows' scratch (the head's card at the head's whole widths), its rows not kept yet
    const Qwen4ExpDesc& wide = head ? one : c;
    const auto rows_of = [&](uint32_t rows) {
      add(x, persistent_sizes(c, p, m.max_len));
      add(x, scratch_sizes(wide, m.max_len, rows));
      add(x, verify_sizes(c, p, rows));
    };
    for (uint32_t q = 0; q < one.seqs; ++q) {
      rows_of(m.request_rows());
      if (head) add(x, mtp_sizes(one, m.max_len, m.request_rows()));
    }
    for (const uint32_t stage : m.lists.stages) rows_of(stage);
    add(x, pool_sizes(c, p, m.max_len, head ? &one : nullptr));
    x.scratch += mqb::speculation::TappedSteps::bytes(m.step_taps());
    if (const uint32_t rows = m.lists.tree_rows())
      x.scratch += tree_states_bytes(c, rows) + size_t(rows) * sizeof(mqb::draft_tree::TreeRow);
    x.model = x.weights + x.rope;
    x.decode_state = x.state + x.scratch;
    x.prefill_scratch = prefill_state(c, m.max_len, prompt_rows);
    x.prefill_scratch += gs::bytes(pf_dev_sizes(one, m.cards, prompt_rows, head));
    x.prefill_scratch += extra_bytes(m, prompt_rows);
    out.push_back(x);
  }
  return out;
}

FamilyCard::Memory least(const Model& m, uint32_t rank) {
  const DevicePlan p = shares(m, kPfC).at(rank);
  const Qwen4ExpDesc c = m.cards > 1 ? q4_tp_card(m.desc, rank) : m.desc;
  FamilyCard::Memory a;
  a.weights = p.model;
  a.kv = p.kv;
  a.state = p.decode_state;
  a.scratch = p.prefill_scratch;
  if (pf_int8_bytes(c, kPfC) != 0) a.int8.push_back(kInt8Mixers);
  if (hc_up_i8_bytes(c, 0, c.layers) != 0) a.int8.push_back(kInt8Residuals);
  if (c.pf_int8 && !c.dense()) a.int8.push_back(kInt8Experts);
  // int8 experts stay on the cards: the host computes int4 blocks only, and reading them over the link is too slow
  if (c.dense() || c.forms.int8()) return a;
  size_t routed = 0;
  for (uint32_t l = 0; l < c.layers; ++l) routed += q4_layer_bytes(c, l).experts();
  return mqb::experts::least(std::move(a), routed, c.experts, q4_expert_bytes_max(c));
}

namespace {
// A start's experts and its unpacked weights with `bytes` a card, at any width of the prompt scratch. `tables`: the
// n-gram table and the embedding are in host memory already.
struct Filling {
  const Model& m;
  const Qwen4ExpDesc& d = m.desc;
  const std::array<size_t, kQ4TpCards>& bytes;
  const bool two = m.cards > 1;
  Qwen4ExpDesc card = two ? q4_tp_card(d, 0) : d;
  size_t embedding;
  uint32_t widest = widest_chunk(m);
  std::array<size_t, kQ4TpCards> room = bytes;
  mqb::experts::Start start;

  Filling(const Model& model, const std::string& dir, const std::array<size_t, kQ4TpCards>& of, size_t host, bool tables)
      : m(model), bytes(of), embedding(tables ? 0 : q4_embed_bytes(d)), start(facts(dir, host, tables)) {
    // The prompt pass's unpacked weights are held off the experts' memory where every expert still fits beside them.
    const std::array<size_t, kQ4TpCards> slabs = resident_slab_bytes(d, m.placement, shares(m, kPfC));
    for (uint32_t r = 0; r < m.cards; ++r) room[r] -= std::min(room[r], slabs[r]);
    if (!mqb::experts::all_held(at(std::min(widest, kPfCWide)))) room = bytes;
  }
  mqb::experts::StartFacts facts(const std::string& dir, size_t host, bool tables) const {
    const size_t ngram = m.ngram && !tables ? q4_ple_pinned_bytes(*m.ngram, m.options.rows_on_drive, q4_settings(d).ngram->cache_rows) : 0;
    mqb::experts::StartFacts f{.settings = &*q4_settings(d).experts, .dir = dir, .experts = d.experts,
                               .beside = {{"the n-gram table", ngram}, {"the embedding", embedding}}, .host_free = host,
                               .requests = d.seqs, .max_len = m.max_len, .pages = pool_pages(d, m.max_len),
                               .stay = d.forms.int8()};   // the host computes int4 blocks only, and reading int8 ones over the link is too slow
    for (uint32_t l = 0; l < d.layers; ++l) f.each.push_back(d.experts ? q4_expert_bytes(card, l) : 0);
    // no further than one request at its longest needs, or every request at the length the first pages hold
    f.pages_most = std::max({mqb::mnemosyne::kv_pages(m.max_len), mqb::experts::pages_first(d.seqs, m.max_len),
                             d.seqs * mqb::mnemosyne::kv_pages(first_len(d, m.max_len))});
    return f;
  }
  mqb::experts::Budget at(uint32_t rows) const { return budget(m, room, rows); }
  // `plan` with each card's part of the experts on it.
  void apply(std::vector<DevicePlan>& plan, std::span<const mqb::experts::Tier> tiers) const {
    for (uint32_t r = 0; r < tiers.size(); ++r) {
      std::vector<DevicePlan> one{plan[r]};
      apply_tier(one, two ? q4_tp_card(d, r) : d, tiers[r]);
      plan[r] = one[0];
    }
  }
  size_t slabs_left(uint32_t rows) const {
    std::vector<DevicePlan> p = shares(m, rows);
    const mqb::experts::Budget b = at(rows);
    std::vector<mqb::experts::Tier> tiers;
    for (uint32_t r = 0; !d.dense() && r < m.cards; ++r) tiers.push_back(start.tier(b, r));
    apply(p, tiers);
    size_t n = 0;
    for (const size_t x : reserve_mixer_slabs(d, m.placement, p, bytes)) n += x;
    for (const size_t x : reserve_hc_slabs(d, m.placement, p, bytes)) n += x;
    return n;
  }
};
}  // namespace

AtWidth at_width(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes, size_t host_free,
                 uint32_t rows) {
  const Filling f(m, dir, bytes, host_free, false);
  if (rows > f.widest) return {.fits = false};
  const mqb::experts::Budget b = f.at(rows);
  // the prompt scratch between prompts: the working rows, and on two cards what only a prompt's crossings use
  std::vector<size_t> lent;
  for (const mqb::experts::Budget::Card& c : b.cards)
    lent.push_back(pf_lend_bytes(f.card, first_len(m.desc, m.max_len), rows, f.two ? &m.desc : nullptr, c.ahead));
  // Only one card's step counts the CPU's share: a card's half expert at one row costs the CPU more than the link there.
  AtWidth w = f.start.at_width(b, lent, m.options.host_experts != mqb::experts::HostMode::Gpu && !f.two);
  w.held = f.slabs_left(rows);
  return w;
}

Settled settle(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes, size_t host_free,
               bool tables) {
  const Qwen4ExpDesc& d = m.desc;
  const Filling f(m, dir, bytes, host_free, tables);
  Settled s;
  s.prompt_rows = pf_asked_rows(m.options.prompt_rows, f.widest);
  mqb::experts::Budget b = f.at(s.prompt_rows);
  s.pool = f.start.grow(b, pool_seg(d, f.two, m.head));
  std::vector<DevicePlan> plan = shares(m, s.prompt_rows);
  for (DevicePlan& p : plan) p.kv += b.cards[p.device].segments;
  s.tier = f.start.tiers(b);
  f.apply(plan, s.tier);
  require_fits(plan, bytes);
  s.mixer_slabs = reserve_mixer_slabs(d, m.placement, plan, bytes);
  s.residual_slabs = reserve_hc_slabs(d, m.placement, plan, bytes);
  s.in_host = f.start.in_host(b) + f.embedding;
  f.start.check_host(b);
  return s;
}

HostTable host_table(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes) {
  if (!m.ngram) return {};
  const size_t cache = q4_settings(m.desc).ngram->cache_rows;
  return {.bytes = q4_ple_pinned_bytes(*m.ngram, false, cache), .on_drive = q4_ple_pinned_bytes(*m.ngram, true, cache),
          .from_drive = m.ngram->scale() == Q4PleScale::Bf16 && !q4_ple_rotational(m.ngram->q_path(0), nullptr),
          .beside = settle(m, dir, bytes, 0).in_host};   // 0: with all the experts that the pool may send there
}

}  // namespace model::qwen4
