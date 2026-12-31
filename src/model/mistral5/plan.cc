#include "model/mistral5/plan.h"

#include <format>
#include <stdexcept>
#include <utility>

#include "model/mistral5/limits.h"
#include "model/mistral5/prompt.h"
#include "model/mistral5/taps.h"
#include "mqb/experts/start.h"
#include "mqb/loader/encodings/gptq.h"
#include "mqb/loader/once.h"

namespace model::mistral5 {
namespace {

std::string dir(const Model& m) { return m.checkpoint ? m.checkpoint->dir() : std::string(); }

// The weights of a card with every expert on it, from the table over the checkpoint's headers.
size_t weight_bytes(const Model& m, uint32_t rank) {
  return mqb::loader::once(m.checkpoint, [](const auto& files, const Mistral5Desc& d, bool draft, uint32_t rank, uint32_t cards) {
    Weights w;
    const mqb::experts::Tier whole = mqb::experts::whole(d.expert_blocks(), d.experts.count);
    return table_of(w, d, draft, whole, {rank, cards}, files).bytes(mqb::loader::Place::Card);
  }, m.dims.d, m.dims.draft, rank, m.cards);
}
size_t expert_bytes(const Model& m) { return mqb::blocks::LatentExperts().bytes(m.dims.experts()).both(); }
size_t routed_bytes(const Model& m) { return expert_bytes(m) * m.dims.d.expert_blocks() * m.dims.d.experts.count; }

// What the plan of a card takes with every expert on it.
FamilyCard::Memory with_all(const Model& m, uint32_t rank) {
  const Dims s = m.of(rank);
  const Mistral5Desc& d = s.d;
  const uint32_t rows = m.step_rows();
  FamilyCard::Memory a;
  a.weights = weight_bytes(m, rank) + mqb::experts::table_bytes(d.expert_blocks() + (s.draft_here() ? 1 : 0), d.experts.count);
  a.kv = size_t(m.pool_pages) * mqb::mnemosyne::kKvPage * s.kv_row_bytes() + size_t(s.requests) * s.table_pages() * kU32;
  a.state = gs::bytes(state_sizes(s, rows)) + gs::bytes(StepSizes::of(s, rows)) + (s.draft ? DraftHead::bytes(s) : 0);
  a.scratch = Prompt::bytes(s) + mqb::speculation::TappedSteps::bytes(s.step_taps(rows));
  return a;
}

mqb::experts::Budget budget(const Model& m, std::span<const size_t> bytes) {
  const Mistral5Desc& d = m.dims.d;
  mqb::experts::Budget b;
  b.experts = d.experts.count;
  b.first.assign(d.expert_blocks(), 0);
  b.apart = m.cards > 1;   // a sparse attention lies whole on one card
  const size_t each = expert_bytes(m), layers = d.expert_blocks(), routed = routed_bytes(m);
  b.read_routed = each * layers * d.experts.top;
  b.read_other = weight_bytes(m, 0) - routed;   // every other weight is read by every token
  for (uint32_t r = 0; r < m.cards; ++r) b.add(bytes[r], with_all(m, r).on_card() - routed, each * layers, 0, each);
  return b;
}

mqb::experts::Start start_of(const Model& m, size_t host_free) {
  const Mistral5Desc& d = m.dims.d;
  return mqb::experts::Start({.settings = &*kMistral5.experts, .dir = dir(m), .experts = d.experts.count,
                              .each = std::vector<size_t>(d.expert_blocks(), expert_bytes(m)),
                              .beside = {{"the embedding", size_t(d.vocab) * d.hidden * kBf16}}, .host_free = host_free,
                              .requests = m.dims.requests, .max_len = m.dims.max_len, .pages = m.pool_pages,
                              .pages_most = m.dims.requests * mqb::mnemosyne::kv_pages(m.dims.max_len)});
}

}  // namespace

Model model_of(std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const Mistral5Desc& d, const CopyAsk& ask, uint32_t cards) {
  Model m;
  m.checkpoint = std::move(checkpoint);
  m.cards = cards;
  m.pool_pages = ask.pool_pages;
  m.weights_cache = ask.weights_cache;
  m.host_experts = mqb::experts::host_mode(*kMistral5.experts, ask.options);
  uint32_t hadamard = 0;
  if (m.checkpoint && m.checkpoint->config().find("quantization_config")) {   // the gated delta in int4
    (void)mqb::loader::QuantConfig::parse(m.checkpoint->config());
    hadamard = mqb::loader::input_hadamard(m.checkpoint->config());
  }
  m.dims = {.d = d, .at = {0, cards}, .requests = ask.requests, .max_len = ask.max_len,
            .prompt_rows = ask.chunk_rows, .draft = mqb::speculation::wants_head(ask.drafter),
            .trees = ask.draft_trees, .step_rows = ask.step_rows, .hadamard = hadamard, .tap_layers = {ask.taps.layers.begin(), ask.taps.layers.end()}, .tap_window = ask.taps.window,
            .tap_kept = ask.taps.row_bytes / cards,
            .cut = mqb::prefill::cut_of(kMistral5, cards, mqb::prefill::Pass::L0, ask.deterministic)};
  return m;
}

FamilyCard::Memory least(const Model& m, uint32_t rank) {
  return mqb::experts::least(with_all(m, rank), routed_bytes(m), m.dims.d.experts.count, expert_bytes(m));
}

mqb::experts::Segment segment(const Model& m) {
  std::vector<std::vector<size_t>> cards;
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Dims s = m.of(r);
    std::vector<size_t>& t = cards.emplace_back();
    const auto add = [&](const TokenAttention& a) {
      for (const size_t row : {a.kv_row(), a.scales_row(), size_t(s.d.index.dim), size_t(1)})
        if (row) t.push_back(row * mqb::mnemosyne::kKvPage);
    };
    for (uint32_t l = 0; l < s.sparse_layers(); ++l) add(Dims::kLayer);
    if (s.draft_here()) add(Dims::kDraftLayer);
    if (s.tap_kept) t.push_back(s.tap_kept * mqb::mnemosyne::kKvPage);
  }
  return mqb::experts::segment_of(cards);
}

Settled settle(const Model& m, std::span<const size_t> bytes, size_t host_free) {
  const mqb::experts::Start start = start_of(m, host_free);
  mqb::experts::Budget b = budget(m, bytes);
  Settled s;
  s.pool = start.grow(b, segment(m));
  s.tier = start.tiers(b);
  start.check_host(b);
  return s;
}

AtWidth at_width(const Model& m, std::span<const size_t> bytes, size_t host_free) {
  if (m.dims.prompt_rows > kPromptRowsMost) return {.fits = false};
  std::vector<size_t> lent;
  for (uint32_t r = 0; r < m.cards; ++r) lent.push_back(Prompt::bytes(m.of(r)));
  return start_of(m, host_free).at_width(budget(m, bytes), lent, false);
}

}  // namespace model::mistral5
