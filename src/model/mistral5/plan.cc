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
#include "mqb/serve/left_over.h"
#include "mqb/serve/rooms.h"

namespace model::mistral5 {
namespace {

std::string dir(const Model& m) { return m.checkpoint ? m.checkpoint->dir() : std::string(); }

// The weights of a card with every expert on it, from the table over the checkpoint's headers.
size_t weight_bytes(const Model& m, uint32_t rank) {
  return mqb::loader::once(m.checkpoint, [](const auto& files, const Mistral5Desc& d, bool draft, uint32_t rank, uint32_t cards) {
    Weights w;
    return table_of(w, d, draft, mqb::experts::residence(routed_of(d, cards, draft), rank, cards), {rank, cards}, files).bytes(mqb::loader::Place::Card);
  }, m.dims.d, m.dims.draft, rank, m.cards);
}

// A page's bytes in each of a card's tensors, a drafter's rows among them.
std::vector<size_t> page_of(const Dims& s) {
  std::vector<size_t> page = mqb::mnemosyne::PoolRows(mqb::mnemosyne::kKvPage, s.pool_layers()).page_bytes();
  if (s.tap_kept) page.push_back(s.tap_kept * mqb::mnemosyne::kKvPage);
  return page;
}

// What the plan of a card takes with every expert on it.
FamilyCard::Memory with_all(const Model& m, uint32_t rank) {
  const Dims s = m.of(rank);
  const Mistral5Desc& d = s.d;
  const uint32_t rows = m.step_rows();
  using Group = mqb::serve::Rooms::Group;
  return mqb::serve::Rooms(kMistral5, m.cards, s.requests, s.max_len, m.pool_pages)
      .weights(weight_bytes(m, rank) + mqb::experts::table_bytes(d.expert_blocks() + (s.draft_here() ? 1 : 0), d.experts.count))
      .pool(s.pool_layers(), s.tap_kept)
      .once(Group::State, state_sizes(s, rows))
      .once(Group::State, StepSizes::of(s, rows))
      .once(Group::State, s.draft ? DraftHead::bytes(s) : 0)
      .once(Group::Scratch, Prompt::bytes(s) + mqb::speculation::TappedSteps::bytes(s.step_taps(rows)))
      .memory();
}

// What the shares take, for the start (mqb/serve/left_over.h).
mqb::serve::CopyFacts facts(const Model& m, size_t host_free) {
  const Mistral5Desc& d = m.dims.d;
  return {.start = {.of = m.dims.routed, .dir = dir(m), .beside = {{"the embedding", m.host_tables ? 0 : size_t(d.vocab) * d.hidden * kBf16}}, .host_free = host_free,
                    .requests = m.dims.requests, .max_len = m.dims.max_len, .pages = m.pool_pages,
                    .pages_most = m.dims.requests * mqb::mnemosyne::kv_pages(m.dims.max_len)},
          .cards = m.cards,
          .cpu = m.host_experts != mqb::experts::HostMode::Gpu,
          .token_reads = weight_bytes(m, 0) - mqb::experts::held_bytes(m.dims.routed, 0, m.cards),
          .least_rows = m.dims.prompt_rows,
          .shares = [&m](uint32_t) {
            std::vector<mqb::serve::ShareFacts> out;
            for (uint32_t r = 0; r < m.cards; ++r) out.push_back({.all = with_all(m, r), .page = page_of(m.of(r))});
            return out;
          },
          .lent = [&m](uint32_t r, uint32_t, size_t) { return Prompt::bytes(m.of(r)); }};
}

}  // namespace

Model model_of(std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const Mistral5Desc& d, const CopyAsk& ask, uint32_t cards) {
  Model m;
  m.checkpoint = std::move(checkpoint);
  m.cards = cards;
  m.pool_pages = ask.pool_pages;
  m.weights_cache = ask.weights_cache;
  m.host_free = ask.host_free, m.host_tables = ask.host_tables;
  m.host_experts = mqb::experts::host_mode(*kMistral5.experts, ask.options);
  uint32_t hadamard = 0;
  if (m.checkpoint && m.checkpoint->config().find("quantization_config")) {   // the gated delta in int4
    (void)mqb::loader::QuantConfig::parse(m.checkpoint->config());
    hadamard = mqb::loader::input_hadamard(m.checkpoint->config());
  }
  m.dims = {.d = d, .at = {0, cards}, .requests = ask.requests, .max_len = ask.max_len,
            .prompt_rows = ask.chunk_rows, .draft = mqb::speculation::wants_head(ask.drafter),
            .trees = ask.draft_trees, .hadamard = hadamard, .tap_layers = {ask.taps.layers.begin(), ask.taps.layers.end()}, .tap_window = ask.taps.window,
            .tap_kept = ask.taps.row_bytes / cards,
            .cut = mqb::prefill::cut_of(kMistral5, cards, ask.pass, ask.deterministic),
            .forms = mqb::blocks::PromptForms::of(kMistral5, cards, ask.pass, ask.deterministic)};
  m.dims.routed = routed_of(d, cards, m.dims.draft);
  m.lists = mqb::blocks::row_lists(mqb::andermatt::lists_ask(ask, kMistral5, cards));
  return m;
}

FamilyCard::Memory least(const Model& m, uint32_t rank) {
  return mqb::experts::least(with_all(m, rank), m.dims.routed, rank, m.cards);
}

mqb::experts::Segment segment(const Model& m) {
  std::vector<std::vector<size_t>> cards;
  for (uint32_t r = 0; r < m.cards; ++r) cards.push_back(page_of(m.of(r)));
  return mqb::experts::segment_of(cards);
}

Settled settle(const Model& m, std::span<const size_t> spare, size_t host_free) {
  return mqb::serve::LeftOver(facts(m, host_free), spare).settle(m.dims.prompt_rows);
}

AtWidth at_width(const Model& m, std::span<const size_t> spare, size_t host_free) {
  if (m.dims.prompt_rows > kPromptRowsMost) return {.fits = false};
  return mqb::serve::LeftOver(facts(m, host_free), spare).at_width(m.dims.prompt_rows);
}

}  // namespace model::mistral5
