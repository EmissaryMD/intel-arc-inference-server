#pragma once
// What a model says of its routed experts, once for a copy, and what follows from it on each of the copy's cards: which card
// holds a layer's experts, how wide its part of one is, and what that takes. Host arithmetic.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "mqb/blocks/expert_format.h"
#include "mqb/experts/settings.h"
#include "mqb/experts/tier.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/loader/table.h"

namespace mqb::experts {

struct Facts {
  uint32_t experts = 0;            // a layer's; 0: the model has none, and nothing below is read
  uint32_t chosen = 0;             // ... a row is routed to
  uint32_t hidden = 0, inter = 0;  // a row; the whole inner width of an expert
  bool shared = false;             // one more expert takes every row
  std::vector<const blocks::ExpertFormat*> layers{};    // [layer]: the form its experts are stored in
  // The drafting layer's, whose number is the one behind the others', and its shared expert's where that is another.
  const blocks::ExpertFormat *draft = nullptr, *draft_shared = nullptr;
  const Settings* settings = nullptr;   // how those that do not fit the cards are served; null: every one lies on the cards
  bool stay = false;        // none may leave the cards: only the card computes them, and over the link they are read too slowly
  bool alone = false;       // among several cards one of them computes some units of a prompt's chunk alone (Budget::apart)
  bool int8 = false;        // the prompt pass multiplies them by int8 rows, where a layer's form takes some
  uint32_t laid_from = 0;   // blocks::ExpertChunk::laid_from
  // [layer]: of several cards the one its experts lie on whole; kCut: each has a part of every one. Empty: every layer is cut.
  static constexpr uint32_t kCut = UINT32_MAX;
  std::vector<uint32_t> whole_on{};

  uint32_t drafting() const { return uint32_t(layers.size()); }
  const blocks::ExpertFormat& form(uint32_t layer) const { return layer == drafting() ? *draft : *layers.at(layer); }
};

// Where a layer's experts lie among the `cards` of a copy, and so which cards compute them: cut, an equal part of every
// expert's inner width on every card, or whole on one card. Everything else about their place asks here.
struct Lies {
  bool cut = false;
  uint32_t card = 0;   // not cut: the one that has them
  bool on(uint32_t rank) const { return cut || card == rank; }
};
inline Lies lies(const Facts& of, uint32_t layer, uint32_t cards) {
  if (layer == of.drafting()) return {.card = fiber::UbersMeerFiber::drafter_card(cards)};
  if (cards > 1 && !of.whole_on.empty() && of.whole_on.at(layer) != Facts::kCut) return {.card = of.whole_on[layer]};
  return {.cut = cards > 1};
}
// The one card that has a part of the layer's sums, for the crossing between the cards; nothing: every card has one.
inline std::optional<uint32_t> sums_of(const Facts& of, uint32_t layer, uint32_t cards) {
  const Lies at = lies(of, layer, cards);
  return at.cut || cards == 1 ? std::nullopt : std::optional(at.card);
}

// The layer's experts as a card holds them that has a part of them.
inline blocks::ExpertWidths widths(const Facts& of, uint32_t layer, uint32_t cards) {
  const bool cut = lies(of, layer, cards).cut;
  return {.experts = of.experts, .chosen = of.chosen, .hidden = of.hidden, .inter = cut ? of.inter / cards : of.inter, .shared = of.shared,
          .split = cut};
}
// What one of them takes there.
inline blocks::ExpertFormat::Bytes expert_bytes(const Facts& of, uint32_t layer, uint32_t cards) {
  return of.form(layer).bytes(widths(of, layer, cards));
}
// ... of the layer on card `rank` whose experts take the most.
inline size_t largest(const Facts& of, uint32_t rank, uint32_t cards) {
  size_t most = 0;
  for (uint32_t l = 0; l < of.drafting(); ++l)
    if (lies(of, l, cards).on(rank)) most = std::max(most, expert_bytes(of, l, cards).both());
  return most;
}
// Every layer's experts on card `rank`, the drafting layer's apart.
inline size_t held_bytes(const Facts& of, uint32_t rank, uint32_t cards) {
  size_t n = 0;
  for (uint32_t l = 0; l < of.drafting(); ++l)
    if (lies(of, l, cards).on(rank)) n += of.experts * expert_bytes(of, l, cards).both();
  return n;
}
// Those that card `rank` with the tier `t` leaves in host memory.
inline size_t host_bytes(const Facts& of, uint32_t rank, uint32_t cards, const Tier& t) {
  return t.host_bytes([&](uint32_t l) { return lies(of, l, cards).on(rank) ? expert_bytes(of, l, cards).both() : 0; });
}
// The widest part of an expert's inner width that the rows between the products of any layer need room for: every card has the
// room, whichever of them has a layer. A prompt chunk computes these layers alone.
inline uint32_t widest(const Facts& of, uint32_t cards) {
  uint32_t most = 0;
  for (uint32_t l = 0; l < of.drafting(); ++l) most = std::max(most, widths(of, l, cards).inter);
  return most;
}
// ... and of the lists of card `rank` that compute the drafting layer too, where the card has it.
inline uint32_t widest_drafting(const Facts& of, uint32_t rank, uint32_t cards) {
  const uint32_t layers = widest(of, cards);
  return of.draft && lies(of, of.drafting(), cards).on(rank) ? std::max(layers, widths(of, of.drafting(), cards).inter) : layers;
}
// How card `rank` loads the layers' experts (loader::Line::experts), by the number of the layer. `on_card`: the card's tier; empty:
// every one of them lies on the card.
inline loader::Residence residence(const Facts& of, uint32_t rank, uint32_t cards, std::span<const uint8_t> on_card = {}) {
  loader::Residence r{.on_card = on_card, .items = of.experts};
  for (uint32_t l = 0; l < of.drafting(); ++l) {
    const Lies at = lies(of, l, cards);
    r.shares.push_back(at.cut ? loader::Share{rank, cards} : loader::Share{0, at.on(rank) ? 1u : 0u});
  }
  return r;
}

}  // namespace mqb::experts
