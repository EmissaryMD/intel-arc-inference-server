#pragma once
// What a start does with the routed experts, for every model that has some: once the rest of a copy's plan has its place on
// the cards (Budget), how many experts each card holds, what of their memory the K/V pool may borrow later, whether host
// memory takes the others, and what a decode step then costs. A model states what an expert takes and what else its start
// pins in host memory. Host arithmetic.
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "model/chunk_width.h"
#include "model/model_family.h"
#include "mqb/experts/host_room.h"
#include "mqb/experts/pool_loans.h"
#include "mqb/experts/settings.h"
#include "mqb/experts/tier.h"

namespace mqb::experts {

struct StartFacts {
  const Settings* settings = nullptr;
  std::string dir{};             // the checkpoint's, for its routing profile (mqb/experts/profile.h); empty: none
  uint32_t experts = 0;          // a layer's; 0: the model has none, and every answer is that of a plan without them
  std::vector<size_t> each{};    // [layer]: one expert on a card
  std::vector<Pinned> beside{};  // what else the start pins in host memory
  size_t host_free = 0;          // host_available()
  // The K/V pool: its requests and their longest, its pages from the start, the most it may grow to.
  uint32_t requests = 1, max_len = 0, pages = 0, pages_most = 0;
  bool stay = false;             // no expert lies in host memory, whoever could use the card's
};

class Start {
 public:
  explicit Start(StartFacts facts);
  const std::vector<uint32_t>* counts() const { return counts_.empty() ? nullptr : &counts_; }

  // The experts card `card` of the budget holds, and the bytes of the others over all its cards.
  Tier tier(const Budget& b, uint32_t card) const;
  size_t in_host(const Budget& b) const;
  bool holds(const Budget& b) const;   // host memory takes them beside the start's other weights
  // Every card's, none for a model without experts. Throws where a card has not even room for the read ahead, or where some
  // would leave the cards although they must stay (StartFacts::stay).
  std::vector<Tier> tiers(const Budget& b) const;
  void check_host(const Budget& b) const;   // throws, naming what is pinned, where host memory does not hold it

  // The segments the K/V pool may take from the experts' memory, out of every card's room of `b` from here on. Experts leave
  // the cards only for the pages of one request at its longest and for every request's first positions.
  struct Growth {
    uint32_t segment = 0, borrow = 0;   // a segment's pages, how many; 0: the pool does not grow
  };
  Growth grow(Budget& b, const Segment& s) const;

  // What the start holds (ModelFamily::at_width). `lent[card]`: what the idle prompt scratch lends the experts between
  // prompts; `cpu`: the CPU computes a share of a step's misses.
  model::AtWidth at_width(Budget b, std::span<const size_t> lent, bool cpu) const;

 private:
  StartFacts f_;
  std::vector<uint32_t> counts_;
  std::string forced_;   // a test's placement
};

// The least plan of a share, out of its plan `all` with every expert on the card: of the `routed` bytes of its experts all but
// the least places of the read ahead lie in host memory, and a layer of `experts` of at most `largest` bytes each runs through
// those.
inline model::FamilyCard::Memory least(model::FamilyCard::Memory all, size_t routed, uint32_t experts, size_t largest) {
  const size_t ring = kAheadBuffers * ahead_buffer(experts, 0, largest);
  all.host = routed > ring ? routed - ring : 0;
  all.weights -= all.host;
  return all;
}

// Who computes the experts in host memory: --host-experts among a start's options, else the model's setting. Throws where the
// value is none of the names.
HostMode host_mode(const Settings& settings, std::span<const model::CopyAsk::Option> options);

}  // namespace mqb::experts
