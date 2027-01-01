#pragma once
// What a start does with the card memory its least plan leaves, for every model with routed experts and on every number of
// cards: how much of it the K/V pool may borrow later, how many experts lie on each card, and which weights are held in a
// second form beside them. A model states its shares (rooms.h) and the order of the second forms. Host arithmetic.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "model/chunk_width.h"
#include "model/model_family.h"
#include "mqb/experts/start.h"
#include "mqb/serve/second_forms.h"

namespace mqb::serve {

struct ShareFacts {
  model::FamilyCard::Memory all;   // with every expert of its own on the card
  std::vector<size_t> page{};      // a page's bytes in each of the pool's tensors (mnemosyne::PoolRows::page_bytes)
  SecondForms second{};
};
struct CopyFacts {
  experts::StartFacts start{};
  uint32_t cards = 1;
  bool cpu = false;         // the CPU may compute a share of a step's misses (experts::HostMode)
  size_t token_reads = 0;   // of card 0's weights, what a token reads all of
  uint32_t least_rows = 0;  // the prompt scratch's rows in the least plan (ModelFamily::plan)
  // Where every expert fits beside the second forms and a prompt scratch of so many rows, they are held off the experts' memory.
  uint32_t second_first_rows = 0;
  // Each card's share with a prompt scratch of `rows` rows.
  std::function<std::vector<ShareFacts>(uint32_t rows)> shares{};
  // What the idle prompt scratch of that width lends the experts between prompts on `card`, `ahead` the read ahead's memory.
  std::function<size_t(uint32_t card, uint32_t rows, size_t ahead)> lent{};
};

class LeftOver {
 public:
  // `spare`: what each card has beside the least plan of its share.
  LeftOver(CopyFacts of, std::span<const size_t> spare);

  struct Settled {
    std::vector<experts::Tier> tier{};          // each card's resident experts; none: a model without
    experts::Start::Growth pool{};              // the K/V pool's growth into the experts' memory
    std::vector<std::vector<size_t>> second{};  // [card][second form]: the bytes held, 0: there is no room for it
    size_t in_host = 0;                         // the experts on no card
  };
  // With a prompt scratch of `rows` rows. Throws where a card does not hold its share, and as experts::Start does.
  Settled settle(uint32_t rows) const;
  // What the start holds at that width (ModelFamily::at_width). The CPU's share is counted on one card alone: a part of an
  // expert at one row costs the CPU more than the link there.
  model::AtWidth at_width(uint32_t rows) const;

 private:
  experts::Budget budget(std::span<const ShareFacts> shares) const;
  std::vector<std::vector<size_t>> second(std::span<const ShareFacts> shares, std::span<const size_t> held) const;
  std::vector<size_t> held(std::span<const ShareFacts> shares, const experts::Budget& b, std::span<const experts::Tier> tiers) const;

  CopyFacts of_;
  std::vector<size_t> bytes_, room_;   // a card's for its share; less the second forms that are held first
  experts::Start start_;
};

}  // namespace mqb::serve
