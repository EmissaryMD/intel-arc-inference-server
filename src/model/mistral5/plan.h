#pragma once
// The card memory of a share of Mistral 5, before anything is loaded: what it takes at least, and what it does with more.
// The routed experts are the part that can lie in host memory. Host arithmetic.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "model/mistral5/share.h"
#include "model/model_family.h"
#include "mqb/experts/pool_loans.h"
#include "mqb/experts/settings.h"
#include "mqb/experts/start.h"
#include "mqb/experts/tier.h"
#include "mqb/loader/checkpoint.h"
#include "mqb/serve/left_over.h"

namespace model::mistral5 {

// What a copy is, from the checkpoint's files and the ask.
struct Model {
  std::shared_ptr<const mqb::loader::Checkpoint> checkpoint;
  Dims dims;                 // card 0's
  uint32_t cards = 1, pool_pages = 0;
  mqb::experts::HostMode host_experts = mqb::experts::HostMode::Auto;
  std::string weights_cache;
  size_t host_free = 0;        // CopyAsk's
  bool host_tables = false;    // ... another copy holds the embedding in host memory
  Dims of(uint32_t rank) const {
    Dims s = dims;
    s.at.rank = rank;
    return s;
  }
  std::vector<ListRow> lists;   // its decode lists, the same on every card
  uint32_t step_rows() const { return most_rows(lists); }
};
// `checkpoint` null: the sizes alone, of a copy whose weights are never read.
Model model_of(std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const Mistral5Desc& d, const CopyAsk& ask, uint32_t cards);

// The least a share runs with, the experts in host memory but for one layer's read ahead.
FamilyCard::Memory least(const Model& m, uint32_t rank);
// A loan of the pool's (mqb/experts/pool_loans.h): its pages, its bytes on each card.
mqb::experts::Segment segment(const Model& m);

// What the shares do with `spare` bytes a card beside the least.
using Settled = mqb::serve::LeftOver::Settled;
Settled settle(const Model& m, std::span<const size_t> spare, size_t host_free);
// What a start holds with the prompt scratch of the model's ask (ModelFamily::at_width), `spare` bytes a card beside the least.
AtWidth at_width(const Model& m, std::span<const size_t> spare, size_t host_free);

}  // namespace model::mistral5
