#pragma once
// One card's routed experts as its lists read them, once for every model. A model states what they are (facts.h) and, once its
// weights are loaded, where each layer's blocks lie. From that come the table of addresses, and for a step's rows and for a
// prompt chunk everything about a layer but the memory its rows pass through: the widths of the card's part, the matrices, the
// order the products take the rows in, which experts the CPU computes, the sort, the boxes the cards' sums cross in. The model
// adds that memory and hands the result to blocks::ExpertLayer.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "model/model_family.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/engine/seat.h"
#include "mqb/experts/ahead.h"
#include "mqb/experts/experts.h"
#include "mqb/experts/facts.h"
#include "mqb/experts/host.h"
#include "mqb/experts/part.h"
#include "mqb/experts/tier.h"
#include "mqb/fiber/tp_protocol.h"

namespace mqb::experts {

// Card `rank`'s words for the other card, and the other's for it, in a landing of the copy's; `at`: bytes into it.
blocks::ExpertMail mail(const model::CardSeat::Landing& box, fiber::tp::Wait wait, uint32_t rank, size_t at = 0);

class Routed {
 public:
  // Where a layer's blocks lie; none of them where the layer lies on another card (lies).
  struct Slots {
    const void *up = nullptr, *down = nullptr;   // of the experts on the card, one behind the other in the order of their numbers
    void* host = nullptr;                        // the others in host memory: their first blocks, then their second ones
    const void *shared_up = nullptr, *shared_down = nullptr;
    const void* up8 = nullptr;                   // blocks::ExpertWeights'
    const void* bias = nullptr;
  };
  Routed() = default;   // a model without them
  Routed(Facts of, engine::Seat at) : of_(std::move(of)), at_(at) {}

  // The blocks lie where they stay: `layers` in order, one of another card's among them, the drafting layer's behind them where
  // this card has it. `tier`: which experts lie on the card; not read where every one does (Facts::settings).
  void placed(l0::Context& ctx, const Tier& tier, std::span<const Slots> layers);
  // What moves the experts of host memory in and out of the card; null: the card has none there to begin with. `changed`: the
  // table's rows as they are from now on. It reads part(), so this stays where it is while the other lives.
  std::unique_ptr<Experts> loans(l0::Context& ctx, std::function<void(const std::vector<uint64_t>&)> changed) const;

  const Facts& facts() const { return of_; }
  const Part& part() const { return part_; }
  uint32_t drafting() const { return of_.drafting(); }
  blocks::ExpertWidths widths(uint32_t layer) const { return experts::widths(of_, layer, at_.cards); }
  // Whether this card has a part of the layer's experts. One that has none computes nothing of the layer.
  bool here(uint32_t layer) const { return lies(of_, layer, at_.cards).on(at_.rank); }
  std::optional<uint32_t> sums_of(uint32_t layer) const { return experts::sums_of(of_, layer, at_.cards); }
  void* table() const { return table_ ? table_->ptr() : nullptr; }   // null: the lists read no expert by its address
  size_t bytes() const { return (table_ ? table_->size() : 0) + (sink_ ? sink_->size() : 0); }

  // Layer `layer` of a step of `rows` rows, of one request or `several`. `host`: what computes experts of host memory for the
  // lists that hand them off; null: this list does not. `sums`: the landing the cards' sums cross in, null where the model
  // adds them itself; `inner`: the one for the words of a form's launch between the products. A layer that lies whole on one card
  // has no such words, and only that card sends its sums; the drafting layer crosses nothing.
  blocks::ExpertStep step(uint32_t layer, uint32_t rows, bool several, const Host* host, const model::CardSeat::Landing* sums = nullptr,
                          const model::CardSeat::Landing* inner = nullptr) const;
  // The route rows of `rows` rows of a prompt chunk, from the router's logits over them.
  void route(uint32_t layer, uint32_t rows, const void* logits, void* routes, blocks::Recorder& to) const;
  // The layer over a chunk of `rows` rows, whose route rows are made.
  blocks::ExpertChunk chunk(uint32_t layer, uint32_t rows, blocks::ExpertChunk::Part part = blocks::ExpertChunk::Part::Whole) const;
  // A chunk's walk over the layers whose experts are read ahead of it.
  Reader reader(const View& view, Reader::Crossings crossings) const {
    return Reader(view, 0, of_.drafting(), of_.experts, std::move(crossings));
  }

 private:
  Facts of_;
  engine::Seat at_;
  std::vector<blocks::ExpertWeights> weights_;   // [layer], the drafting layer's last
  Part part_;                                    // of the layers whose experts have an address each
  std::unique_ptr<l0::Mem> table_;               // u64 [layer][2][experts]
  std::unique_ptr<l0::Mem> sink_;                // where some layer lies on another card: blocks::ExpertStep's
};

// The CPU's side of a copy's experts, `cards` its cards in order: `routes` of them on one pool of threads, one for each request
// whose lists run by themselves. None where the mode leaves them to the cards, none lies in host memory, or the CPU has nothing
// that computes some layer's.
std::vector<std::unique_ptr<Host>> hosts(std::span<l0::Context* const> ctx, std::span<const Routed* const> cards, HostMode mode, uint32_t routes);

}  // namespace mqb::experts
