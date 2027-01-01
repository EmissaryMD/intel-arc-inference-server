// Muse Glimmer 1.5's crossings of the prompt pass between the cards sharing a copy, as
// UbersMeerFiber::Exchange records them (mqb/fiber/ubers_meer_fiber.h): which buffers cross at which
// point, and how many bytes a row. The launches between them are the prompt pass's (model/muse15/prompt.cc).
//
// A chunk's units are its crossing points: unit 0 is the embedding with layer 0's attention, an odd unit a layer's
// MLP, an even one the next layer's attention, the last one the final post-add. Each unit but the last ends in a
// product whose partial sums cross (kSum); each unit but the first opens with the post-add, whose output every card
// computes for its own rows and reads for all of them (kFinished), and with it the residual rows a drafter taps
// (kTaps).
#pragma once
#include <cstdint>
#include <span>

#include "mqb/blocks/prompt_product.h"
#include "mqb/fiber/ubers_meer_fiber.h"

namespace model::muse::cross {

// A lane's buffers on a card (Prompt::Lane).
enum Buffer : uint32_t {
  kPart,    // the unit's partial sums, bf16 rows
  kWire,    // ... packed: int8 rows, their scales behind the rows the buffer holds (UbersMeerSums::scales_at)
  kPeer,    // the landings of a lane's rows for the other cards' partial sums: one a card, by the unit's parity
  kXq,      // the post-add's output, bf16 rows
  kXqI8,    // ... as int8 rows,
  kXs,      // their scales
  kXsum,    // and their group sums
  kH,       // the residual
};
enum Group : uint32_t { kSum, kFinished, kTaps, kGroups };

struct Crossings {
  using S = mqb::fiber::UbersMeerFiber;
  uint32_t hidden = 0;
  uint32_t layers = 0;
  uint32_t lane_rows = 0;   // the rows a lane's buffers hold
  mqb::blocks::PromptForms forms{};   // of the activations the products read
  bool sums_int8 = false;   // the partial sums cross packed

  uint32_t units() const { return 2 * layers + 1; }
  // Unit `u`'s partial sums of a chunk of `rows.rows()` rows: the rows each other card adds.
  S::Crossing sums(uint32_t u, const S& rows) const {
    return S::unit_sums(u, kSum, rows.plan(S::Kind::Sum), rows.cards(), sums_int8 ? S::Form::Int8 : S::Form::Bf16, hidden,
                        lane_rows, kPart, kWire, kPeer);
  }
  // The output of unit `u`'s post-add: each card's own rows. A card's rows are a block of their own in the int8
  // form, their group sums in whole 128-row tiles. Until its own post-add a card holds the unit before's activations
  // there.
  S::Crossing finished(uint32_t u, const S& rows) const {
    using mqb::blocks::Operand;
    S::Crossing c{u, kFinished, rows.plan(S::Kind::Finished), {}, S::Dst::Busy};
    // the last unit's rows are the heads', bf16
    const Operand::Form form = u + 1 == units() ? Operand::Form::Bf16
                                                : forms.rows_of(ProductKind::Linears, mqb::blocks::Matrix::Form::Packed4, rows.rows());
    for (const Operand::Crosses& x : Operand::crosses(form, hidden)) {
      const Buffer from = x.place == Operand::Place::Bf16     ? kXq
                          : x.place == Operand::Place::Values ? kXqI8
                          : x.place == Operand::Place::Scales ? kXs
                                                              : kXsum;
      c.pieces.push_back({from, from, 0, 0, x.row_bytes, 0, 0, x.tile});
    }
    return c;
  }
  // The residual rows `taps` of unit `u` that a drafter reads: every card projects them.
  S::Crossing taps(uint32_t u, const S& rows, std::span<const S::Rows> taps) const {
    // No card writes another card's rows of the residual behind the embedding.
    S::Crossing c{u, kTaps, {}, {{kH, kH, 0, 0, size_t(hidden) * 2, 0, 0, 1}}, S::Dst::Free};
    for (const S::Rows& t : taps)
      for (const S::Copy& e : rows.rows_to_all(t)) c.rows.push_back(e);
    return c;
  }
};

}  // namespace model::muse::cross
