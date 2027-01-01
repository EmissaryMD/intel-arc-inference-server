#pragma once
// Qwen3.8-27B's decode lists as data: the rows its kernels are built for at the card's shapes, out of which the platform
// makes the table (mqb/andermatt/lists.h), and the form the launches of each list take. Host arithmetic.
//
// A request that steps alone has lists of its own, bound to its state; several requests' rows share lists that read a
// table of rows. A verified row leaves the delta-net state alone: its rows wait beside the state until the request's
// next list replays the kept ones (or the Settle list, before the state is read), so nothing is copied to keep them.
#include <cstdint>
#include <functional>

#include "model/model_family.h"
#include "model/qwen38/buffer_sizes.h"
#include "model/qwen38/desc.h"
#include "mqb/andermatt/lists.h"
#include "mqb/mnemosyne/kv_form.h"

namespace model::q38 {

enum class Form : uint8_t {
  Own,        // a chain of one request's rows; without logits: the head's 2-bit copy picks the candidates its int8 rows rank
  OwnTree,    // one request's draft tree in 16 rows
  Rows,       // chains of several requests
  RowsTree,   // draft trees and chains of any requests
  Settle,     // the kept delta-net rows into the request's state
  Moved,      // kept rows to where the next list reads them: the drafting head's hidden row, a tree's path
  Hidden,     // ... that hidden row alone, copied: where no row mover is built. Its key's variant: the row it lies in
  OwnPath,    // the path kept of an OwnTree
  Ring,       // the kept rows past the 16th of a long chain into the conv ring
  Best,       // each row's best ids of the step before it
};
using Lists = mqb::andermatt::ListTable;

// `card`: this card's part of the model. `coarse`: the head's 2-bit copy is held. `best`: whether the best ids of so many
// rows can be read (none: no).
Lists lists_of(const ModelDesc& card, mqb::mnemosyne::KvCache kv, bool coarse, const mqb::andermatt::ListsAsk& ask,
               std::function<bool(uint32_t rows)> best = {});
// The rows the decode scratch holds for a table on so many cards.
uint32_t scratch_rows(const Lists& lists, uint32_t cards);

// Whether a request's verified rows wait beside its state: wherever something drafts.
constexpr bool pending(bool step_head, bool taps) { return step_head || taps; }

}  // namespace model::q38
