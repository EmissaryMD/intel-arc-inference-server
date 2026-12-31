#pragma once
// Inkling 2 Mini's decode lists as data: the rows its kernels take, out of which the platform makes the table
// (mqb/berghain/lists.h), and how a list of the table is recorded.
#include <cstdint>
#include <vector>

#include "model/model_family.h"
#include "mqb/berghain/lists.h"

namespace model::inkling2 {

enum class Form : uint8_t {
  Own,        // one request's rows
  Shared,     // several requests' chains
  Trees,      // draft trees of any requests
  Keep,       // what a request's own list leaves of its rows
  KeepRows,   // ... a list of several requests
  KeepTree,   // ... of draft trees
  Best,
};

// The lists of a copy on `cards` cards. `trees`: the lists that verify draft trees are among them.
struct Lists {
  mqb::berghain::ListTable table;
  uint32_t keep_rows = UINT32_MAX, keep_tree = UINT32_MAX;   // a row step's, and a step's of draft trees
  Lists(const CopyAsk& ask, uint32_t cards, bool trees);
  // The runs a list of several requests has launches for (StepForm::runs): a request each, and where the attention's kRows
  // do not hold a request's tree, one more. 0: one request's own.
  uint32_t runs(uint32_t list) const;
  uint32_t keep_of(uint32_t had, uint32_t kept) const;   // a request's own keep
};
// ... for the kernels this build holds.
Lists lists_of(const CopyAsk& ask, uint32_t cards);

}  // namespace model::inkling2
