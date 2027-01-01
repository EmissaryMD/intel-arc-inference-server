#pragma once
// Inkling 2 Mini's decode lists as data: the rows its kernels take, out of which the platform makes the table
// (mqb/andermatt/lists.h), and how a list of the table is recorded.
#include <cstdint>

#include "model/model_family.h"
#include "mqb/andermatt/lists.h"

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
using Lists = mqb::andermatt::ListTable;

Lists lists_of(bool kv8, const mqb::andermatt::ListsAsk& ask);
// The runs a list of several requests has launches for (StepForm::runs): a request each, and where the attention's kRows
// do not hold a request's tree, one more. 0: one request's own.
uint32_t runs_of(const ListRow& list);

}  // namespace model::inkling2
