#pragma once
// The one form in which the target's lists read their keys, the plain step, a request's own lists of 2 to 64 rows and those of several
// requests: attention_rows (src/kernels/attention/rows.cl) at 8 blocks of keys a row, whose partial sums attention_step_walk's fold
// takes. The blocks split a row's keys, and a block's sums round by what lies in it: with one number of blocks and one kernel a row's
// bits do not depend on the list that computes it. Lists of 16, 32 and 64 bf16 rows are chunks of 8 rows.
#include <cstdint>

namespace model::q38 {

inline constexpr uint32_t kPoolAttnBlocks = 8;

}  // namespace model::q38
