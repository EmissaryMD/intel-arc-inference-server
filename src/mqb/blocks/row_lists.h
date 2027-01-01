#pragma once
// The decode lists of a model whose kernels take a row by its words (mqb::blocks::RowWords): whose it is, where its K and V
// go, which positions it reads and which rows stand in front of it. Such a list is a number of rows and nothing else: it
// takes any requests, chains and draft trees, and there is one for every number, which leaves no row over. Here is the
// table, and what a step and a keep write for its lists. Host arithmetic alone; the launches are the model's.
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "model/model_family.h"
#include "mqb/andermatt/lists.h"
#include "mqb/blocks/row_words.h"
#include "mqb/draft_tree/rows.h"

namespace mqb::blocks {

// The most rows of a step, and of one request in it.
inline constexpr uint32_t kListRows = 64, kRunRows = draft_tree::kMostRows;

// The copy's lists; the first is the plain step.
std::vector<model::ListRow> row_lists(const mqb::andermatt::ListsAsk& ask);
// The runs a list of `rows` rows has launches for.
constexpr uint32_t runs_of(uint32_t rows, uint32_t requests) { return rows < requests ? rows : requests; }

// The words of `n` rows of a request that follow each other from position `pos` on, `first` the number of the first; `pages`:
// the first entry of the request in the table of pages. A row reads every position up to its own.
void chain_words(std::span<RowWords> row, uint32_t first, uint32_t n, uint32_t request, uint32_t pos, uint32_t pages);

// A run as launches over runs read it (kernels/delta/product.cl): `rows` 0: none.
struct RunWords {
  uint32_t row0 = 0, rows = 0, request = 0, write = 0;
};
static_assert(sizeof(RunWords) == 16);

// A block of a prompt run's rows that go through a delta net's state together: `run`, the place of its run in the table of runs.
struct BlockWords {
  uint32_t row0 = 0, rows = 0, request = 0, run = 0;
  bool operator==(const BlockWords&) const = default;
};
static_assert(sizeof(BlockWords) == 16);
// A run's part of the table of blocks: the first, and how many.
using BlockSpan = std::array<uint32_t, 2>;
// Appends the blocks of `run`, which stands at place `at` and whose first row has position `pos`: each ends at the next multiple
// of `every` by position, the last one with the run. So a row's block is the same wherever a run is cut on such a multiple.
BlockSpan run_blocks(std::vector<BlockWords>& to, const RunWords& run, uint32_t at, uint32_t pos, uint32_t every);
// The most blocks of `rows` rows in `runs` runs: each may begin and end with a short one.
constexpr size_t blocks_most(size_t rows, size_t runs, uint32_t every) { return rows / every + 2 * runs; }

// What a step's lists read. A run of one row is kept by the step itself: it writes the request's state (`runs`) and the rows
// its next one reads (`alone`); a longer one leaves both to the Keep list.
struct StepWords {
  std::array<RowWords, kListRows> row{};
  std::array<uint32_t, kListRows> id{};
  std::array<RunWords, model::kMostRequests> runs{}, alone{};
  std::array<std::array<uint32_t, 2>, model::kMostRequests> groups{};   // {first row, rows}: a run is one group
};
// `stride`: a request's entries in the table of pages. Throws, with nothing written, where a run does not fit the list or
// the copy, or where rows are left over.
StepWords step_words(const model::ListRow& list, std::span<const model::StepRun> runs, uint32_t stride, uint32_t requests, uint32_t max_len);

// The rows of a drafting layer that reads, for the K and V at a position, the target's hidden row there and the id behind it
// (a trained head): a step's rows give it the positions in front of theirs. Its first row reads the hidden row the request
// kept, the others their parent's of this step. Hidden rows are counted in one table: a row a request, `requests` of them,
// then the step's.
struct BehindWords {
  std::array<RowWords, kListRows> row{};
  std::array<uint32_t, kListRows> hidden{};
  std::array<std::array<uint32_t, 2>, model::kMostRequests> held{};   // {from, to} a run of one row; ~0: no copy
};
BehindWords behind_words(const StepWords& step, uint32_t rows, uint32_t requests);
// The hidden row a run of the step leaves for the request's next one: {from, to}, counted alike.
std::array<uint32_t, 2> held_row(const model::Kept& k, uint32_t requests);

// What a Keep list reads: each run of the step with the rows that are kept of it, counted from its first; a run the step
// kept itself, or nothing is kept of, has none.
struct KeepWords {
  std::array<RunWords, model::kMostRequests> runs{};
  std::array<std::array<uint8_t, 64>, model::kMostRequests> path{};
};
// Puts `k` in place of what stands at `at`, the run's place in the step.
void keep_words(KeepWords& words, uint32_t at, const model::Kept& k);

}  // namespace mqb::blocks
