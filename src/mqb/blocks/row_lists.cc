#include "mqb/blocks/row_lists.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "mqb/berghain/lists.h"

namespace mqb::blocks {

using model::ListRole;
using model::ListRow;
using model::StepRun;

std::vector<ListRow> row_lists(uint32_t requests, bool trees, uint32_t step_rows) {
  using mqb::berghain::rows_from;
  constexpr auto kAny = mqb::berghain::ListGroup::Of::Any;
  std::vector<mqb::berghain::ListGroup> groups{
      {.of = kAny, .rows = rows_from(1, kListRows), .run = kRunRows, .whole = true, .start_upto = 1}};
  if (trees)   // two rows are a chain
    groups.push_back({.role = ListRole::Tree, .of = kAny, .rows = rows_from(3, kListRows), .run = kRunRows, .whole = true});
  groups.push_back({.role = ListRole::Keep, .of = kAny, .rows = rows_from(2, std::min(kListRows, requests * kRunRows))});
  groups.push_back({.role = ListRole::Best, .of = kAny});
  return mqb::berghain::list_table(groups, {.requests = requests, .step_rows = step_rows}).rows;
}

void chain_words(std::span<RowWords> row, uint32_t first, uint32_t n, uint32_t request, uint32_t pos, uint32_t pages) {
  for (uint32_t i = 0; i < n; ++i) {
    RowWords& r = row[first + i];
    r = {};
    r.request = request;
    r.pos = r.seen = pos + i;
    r.mask[0] = 1;
    r.pages = pages;
    if (i == 0) continue;
    const RowWords& before = row[first + i - 1];
    r.parent = r.back[0] = first + i - 1;
    r.back[1] = before.back[0];
    r.back[2] = before.back[1];
  }
}

BlockSpan run_blocks(std::vector<BlockWords>& to, const RunWords& run, uint32_t at, uint32_t pos, uint32_t every) {
  const uint32_t first = uint32_t(to.size());
  for (uint32_t done = 0; done < run.rows;) {
    const uint32_t rows = std::min(run.rows - done, every - (pos + done) % every);
    to.push_back({run.row0 + done, rows, run.request, at});
    done += rows;
  }
  return {first, uint32_t(to.size()) - first};
}

StepWords step_words(const ListRow& list, std::span<const StepRun> runs, uint32_t stride, uint32_t requests, uint32_t max_len) {
  const auto bad = [](const std::string& what) { throw std::invalid_argument("a list of rows: a step: " + what); };
  if (list.role != ListRole::Step && list.role != ListRole::Tree) bad("a list that computes no rows");
  if (runs.empty() || runs.size() > runs_of(list.rows, requests)) bad(std::to_string(runs.size()) + " runs");
  StepWords w;
  uint32_t taken = 0;
  uint32_t seen = 0;   // a bit a request
  std::array<bool, kListRows> row_taken{};
  for (size_t at = 0; at < runs.size(); ++at) {
    const StepRun& r = runs[at];
    const uint32_t n = uint32_t(r.ids.size());
    if (r.request >= requests || (seen >> r.request & 1u) != 0) bad("request " + std::to_string(r.request));
    seen |= 1u << r.request;
    if (n == 0 || n > kRunRows || uint64_t(r.row0) + n > list.rows)
      bad("rows " + std::to_string(r.row0) + " to " + std::to_string(r.row0 + n) + " of a list of " + std::to_string(list.rows));
    if (uint64_t(r.pos) + n > max_len) bad("positions past " + std::to_string(max_len));
    if (!r.parent.empty() && r.parent.size() != n) bad("a tree names a parent a row");
    if (list.role != ListRole::Tree && !draft_tree::is_chain(r.parent)) bad("a draft tree in a list of chains");
    w.runs[at] = {r.row0, n, r.request, n == 1};
    w.alone[at] = {r.row0, n == 1, r.request, 1};
    w.groups[at] = {r.row0, n};
    for (uint32_t i = 0; i < n; ++i) {
      if (std::exchange(row_taken[r.row0 + i], true)) bad("two runs on row " + std::to_string(r.row0 + i));
      RowWords& row = w.row[r.row0 + i];
      row.request = r.request;
      row.pos = r.pos + i;
      row.seen = r.pos;
      row.pages = r.request * stride;
      w.id[r.row0 + i] = r.ids[i];
      if (i != 0) {
        const uint32_t p = r.parent.empty() ? i - 1 : r.parent[i];
        if (p >= i) bad("a row in front of its parent");
        const RowWords& before = w.row[r.row0 + p];
        row.parent = r.row0 + p;
        row.back[0] = row.parent;
        row.back[1] = before.back[0];
        row.back[2] = before.back[1];
        row.mask[0] = before.mask[0];
      }
      row.mask[0] |= 1u << i;
    }
    taken += n;
  }
  if (taken != list.rows) bad(std::to_string(taken) + " rows in a list of " + std::to_string(list.rows));
  return w;
}

BehindWords behind_words(const StepWords& step, uint32_t rows, uint32_t requests) {
  BehindWords b;
  for (uint32_t m = 0; m < rows; ++m) {
    const RowWords& r = step.row[m];
    b.row[m] = r;
    b.row[m].pos = r.pos == 0 ? RowWords::kNone : r.pos - 1;
    b.hidden[m] = r.parent == RowWords::kNone ? r.request : requests + r.parent;
  }
  for (size_t i = 0; i < b.held.size(); ++i) {
    const RunWords& one = step.alone[i];
    b.held[i] = {one.rows == 0 ? RowWords::kNone : requests + one.row0, one.request};
  }
  return b;
}

std::array<uint32_t, 2> held_row(const model::Kept& k, uint32_t requests) {
  if (k.had == 1 || k.rows == 0) return {RowWords::kNone, k.request};
  return {requests + k.row0 + (k.path.empty() ? k.rows - 1 : k.path[k.rows - 1]), k.request};
}

void keep_words(KeepWords& words, uint32_t at, const model::Kept& k) {
  if (at >= model::kMostRequests || k.rows > k.had || k.had > kRunRows || (!k.path.empty() && k.path.size() < k.rows))
    throw std::invalid_argument("a list of rows: a keep of " + std::to_string(k.rows) + " of " + std::to_string(k.had) + " rows");
  const uint32_t rows = k.had == 1 ? 0 : k.rows;   // the step kept its one row itself
  words.runs[at] = {k.row0, rows, k.request, 1};
  for (uint32_t i = 0; i < rows; ++i) words.path[at][i] = k.path.empty() ? uint8_t(i) : k.path[i];
}

}  // namespace mqb::blocks
