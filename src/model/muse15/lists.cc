#include "model/muse15/lists.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/muse15/sizes.h"
#include "model/settings.h"
#include "mqb/berghain/lists.h"

namespace model::muse {

std::vector<ListRow> lists(uint32_t requests, const Built& built) {
  constexpr auto kAny = mqb::berghain::ListGroup::Of::Any;
  std::vector<mqb::berghain::ListGroup> groups;
  // A chain may take a list's every row, ids copied out of its own text among them; a tree has at most a Control's.
  const auto add = [&](ListRole role, std::vector<uint32_t> rows, uint32_t variants, uint32_t least = 1) {
    groups.push_back({.role = role, .of = kAny, .rows = std::move(rows), .run = role == ListRole::Tree ? kHalf : 0, .least = least,
                      .variants = variants, .grouped_from = 1, .start_upto = 1});
  };
  add(ListRole::Step, {1, 2}, 1);
  add(ListRole::Step, {4, 8, kHalf}, 2);
  if (built.rows32) add(ListRole::Step, {kMostRows}, 1, 2);   // for several requests
  for (const uint32_t rows : {8u, kHalf, kMostRows}) {   // 32 rows run in halves, each with the kernels of 16
    if (!(rows == 8 ? built.tree8 : built.tree16) || (rows == kMostRows && !built.rows32)) continue;
    add(ListRole::Tree, {rows}, rows > kHalf ? 1 : 2);
    groups.push_back({.role = ListRole::Keep, .of = kAny, .rows = {rows}, .after = [rows](const ListRow& r, uint8_t) { return r.role == ListRole::Tree && r.rows == rows; }});
  }
  groups.push_back({.role = ListRole::Best, .of = kAny});   // for a sampler and a grammar
  return mqb::berghain::list_table(groups, {.requests = requests, .a_card = kMuse15.requests_a_card, .step_rows = built.most}).rows;
}

bool has_trees(std::span<const ListRow> table) { return std::ranges::contains(table, ListRole::Tree, &ListRow::role); }

uint32_t block_keys(uint32_t len) {
  using namespace model::muse;
  return std::max(kFullBlockMin, ((len + kFullTgt - 1u) / kFullTgt + 31u) & ~31u);
}

Fill fill(const ListRow& list, std::span<const StepRun> runs, uint32_t stride, uint32_t requests, uint32_t max_len) {
  const auto bad = [](const std::string& what) { throw std::invalid_argument("muse: a step: " + what); };
  if (list.role != ListRole::Step && list.role != ListRole::Tree) bad("a list that computes no rows");
  if (runs.empty()) bad("no run");
  const bool tree = list.role == ListRole::Tree;
  std::array<bool, kMostRows> taken{};
  for (const StepRun& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    if (r.request >= requests) bad("request " + std::to_string(r.request) + " of " + std::to_string(requests));
    if (n == 0 || uint64_t(r.row0) + n > list.rows)
      bad("rows " + std::to_string(r.row0) + " to " + std::to_string(r.row0 + n) + " of a list of " +
          std::to_string(list.rows));
    if (uint64_t(r.pos) + n > max_len) bad("positions past " + std::to_string(max_len));
    if (!r.parent.empty() && (r.parent.size() != n || n > kHalf)) bad("a tree of 1 to 16 rows names a parent a row");
    if (!tree && !mqb::draft_tree::is_chain(r.parent)) bad("a draft tree in a list of chains");
    for (uint32_t i = 0; i < n; ++i)
      if (std::exchange(taken[r.row0 + i], true)) bad("two runs on row " + std::to_string(r.row0 + i));
  }

  Fill f;
  const uint32_t per = std::min(list.rows, kHalf);   // a Control's rows
  f.halves = list.rows / per;
  const auto put = [&](uint32_t row, uint32_t id, uint32_t pos, uint32_t request) {
    mqb::blocks::Control& c = f.ctrl[row / per];
    const uint32_t i = row % per;
    (list.rows > 8 ? c.wide_cur : c.cur_token)[i] = id;
    c.deep_cur[i] = pos;
    c.deep_cur[16 + i] = request;
  };
  for (uint32_t h = 0; h < f.halves; ++h) f.ctrl[h].n_active = 1, f.ctrl[h].deep_cur[32] = stride;
  // A row no run has repeats the first run's pending row: the same K and V at the same place.
  for (uint32_t row = 0; row < list.rows; ++row)
    if (!taken[row]) put(row, runs[0].ids[0], runs[0].pos, runs[0].request);
  if (tree) mqb::draft_tree::tree_pad(f.tree.data(), 0, list.rows);
  uint32_t deepest = 0;
  for (const StepRun& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    if (tree) mqb::draft_tree::tree_rows(r.parent, n, &f.tree[r.row0]);   // a chain beside a tree has its rows' paths too
    for (uint32_t i = 0; i < n; ++i) {   // a row's position is its depth's
      const uint32_t row = r.row0 + i, depth = tree ? f.tree[row].depth : i;
      deepest = std::max(deepest, depth);
      put(row, r.ids[i], r.pos + depth, r.request);
      f.ctrl[row / per].n_active = std::max(f.ctrl[row / per].n_active, row % per + 1);
    }
  }
  if (list.variants > 1 && runs.size() == 1)
    f.variant = block_keys(runs[0].pos + 1) == block_keys(runs[0].pos + deepest + 1) ? 1 : 0;
  return f;
}

}  // namespace model::muse
