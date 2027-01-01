#include "model/muse15/lists.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/muse15/sizes.h"
#include "mqb/blocks/row_moves.h"

namespace model::muse {

Names names(const Dims& s, uint32_t rows) {
  const std::string m = std::to_string(rows);
  return {"residual_step_fp32_M" + m + "_W2048_R8192" + s.shared(), kernels::kv_paged("residual_step_fp32_M" + m + "_W0" + s.shared()),
          "attention_step_fp32_M" + m + "_T34" + s.heads() + "_W2048_R8192",
          kernels::kv_paged("attention_step_fp32_M" + m + "_T" + std::to_string(kFullTgt) + s.heads() + "_F")};
}

std::vector<ListRow> lists(const Dims& share, const mqb::andermatt::ListsAsk& ask) {
  constexpr auto kAny = mqb::andermatt::ListGroup::Of::Any;
  using Deal = std::span<const uint8_t>;
  // The linears take 32 rows at once; every other launch of a step is of 16 rows at most, and 32 rows run in halves.
  const auto chains = [&](uint32_t rows, Deal) { return rows <= kHalf || ask.built(kernels::linear::packed4_codes_variant(rows)); };
  // the kernels that read a row's keys by its path, and the mover of a kept path
  const auto trees = [&](uint32_t rows, Deal deal) {
    const Names n = names(share, std::min(rows, kHalf));
    return chains(rows, deal) && ask.built(mqb::blocks::RowMover::kKernel) &&
           std::ranges::all_of(std::array{n.prep_ring, n.prep_pages, n.attn_ring, n.attn_pages},
                               [&](const std::string& b) { return ask.built(b + kTreeForm); });
  };
  std::vector<mqb::andermatt::ListGroup> groups;
  // A chain may take a list's every row, ids copied out of its own text among them; a tree has at most a Control's.
  const auto add = [&](ListRole role, std::vector<uint32_t> rows, uint32_t variants, uint32_t least = 1) {
    const bool tree = role == ListRole::Tree;
    groups.push_back({.role = role, .of = kAny, .rows = std::move(rows), .built = tree ? decltype(groups[0].built)(trees) : chains,
                      .run = tree ? kHalf : 0, .least = least, .variants = variants, .grouped_from = 1, .start_upto = 1});
  };
  add(ListRole::Step, {1, 2}, 1);
  add(ListRole::Step, {4, 8, kHalf}, 2);
  add(ListRole::Step, {kMostRows}, 1, 2);   // for several requests
  for (const uint32_t rows : {8u, kHalf, kMostRows}) {
    add(ListRole::Tree, {rows}, rows > kHalf ? 1 : 2);
    groups.push_back({.role = ListRole::Keep, .of = kAny, .rows = {rows}, .after = [rows](const ListRow& r, uint8_t) { return r.role == ListRole::Tree && r.rows == rows; }});
  }
  groups.push_back({.role = ListRole::Best, .of = kAny});   // for a sampler and a grammar
  return mqb::andermatt::list_table(groups, ask).rows;
}

bool has_trees(std::span<const ListRow> table) { return std::ranges::contains(table, ListRole::Tree, &ListRow::role); }

uint32_t block_keys(uint32_t len) {
  using namespace model::muse;
  return std::max(kFullBlockMin, ((len + kFullTgt - 1u) / kFullTgt + 31u) & ~31u);
}

Fill fill(const ListRow& list, std::span<const StepRun> runs, uint32_t stride) {
  const bool tree = list.role == ListRole::Tree;
  std::array<bool, kMostRows> taken{};
  for (const StepRun& r : runs) std::fill_n(taken.begin() + r.row0, r.ids.size(), true);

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
