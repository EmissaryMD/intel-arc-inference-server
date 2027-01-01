#pragma once
// Muse Glimmer 1.5's decode lists as data: which lists a card records (the table), and what a step writes for its list.
// Host arithmetic alone; the launches are record.cc's.
//
// A request is data to the kernels: a row of a list carries its position and its request, so one list a row count takes
// any requests, and one request alone is the case of one run. The words of a list are mqb::blocks::Control blocks, one for
// each 16 rows, and for a list of draft trees a mqb::draft_tree::TreeRow a row behind them.
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "model/model_family.h"
#include "model/muse15/share.h"
#include "mqb/andermatt/lists.h"
#include "mqb/blocks/control.h"
#include "mqb/draft_tree/rows.h"

namespace model::muse {

// The rows one Control names; a longer list has a Control for each half of it.
inline constexpr uint32_t kHalf = 16;
inline constexpr uint32_t kMostRows = 2 * kHalf;

// The binaries of the launches that find a row's place and read its keys, by the rows of a list at a share's widths.
struct Names {
  std::string prep_ring, prep_pages, attn_ring, attn_pages;
};
Names names(const Dims& share, uint32_t rows);
// What a tree list's kernels add to the name of the chain list's.
inline constexpr const char* kTreeForm = "_TREE";

// The copy's lists, the same on every card. The first is the plain step (a prompt's head leaves its answers where that step's
// row lies).
std::vector<ListRow> lists(const Dims& share, const mqb::andermatt::ListsAsk& ask);
// Whether a list takes draft trees.
bool has_trees(std::span<const ListRow> table);

// The keys of a global layer's block for a row with `len` keys (attention/step_fp32.cl's blk_keys), the same at every row count.
uint32_t block_keys(uint32_t len);

// A step's words: a Control a half, a tree's rows, and the form of the list that runs it.
struct Fill {
  std::array<mqb::blocks::Control, 2> ctrl{};
  std::array<mqb::draft_tree::TreeRow, kMostRows> tree{};
  uint32_t halves = 1;
  // 1: one request's rows whose global keys lie in blocks of one length, which a list of 4 rows and more reads once for
  // all of them (attention_step_fp32_shared), the same bits as the plain form.
  uint32_t variant = 0;
};
// `stride`: the positions a request's part of the page table covers. The card engine has held the runs to the list and the copy.
Fill fill(const ListRow& list, std::span<const StepRun> runs, uint32_t stride);

}  // namespace model::muse
