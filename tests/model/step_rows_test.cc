// The rows of a step's lists beside a drafter, in a build that holds each kernel in its narrow forms and in one that holds the
// wide ones too, for one card and two and 1 to 16 requests: no list is wider than what the drafter keeps of a step takes,
// though the model's own products take more, and the landing between the cards is as wide as the lists. Host only: the
// binaries are stand-ins (l0/null_kernels.h), and the drafter is a config.json.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/linear/kernels.h"
#include "l0/null_kernels.h"
#include "model/muse15/card.h"
#include "model/muse15/family.h"
#include "model/muse15/lists.h"
#include "mqb/speculation/speculation_engine.h"

namespace {
using namespace model;
namespace sp = mqb::speculation;

const std::string kDrafter = B70_TEST_MODELS "/muse15-dflash2";
constexpr uint32_t kMax = 32768, kPages = 64;

CopyAsk ask_of(uint32_t cards, uint32_t requests, bool drafter) {
  CopyAsk ask{.max_len = kMax, .requests = requests, .pool_pages = kPages, .deterministic = false};
  if (drafter) {
    ask.drafter = sp::kDFlash2, ask.draft_most = 15, ask.draft_trees = true;
    ask.taps = {.layers = muse::kTaps, .window = 2048};
    ask.rows_beside = [](uint32_t c, uint32_t n) { return sp::kind_of(sp::kDFlash2)->step_rows({.path = kDrafter, .most = 15}, c, n); };
  }
  return settled(muse::kFamily.info(), ask, cards);
}
uint32_t widest(const CopyAsk& ask, uint32_t cards) {
  const muse::Dims dims{.d = muse15(), .at = {0, cards}, .requests = ask.requests, .max_len = ask.max_len, .deterministic = false,
                        .taps = !ask.taps.layers.empty(), .trees = ask.draft_trees, .step_rows = ask.step_rows};
  const std::vector<ListRow> table = muse::lists(ask.requests, muse::built(dims));
  for (const ListRow& l : table)   // what is kept of a step and its rows' best ids are of lists that are there
    if (l.role != ListRole::Step && l.role != ListRole::Tree)
      CHECK(std::ranges::any_of(table, [&](const ListRow& s) {
        return (s.role == ListRole::Step || (s.role == ListRole::Tree && l.role == ListRole::Keep)) && s.rows == l.rows;
      }));
  return most_rows(table);
}

// `several`: the rows a drafter's lists over several requests take of a step.
void hold(uint32_t several) {
  for (const uint32_t cards : {1u, 2u})
    for (uint32_t requests = 1; requests <= 8 * cards; requests *= 2) {
      const CopyAsk with = ask_of(cards, requests, true), without = ask_of(cards, requests, false);
      CHECK_EQ(with.step_rows, requests == 1 ? 16u : several);
      CHECK_EQ(without.step_rows, UINT32_MAX);
      const uint32_t rows = widest(with, cards);
      CHECK_EQ(rows, with.step_rows);
      CHECK_EQ(widest(without, cards), requests == 1 ? 16u : 32u);   // the products take 32 rows in both builds
      if (cards == 2) CHECK_EQ(muse::kFamily.crossings(with, cards).landings.at(0).rows, rows);
    }
}
}  // namespace

int main() {
  namespace fs = std::filesystem;
  for (const fs::directory_entry& f : fs::directory_iterator(kernels::kernel_dir())) fs::remove(f.path());   // an earlier run's
  for (const uint32_t rows : {8u, 16u, 32u}) ze_null::make_binaries({kernels::linear::packed4_codes_variant(rows)});
  ze_null::make_binaries({kernels::linear::packed4_variant(32, true, false), kernels::linear::packed4_variant(32, false, false)});
  hold(16);
  ze_null::make_binaries({"drafter_prep_H6656_M32_S8", "drafter_prep_H6656_M32_S8_TP"});
  hold(32);
  std::printf("step_rows_test OK\n");
  return 0;
}
