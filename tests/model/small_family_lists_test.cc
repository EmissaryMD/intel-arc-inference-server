// The lists of steps held against each other behind a start that was slow while the machine swapped (mqb/serve/list_check.h),
// on the small test family, on one card, two and four, for 1, 2 and 16 requests:
//   - they agree: the start goes on, the copy is a fresh one, and its answers are the text's. With experts the CPU computes too
//   - a list of any number of rows that computes other rows ends the start, with what to do
//   - a start that was not slow, or beside which nothing swapped, checks nothing
// No card, no model.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_served.h"

namespace {
using namespace small::served;

// The start's first row on a copy whose lists of `wrong` rows (0: none) are wrong; what ended it.
std::string start(Server& s, uint32_t wrong, bool slow, bool swaps) {
  small::wrong_list(wrong);
  uint64_t moved = 0;
  uint32_t looks = 0;   // the machine swaps during the first row, not behind it
  s.served[0]->copy().conductor().watch_host([&] { return common::HostSwap{moved += swaps && looks++ < 3 ? uint64_t(1) << 30 : 0}; },
                                             slow ? 0 : 60'000'000'000);
  std::string why;
  try {
    s.served[0]->settle_memory();
  } catch (const common::HostShort& e) {
    why = e.what();
  }
  small::wrong_list(0);
  s.served[0]->copy().conductor().watch_host([] { return common::HostSwap{}; }, 60'000'000'000);
  return why;
}

void test(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, bool hands_off) {
  const Server::Form form{.host_experts = hands_off, .word_boxes = cards > 1 && !hands_off};
  Server s(all, cards, requests, form);
  std::set<uint32_t> rows;
  for (const mqb::andermatt::ListFacts& l : s.served[0]->copy().batch().facts().lists)
    if (!l.trees && l.from == 0) rows.insert(l.rows);
  CHECK(rows.contains(1) && rows.size() > 1);
  const auto fresh = s.served[0]->pages();
  CHECK_EQ(start(s, 0, true, true), std::string());
  const auto now = s.served[0]->pages();
  CHECK(now.now == fresh.now && now.free == fresh.free && now.borrowed == fresh.borrowed);
  for (uint32_t q = 0; q < requests; ++q) CHECK(s.served[0]->pos(q) == 0 && !s.served[0]->state_lost(q));
  for (const uint32_t n : rows) {
    const std::string why = start(s, n, true, true);
    CHECK(why.contains("compute wrong rows") && why.contains("more host memory free") && why.contains("--prefix-cache-gb"));
    if (n != 1) CHECK(why.contains("a step of " + std::to_string(n) + " rows"));
    CHECK_EQ(start(s, n, false, true), std::string());
    CHECK_EQ(start(s, n, true, false), std::string());
  }
  std::vector<std::pair<std::shared_ptr<Asked>, std::vector<uint32_t>>> asked;
  for (uint32_t i = 0; i < requests; ++i) {
    const std::vector<uint32_t> p = prompt_of(20 + 9 * i, 40 + i);
    asked.emplace_back(s.ask(p, 24), p);
  }
  s.run();
  for (const auto& [a, p] : asked) s.right(*a, p, 24);
  std::printf("small_family_lists_test: %u card%s, %u requests%s, lists of %zu widths OK\n", cards, cards == 1 ? "" : "s", requests,
              hands_off ? ", experts on the CPU" : "", rows.size());
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  ze_null::words(true);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  for (const uint32_t cards : {1u, 2u, 4u})
    for (const uint32_t requests : {1u, 2u, 16u})
      for (const bool hands_off : {false, true}) test(all, cards, requests, hands_off);
  std::printf("small_family_lists_test: OK\n");
  return 0;
}
