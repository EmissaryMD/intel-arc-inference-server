// Old words between the cards, on the small test family with boxes of words that are each their own flag, as
// kernels/cards/mail.h crosses: a reader takes a word that lies in its box for the one it waits for. Served, on two cards and
// four, for 1 and 16 requests, in steps of a row a request and in lists that verify drafts:
//   - old words, and nothing that makes a call suspect: other ids than the text's. It is what the rest is held against
//   - behind the start's first row they are taken out. A first row that was slow while the machine swapped runs again, and a
//     third such row ends the start
//   - a call that was slow while the machine swapped is computed again: the text's ids
//   - words a list behind a failed step sends once its readers have given up: the crossings start from zero behind them
//   - calls that were fast while the machine swapped look at nothing, and slow ones without swapping are not computed again
//   - two slow calls in a row are computed again, the third ends the request with what to change, and the next is served
//   - a reader that gave up in a prompt call takes that call's requests before their first id is out
// No card, no model.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_drafter.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_served.h"

namespace {
using namespace small::served;
constexpr uint32_t kIds = 40, kSlowMs = 150;   // of an answer; what a slow call stands for
constexpr uint64_t kMs = 1'000'000;

std::atomic<uint32_t> looks{0};   // at what the machine swapped
// The machine has swapped `each` bytes more at every look; a call is slow from `slow_ms` on.
void host(Server& s, uint64_t each, uint64_t slow_ms) {
  looks = 0;
  s.served[0]->copy().conductor().watch_host([each] { return common::HostSwap{(looks += 1) * each}; }, slow_ms * kMs);
}
constexpr uint64_t kSwaps = uint64_t(1) << 30;

struct Answers {
  std::vector<std::pair<std::shared_ptr<Asked>, std::vector<uint32_t>>> all;
  Answers(Server& s, uint32_t requests) {
    for (uint32_t i = 0; i < requests; ++i) {
      const std::vector<uint32_t> p = prompt_of(20 + 9 * i, 40 + i);
      all.emplace_back(s.ask(p, kIds), p);
    }
    s.run([&] { return std::ranges::all_of(all, [](const auto& a) { return a.first->out.size() > 6; }); });
  }
  uint32_t wrong(Server& s) {
    s.run();
    return uint32_t(std::ranges::count_if(all, [&](const auto& a) { return a.first->out != s.alone(a.second, kIds); }));
  }
  void right(Server& s) {
    s.run();
    for (const auto& [a, p] : all) s.right(*a, p, kIds);
  }
};

void old_words(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, bool drafts) {
  const Server::Form form{.drafts = drafts, .copies = drafts, .cache = false, .word_boxes = true};
  {
    Server s(all, cards, requests, form);
    Answers a(s, requests);
    small::leave_words(cards - 1);
    CHECK(a.wrong(s) > 0);
  }
  Server s(all, cards, requests, form);
  small::leave_words(cards - 1);
  s.served[0]->settle_memory();
  Answers first(s, requests);
  first.right(s);

  host(s, kSwaps, kSlowMs / 2);
  Answers a(s, requests);
  small::leave_words(cards - 1);
  small::slow_sends(1, kSlowMs);
  a.right(s);
  CHECK_EQ(small::sends_to_slow(), 0u);
  CHECK(looks > 0);
}

void first_row(std::span<l0::Context* const> all, uint32_t cards) {
  Server s(all, cards, 1, {.cache = false, .word_boxes = true});
  mqb::serve::MqbServed& m = *s.served[0];
  uint32_t n = 0;
  uint64_t moved = 0;
  // every row counts as slow; the machine swaps until the look after `until`
  const auto swaps = [&](uint32_t until) {
    n = 0;
    m.copy().conductor().watch_host([&, until] { return common::HostSwap{moved += n++ < until ? kSwaps : 0}; }, 0);
  };
  swaps(3);
  small::leave_words(cards - 1);
  m.settle_memory();
  CHECK(n > 3);
  swaps(UINT32_MAX);
  std::string why;
  try {
    m.settle_memory();
  } catch (const common::HostShort& e) {
    why = e.what();
  }
  CHECK(why.contains("three times") && why.contains("--prefix-cache-gb"));
  host(s, 0, 1500);
  Answers(s, 1).right(s);
}

void late(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests) {
  Server s(all, cards, requests, {.cache = false, .word_boxes = true, .projects = true});
  for (uint32_t nth = 1; nth <= 2 * cards; ++nth) {   // on either side of a step and of a draft
    Answers a(s, requests);
    small::late_words(40);
    small::lose_send(nth);
    a.right(s);
    CHECK_EQ(small::sends_to_lose(), 0u);
    small::late_words(0);
  }
}

void suspects(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests) {
  Server s(all, cards, requests, {.drafts = false, .copies = false, .cache = false, .word_boxes = true});
  host(s, kSwaps, 15'000);
  Answers(s, requests).right(s);
  CHECK_EQ(looks.load(), 0u);

  host(s, 0, kSlowMs / 2);
  Answers still(s, requests);
  small::slow_sends(4, kSlowMs);
  still.right(s);   // computed again, the third call would have ended them
  CHECK_EQ(small::sends_to_slow(), 0u);
  CHECK(looks >= 4);

  host(s, kSwaps, kSlowMs / 2);
  Answers twice(s, requests);
  small::slow_sends(2, kSlowMs);
  twice.right(s);

  Answers thrice(s, requests);
  small::slow_sends(UINT32_MAX, kSlowMs);
  s.run();
  small::slow_sends(0, 0);
  for (const auto& [a, p] : thrice.all) {
    CHECK_EQ(int(a->fin.reason), int(Finish::Error));
    CHECK(a->fin.error.contains("a third time in a row") && a->fin.error.contains("short of memory") &&
          a->fin.error.contains("--prefix-cache-gb"));
    const std::vector<uint32_t> want = s.alone(p, kIds);
    CHECK(a->out.size() < kIds && std::equal(a->out.begin(), a->out.end(), want.begin()));
  }
  Answers(s, requests).right(s);
}

void prompt_gave_up(std::span<l0::Context* const> all, uint32_t cards) {
  Server s(all, cards, 2, {.cache = false, .word_boxes = true});
  mqb::engine::Copy& copy = s.served[0]->copy();
  const std::vector<uint32_t> p = prompt_of(30, 3);
  small::gives_up(cards - 1);
  const mqb::prefill::Run run{.request = 0, .ids = p, .last = true};
  std::string why;
  try {
    (void)copy.read({.runs = {&run, 1}});
  } catch (const std::exception& e) {
    why = e.what();
  }
  CHECK(why.contains("the prompt pass: card " + std::to_string(cards - 1) + ": a crossing's reader waited out its bound"));
  CHECK(copy.conductor().lost(0) && !copy.conductor().lost(1));
  copy.conductor().reset(0);
  small::gives_up(0);
  const auto a = s.ask(p, kIds);
  s.run();
  s.right(*a, p, kIds);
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
  for (const uint32_t cards : {2u, 4u}) {
    for (const uint32_t requests : {1u, 16u}) {
      for (const bool drafts : {false, true}) old_words(all, cards, requests, drafts);
      late(all, cards, requests);
      suspects(all, cards, requests);
      std::printf("small_family_mail_test: %u cards, %u requests OK\n", cards, requests);
    }
    first_row(all, cards);
    prompt_gave_up(all, cards);
  }
  std::printf("small_family_mail_test: OK\n");
  return 0;
}
