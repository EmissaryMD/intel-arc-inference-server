// A K/V pool that is full, under the scheduler, on the small family (small_served.h): who leaves the cards for the page an
// answer needs (mqb/scheduler/mqb_scheduler.h). Every request writes the ids its text has alone, all it asked for:
//   - one answer beside one prompt that is read, on one card, two and four, with room in host memory, without, and without a
//     store: the prompt leaves; with room it is read on where it stood
//   - one answer, and several, beside as many prompts as there are places, for 2 to 16 requests, on a pool that lends and
//     one that does not, on one copy and two
//   - a prompt that came before the answer gives way once; beside the next answer it stays, and that one waits
//   - three requests that grow to more than the pool holds of any two take turns, and all end
//   - a request that waits so and is cancelled ends then, and leaves nothing behind
//   - the pool grows to its most first, then the prompt leaves
//   - a request that is alone on the cards and gets no page ends with an error that says so, never with its length; so
//     does one whose start they cannot hold, and the next goes on
// No card, no model.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_served.h"

namespace {
using namespace small::served;
using mqb::mnemosyne::kKvPage;

enum class Host { Room, None, NoStore };

struct Sent {
  std::vector<uint32_t> prompt;
  uint32_t n = 0;
  std::shared_ptr<Asked> asked;
};
Sent send(Server& s, uint32_t length, uint32_t seed, uint32_t n) {
  Sent x{prompt_of(length, seed), n, {}};
  x.asked = s.ask(x.prompt, n);
  return x;
}
void right(const Server& s, const Sent& x) { s.right(*x.asked, x.prompt, x.n); }
size_t at(const Sent& x) { return x.prompt.size() + x.asked->out.size(); }   // the positions it holds, but one

// An answer 40 ids before its third page, the pool's last pages under a prompt that takes 300 calls to read.
void one_reader(std::span<l0::Context* const> all, uint32_t cards, Host host, bool leaves) {
  small::lends_pages(false);
  Server s(all, cards, 2, {.cache = host != Host::NoStore, .pages = 8, .length = 8 * kKvPage,
                           .store = host == Host::Room ? size_t(64) << 20 : 4096});
  const Sent a = send(s, kKvPage - 40, 50, 2 * kKvPage + 500);
  s.run([&] { return at(a) >= 2 * kKvPage - 40; });
  const Sent b = send(s, 5 * kKvPage - 100, 51, 50);
  uint32_t stood = 0;
  s.run([&] {
    if (s.sched->waiting() != 0 && stood != 0) return true;
    stood = s.served[0]->pos(1);
    return false;
  });
  CHECK(stood != 0 && stood < b.prompt.size());
  CHECK(a.asked->done == 0 && b.asked->done == 0 && b.asked->out.empty() && at(a) < 3 * kKvPage);
  if (leaves) {
    s.sched->cancel(b.asked->job);
    s.run();
    CHECK(b.asked->fin.reason == Finish::Cancelled && b.asked->done == 1 && b.asked->out.empty());
    return right(s, a);
  }
  s.run([&] { return s.sched->waiting() == 0; });
  if (host == Host::Room) CHECK(s.served[0]->pos(1) >= stood);   // its place again, the one that holds nothing
  s.run();
  right(s, a);
  right(s, b);
  std::printf("one reader, %u card%s, %s: it left at %u of %zu ids\n", cards, cards == 1 ? "" : "s",
              host == Host::Room ? "room in host memory" : host == Host::None ? "none there" : "no store", stood, b.prompt.size());
}

// `writers` answers of a copy, 20 ids before their third pages, and prompts in every other place: as many of them as are read at
// once, at most four, hold all the pages that are left.
void many(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, uint32_t writers, bool lends, uint32_t copies = 1) {
  small::lends_pages(lends);
  const uint32_t pool = 2 * writers + 3 * std::min({requests - writers, 4u, (small::kMaxPages - 2 * writers) / 3});
  Server s(all, cards, requests, {.copies_of_it = copies, .pages = lends ? pool - small::kLends : pool, .length = 5 * kKvPage});
  writers *= copies, requests *= copies;
  std::vector<Sent> sent;
  for (uint32_t w = 0; w < writers; ++w) sent.push_back(send(s, kKvPage - 100 - w, 100 + w, kKvPage + 400));
  s.run([&] { return std::ranges::any_of(sent, [](const Sent& x) { return at(x) >= 2 * kKvPage - 20; }); });
  for (uint32_t r = writers; r < requests; ++r) sent.push_back(send(s, 2 * kKvPage - 100 - 7 * r, 200 + r, 10 + 3 * r));
  s.sched->tick();
  uint32_t left = 0;
  size_t before = s.sched->waiting();
  s.run([&] {
    left += s.sched->waiting() > before;
    before = s.sched->waiting();
    return false;
  });
  for (const Sent& x : sent) right(s, x);
  std::printf("%u answers beside %u prompts, %u cop%s of %u card%s%s: one left the full pool %u times\n", writers, requests - writers,
              copies, copies == 1 ? "y" : "ies", cards, cards == 1 ? "" : "s", lends ? ", pages lent" : "", left);
  CHECK(left != 0);
}

// `long_one` came before `b` and starts behind it, for want of pages. It leaves for b's third page; beside d it stays. The
// answers before b and d end 40 ids before those pages are due, so that long_one is still read then.
void gives_way_once(std::span<l0::Context* const> all, uint32_t cards) {
  small::lends_pages(false);
  Server s(all, cards, 4, {.pages = 8, .length = 8 * kKvPage});
  const auto cut = [&](const Sent& x) {
    s.sched->cancel(x.asked->job);
    s.run([&] { return x.asked->done != 0 && s.sched->waiting() == 0; });
    CHECK(x.asked->fin.reason == Finish::Cancelled);
    const std::vector<uint32_t> want = s.alone(x.prompt, uint32_t(x.asked->out.size()));
    CHECK(x.asked->out == want);
  };
  const Sent c = send(s, 2 * kKvPage + 300, 70, kKvPage + 1500);
  s.run([&] { return !c.asked->out.empty(); });
  const Sent long_one = send(s, 5 * kKvPage - 100, 71, 50);
  const Sent b = send(s, kKvPage - 50, 72, 5 * kKvPage);
  s.run([&] { return at(b) >= 2 * kKvPage - 40; });
  cut(c);
  s.run([&] { return s.sched->waiting() != 0; });   // long_one left
  CHECK(b.asked->done == 0 && long_one.asked->done == 0 && long_one.asked->out.empty() && at(b) >= 2 * kKvPage - 1);
  const Sent d = send(s, kKvPage - 50, 73, kKvPage + 700);
  s.run([&] { return at(d) >= 2 * kKvPage - 40; });
  cut(b);
  CHECK(at(d) < 2 * kKvPage && long_one.asked->out.empty());
  s.run([&] { return s.sched->waiting() != 0; });   // d
  CHECK(at(d) >= 2 * kKvPage - 1 && long_one.asked->out.empty());
  const size_t stood = d.asked->out.size();
  s.run([&] { return !long_one.asked->out.empty(); });
  CHECK_EQ(d.asked->out.size(), stood);
  s.run();
  right(s, long_one);
  right(s, d);
}

// Three requests of which the pool holds two at their start and not two at their end: each comes to one page more than
// it starts with. One that left goes on where it stood or is computed again, and leaves no more often than pages are asked for.
void take_turns(std::span<l0::Context* const> all, uint32_t cards, Host host, uint32_t pages) {
  small::lends_pages(false);
  Server s(all, cards, 3, {.cache = host != Host::NoStore, .pages = 2 * pages + 3, .length = (pages + 2) * kKvPage,
                           .store = host == Host::Room ? size_t(64) << 20 : 4096});
  std::vector<Sent> sent;
  for (uint32_t r = 0; r < 3; ++r) sent.push_back(send(s, pages * kKvPage - 150 - 30 * r, 60 + r, kKvPage + 350));
  uint32_t left = 0;
  size_t before = SIZE_MAX;
  s.run([&] {
    left += s.sched->waiting() > before;
    before = s.sched->waiting();
    CHECK(left <= 12);
    return false;
  });
  CHECK(left != 0);
  for (const Sent& x : sent) right(s, x);
  std::printf("three in turn, %u card%s, prompts of %u page%s: one left the full pool %u times\n", cards, cards == 1 ? "" : "s", pages,
              pages == 1 ? "" : "s", left);
}

void lent_then_left(std::span<l0::Context* const> all, uint32_t cards) {
  small::lends_pages(true);
  Server s(all, cards, 2, {.pages = 4, .length = 10 * kKvPage});
  const Sent a = send(s, kKvPage - 40, 80, 3 * kKvPage);
  s.run([&] { return at(a) >= 3 * kKvPage - 40; });
  const Sent b = send(s, 6 * kKvPage - 100, 81, 40);
  uint32_t most = 0;
  s.run([&] {
    most = std::max(most, s.served[0]->pages().now);
    return s.sched->waiting() != 0 && most == 4 + small::kLends && at(a) >= 3 * kKvPage;
  });
  CHECK_EQ(most, 4 + small::kLends);
  CHECK(a.asked->done == 0 && b.asked->done == 0 && b.asked->out.empty());
  s.run();
  right(s, a);
  right(s, b);
  CHECK_EQ(s.served[0]->pages().borrowed, 0u);
}

// The lender keeps what it was to lend.
void nobody_left(std::span<l0::Context* const> all, uint32_t cards) {
  small::lends_pages(true);
  Server s(all, cards, 2, {.pages = 2, .length = 8 * kKvPage});
  const Sent a = send(s, kKvPage - 40, 90, 2 * kKvPage);
  s.run([&] { return !a.asked->out.empty(); });
  small::lends_pages(false);
  s.run();
  CHECK(a.asked->fin.reason == Finish::Error && a.asked->fin.fault == Finish::Pool);
  CHECK(a.asked->fin.error.contains("kv pool full"));
  CHECK(at(a) >= 2 * kKvPage && at(a) <= 2 * kKvPage + 1);
  const std::vector<uint32_t> want = s.alone(a.prompt, a.n);
  CHECK(std::equal(a.asked->out.begin(), a.asked->out.end(), want.begin()));
  const Sent b = send(s, 3 * kKvPage, 91, 5), c = send(s, 60, 92, 5);   // b's start needs more than there is, c's does not
  s.run();
  CHECK(b.asked->fin.reason == Finish::Error && b.asked->fin.fault == Finish::Pool && b.asked->out.empty());
  right(s, c);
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
  small::drafts_wrong_from(UINT32_MAX);
  for (const uint32_t cards : {1u, 2u, 4u}) {
    one_reader(all, cards, Host::Room, false);
    one_reader(all, cards, Host::Room, true);
    gives_way_once(all, cards);
    nobody_left(all, cards);
  }
  for (const uint32_t cards : {1u, 2u}) {
    one_reader(all, cards, Host::None, false);
    one_reader(all, cards, Host::NoStore, false);
    one_reader(all, cards, Host::NoStore, true);
    for (const Host host : {Host::Room, Host::None, Host::NoStore})
      for (const uint32_t pages : {1u, 2u}) take_turns(all, cards, host, pages);
    lent_then_left(all, cards);
    for (const uint32_t requests : {2u, 4u, 8u, 16u}) many(all, cards, requests, 1, requests % 8 == 0);
    for (const uint32_t requests : {4u, 16u}) many(all, cards, requests, 3, requests == 4);
  }
  many(all, 4, 8, 2, true);
  for (const uint32_t cards : {1u, 2u}) many(all, cards, 4, 2, cards == 2, 2);
  std::printf("small_family_full_pool_test: OK\n");
  return 0;
}
