// Requests whose prompts start alike, served by the small test family (small_served.h): one of them reads the start, the others
// wait in the queue and go on behind it on the cards. Every one of them writes the ids the model writes for its text alone. On
// one card, two and four, with 1, 2, 8 and 16 places, both prompt passes, both forms of the K/V rows, greedy and sampled:
//   - a burst, with more requests than places too; prompts that share several starts of different lengths
//   - requests that come while the start is read
//   - the reader hangs up in the middle, its call fails, it leaves a full pool; one that waits hangs up
//   - requests that come while the call runs that reads the end of the start, at its first and at its last moment
//   - a pool too small for all of them, a prefix cache without room for the start
//   - a request with another start behind those that wait gets a free place in the tick it comes in, on its own copy and another
//   - the start has an image in it; the image is another one
//   - two prompts' ids are compared once, however long one waits
// No card, no model.
#include <algorithm>
#include <array>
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
#include "model/small_family/small_kernels.h"
#include "model/small_family/small_media.h"
#include "model/small_family/small_served.h"
#include "mqb/media_tower/engine.h"

namespace {
using namespace small::served;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kPage = mqb::mnemosyne::kKvPage, kGrid = 8, kStart = kPage + 460;

// The store of a server that counts what the scheduler asks of it.
struct Watched final : mqb::mnemosyne::PrefixSlots {
  using PrefixSlots::PrefixSlots;
  uint32_t compared = 0, ids = 0, went_on = 0;
  Shared shared(uint32_t from, const Ids& prompt, uint32_t same) override {
    ++compared;
    const Shared s = PrefixSlots::shared(from, prompt, same);
    ids += s.same - same;
    return s;
  }
  void go_on(uint32_t slot, const Ids& prompt, uint32_t from, uint32_t at) override {
    ++went_on;
    PrefixSlots::go_on(slot, prompt, from, at);
  }
};
Server::Form watched(Server::Form f = {}) {
  f.watched = [](mqb::mnemosyne::PlaceEngine& e, size_t bytes, mqb::mnemosyne::HostAlloc& memory) {
    return std::make_unique<Watched>(e, bytes, memory);
  };
  return f;
}
Watched& seen(Server& s) { return static_cast<Watched&>(*s.store); }

// `start`'s first `n` ids, and `own` more no other seed gives.
Ids behind(const Ids& start, uint32_t n, uint32_t own, uint32_t seed) {
  Ids p(start.begin(), start.begin() + n);
  for (const uint32_t id : prompt_of(own, seed)) p.push_back(id);
  return p;
}
// Where the second of two prompts goes on behind the first.
uint32_t point(const Ids& a, const Ids& b) {
  const uint32_t same = uint32_t(std::ranges::mismatch(a, b).in1 - a.begin());
  return (same - 1) / kGrid * kGrid;
}
void sampled(SchedRequest& r, uint64_t seed) {
  r.sampling.greedy = false;
  r.sampling.temperature = 0.8f;
  r.sampling.top_k = 20;
  r.sampling.seed = seed;
  r.sampling.has_seed = true;
}

// More requests than places, sent together: the first reads the start, and every other one goes on behind it, those without a
// place from the prefix cache. Every third samples: its ids are those of a server where it is alone.
void burst(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, model::KvForm kv, bool int8) {
  Server s(all, cards, requests, watched({.kv = kv, .defers = requests == 2, .pages = 4 * requests, .int8_pass = int8}));
  Server one(all, cards, 1, {.kv = kv, .cache = false, .int8_pass = int8});
  const uint32_t n = requests + 3;
  const Ids start = prompt_of(kStart, 7);
  std::vector<Ids> p;
  std::vector<std::shared_ptr<Asked>> a;
  for (uint32_t i = 0; i < n; ++i) {
    p.push_back(behind(start, kStart, 20 + 9 * i, 30 + i));
    a.push_back(s.ask(p[i], 24, [&](SchedRequest& r, Asked&) {
      if (i % 3 == 2) sampled(r, i);
    }));
  }
  s.run();
  for (uint32_t i = 0; i < n; ++i) {
    CHECK_EQ(a[i]->fin.cached_tokens, i == 0 ? 0u : point(p[0], p[i]));
    if (i % 3 != 2) {
      s.right(*a[i], p[i], 24);
      continue;
    }
    const auto alone = one.ask(p[i], 24, [&](SchedRequest& r, Asked&) { sampled(r, i); });
    one.run();
    Server::same(a[i]->out, alone->out, "sampled, behind another's start");
  }
  CHECK_EQ(seen(s).went_on, requests - 1);
  // the first is compared with every other one over the whole start, the others with each other behind it
  CHECK(seen(s).compared <= n * (n - 1) / 2);
  if (requests >= 8) CHECK(seen(s).ids < (n + 2) * kStart);
  std::printf("a burst of %u, %u places, %u card%s, %s rows, %s pass: one read, %u went on behind it on the cards, %u from the "
              "prefix cache; %u pairs of prompts compared, %u ids\n", n, requests, cards, cards == 1 ? "" : "s", kv == model::KvForm::Int8 ? "int8" : "bf16",
              int8 ? "the int8" : "the plain", seen(s).went_on, n - 1 - seen(s).went_on, seen(s).compared, seen(s).ids);
}

// Starts of several lengths in one burst: each goes on behind the prompt that shares most with it.
void several(std::span<l0::Context* const> all, uint32_t cards) {
  Server s(all, cards, 8, watched());
  const Ids a = prompt_of(5000, 11), b = behind(a, 4000, 900, 12), c = behind(a, 1500, 60, 13), d = behind(b, 4700, 90, 14),
            e = behind(a, 40, 300, 15), f = behind(c, 1540, 70, 16), a_again = a;
  const std::array<const Ids*, 7> p{&a, &b, &c, &d, &e, &f, &a_again};
  std::vector<std::shared_ptr<Asked>> q;
  for (const Ids* x : p) q.push_back(s.ask(*x, 16));
  s.run();
  for (size_t i = 0; i < p.size(); ++i) s.right(*q[i], *p[i], 16);
  CHECK_EQ(q[1]->fin.cached_tokens, point(a, b));
  CHECK_EQ(q[2]->fin.cached_tokens, point(a, c));
  CHECK_EQ(q[3]->fin.cached_tokens, point(b, d));
  CHECK_EQ(q[4]->fin.cached_tokens, 0u);              // too little to wait for
  CHECK_EQ(q[5]->fin.cached_tokens, point(a, c));     // ... behind what it has from the first
  CHECK_EQ(q[6]->fin.cached_tokens, point(a, a_again));
}

// An answer writes, so that a prompt is read in many calls, and the prompt `p` is read up to `to` at least.
struct Middle {
  Server& s;
  Ids first = prompt_of(40, 90);
  std::shared_ptr<Asked> writes, reads;
  Middle(Server& server, const Ids& p, uint32_t to) : s(server) {
    writes = s.ask(first, 3000);
    s.run([&] { return writes->out.size() > 3; });
    reads = s.ask(p, 12);
    s.run([&] { return at() >= to; });
    CHECK(reads->out.empty() && at() < p.size());
  }
  uint32_t at() const {   // the other place's position
    uint32_t most = 0;
    for (uint32_t q = 1; q < s.places->slots(); ++q) most = std::max(most, s.places->pos(q));
    return most;
  }
  void end() {
    s.sched->cancel(writes->job);
    s.run();
  }
};

// Requests that come while the start is read wait for the rest of it, the one that shares least goes on first.
void late(std::span<l0::Context* const> all, uint32_t cards, model::KvForm kv) {
  Server s(all, cards, 8, watched({.kv = kv}));
  const Ids p = prompt_of(5600, 21);
  Middle m(s, p, 700);
  const uint32_t at = m.at();
  const Ids q = behind(p, 4100, 130, 22), r = behind(p, at + 100, 130, 23);
  const auto a = s.ask(q, 12), b = s.ask(r, 12);
  s.run([&] { return m.reads->done && a->done && b->done; });
  m.end();
  s.right(*m.reads, p, 12);
  s.right(*a, q, 12);
  s.right(*b, r, 12);
  CHECK_EQ(a->fin.cached_tokens, point(p, q));
  CHECK_EQ(b->fin.cached_tokens, point(p, r));
  CHECK_EQ(seen(s).went_on, 2u);
  // the two that come are compared with the prompt that is read and one with the other, once, however many calls it takes
  CHECK(seen(s).compared <= 3);
}

// A first request alone, and the others come while the call runs that reads the end of their system prompt: as it begins, or as it
// ends. They find the reader past the point. Where the first chat keeps its state there (`keeps`) every one of them starts at it;
// else one of them reads on from the last block's end, and the rest go on behind that one. The prompt's end lies more than a quarter
// of a block behind that block: whoever comes while its snapshot is copied waits for it (SlotCacheIface::coming).
void beside_the_first(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, model::KvForm kv, bool int8, bool ends, bool keeps) {
  // the copies' ring has room for every save: where it is full a snapshot is left out, and the next one reads from the block before
  Server s(all, cards, requests, watched({.kv = kv, .pages = 4 * requests, .int8_pass = int8, .first_keeps = keeps,
                                          .ring = {.buffer = 1 << 20, .part = 1 << 16, .hits = 1 << 20, .saves = 32 << 20}}));
  constexpr uint32_t kSystem = kPage + 700;
  const uint32_t n = requests + 2, at = kSystem / kGrid * kGrid;
  const Ids start = prompt_of(kSystem, 91);
  std::vector<Ids> p;
  for (uint32_t i = 0; i < n; ++i) p.push_back(behind(start, kSystem, i == 0 ? 300 : 20 + 9 * i, 92 + i));
  std::vector<std::shared_ptr<Asked>> a;
  const auto ask = [&](uint32_t i) { a.push_back(s.ask(p[i], 12, [&](SchedRequest& r, Asked&) { r.system = kSystem; })); };
  uint32_t calls = 0;
  small::in_prompt_calls([&](bool over, uint32_t, uint32_t pos, uint32_t rows) {
    if (over != ends || calls != 0 || pos > at || pos + rows <= at) return;
    ++calls;
    for (uint32_t i = 1; i < n; ++i) ask(i);
  });
  ask(0);
  s.run();
  small::in_prompt_calls({});
  CHECK_EQ(calls, 1u);
  for (uint32_t i = 0; i < n; ++i) s.right(*a[i], p[i], 12);
  uint32_t there = 0, block = 0;
  for (uint32_t i = 1; i < n; ++i) there += a[i]->fin.cached_tokens == at, block += a[i]->fin.cached_tokens == kPage;
  std::printf("others come as the call that reads the system prompt's end %s, %u places, %u card%s, the first %s: %u start at its end, %u at the block before\n",
              ends ? "ends" : "begins", requests, cards, cards == 1 ? "" : "s", keeps ? "keeps its state" : "keeps nothing", there, block);
  for (uint32_t i = 1; i < n; ++i)
    if (a[i]->fin.cached_tokens != at) std::printf("  request %u of %u starts at %u, place %d; %llu snapshots left out\n", i, n, a[i]->fin.cached_tokens, a[i]->fin.slot, (unsigned long long)s.store->left_out());
  CHECK_EQ(a[0]->fin.cached_tokens, 0u);
  CHECK_EQ(there, keeps ? n - 1 : n - 2);
  CHECK_EQ(block, keeps ? 0u : 1u);
}
// A request that comes alone has its place in the tick it comes in, whatever else is on its way to the server.
void no_wait_for_company(std::span<l0::Context* const> all, uint32_t cards) {
  Server s(all, cards, 4, watched());
  const Ids first = prompt_of(40, 95), p = behind(prompt_of(kStart, 96), kStart, 200, 97);
  const auto writes = s.ask(first, 200);
  s.run([&] { return writes->out.size() > 3; });
  s.sched->incoming(1);
  const auto a = s.ask(p, 12, [&](SchedRequest& r, Asked&) { r.system = kStart; });
  s.sched->tick();
  CHECK_EQ(s.sched->waiting(), size_t(0));
  s.sched->incoming(-1);
  s.run();
  s.right(*a, p, 12);
  s.right(*writes, first, 200);
}

enum class Gone { Cancelled, Failed, WaiterCancelled };
// The reader leaves in the middle of the start, or one that waits for it: the others read on and write what they write alone.
void gone(std::span<l0::Context* const> all, uint32_t cards, Gone how) {
  Server s(all, cards, 8, watched());
  const Ids p = prompt_of(5600, 31);
  Middle m(s, p, 2 * kPage + 200);
  std::vector<Ids> q;
  std::vector<std::shared_ptr<Asked>> a;
  for (uint32_t i = 0; i < 4; ++i) {
    q.push_back(behind(p, 5400, 40 + 11 * i, 32 + i));
    a.push_back(s.ask(q[i], 12));
  }
  s.sched->tick();
  CHECK_EQ(s.sched->waiting(), size_t(4));
  const uint32_t at = m.at();
  CHECK(at < 5400);
  if (how == Gone::Cancelled) s.sched->cancel(m.reads->job);
  else if (how == Gone::WaiterCancelled) s.sched->cancel(a[1]->job);
  else if (cards > 1) small::lose_send(1);
  else s.served[0]->copy().conductor().lose(1);
  s.run([&] { return m.reads->done && std::ranges::all_of(a, [](const auto& x) { return x->done != 0; }); });
  m.end();
  if (how == Gone::Cancelled) CHECK_EQ(int(m.reads->fin.reason), int(Finish::Cancelled));
  else s.right(*m.reads, p, 12);
  for (uint32_t i = 0; i < 4; ++i) {
    if (how == Gone::WaiterCancelled && i == 1) {
      CHECK(a[i]->done == 1 && a[i]->out.empty() && a[i]->fin.reason == Finish::Cancelled);
      continue;
    }
    s.right(*a[i], q[i], 12);
    if (how == Gone::Cancelled && i == 0) CHECK(a[i]->fin.cached_tokens >= 2 * kPage);   // it goes on with the rows that were read
    else CHECK_EQ(a[i]->fin.cached_tokens, point(p, q[i]));
  }
  std::printf("%s at %u of 5,400 shared ids, %u card%s: OK\n", how == Gone::Cancelled ? "the reader hung up"
              : how == Gone::Failed ? "the reader's call failed" : "one that waits hung up", at, cards, cards == 1 ? "" : "s");
}

// Pages for an answer that grows and one prompt: the reader leaves the pool for the answer's page, and those that waited for it do
// not wait for its return. `tight`: the prefix cache has room for next to nothing.
void full_pool(std::span<l0::Context* const> all, uint32_t cards, bool tight) {
  small::lends_pages(false);
  uint32_t paused = 0;
  for (const uint32_t left : {24u, 44u, 60u, 80u}) {
    Server s(all, cards, 4, watched({.drafts = left % 8 == 0, .pages = 5, .store = size_t(tight ? 100'000 : 64 << 20)}));
    const Ids first = prompt_of(kPage - 40, 50), p = prompt_of(2 * kPage - 100, 70), q = behind(p, 2 * kPage - 200, 60, 71),
              r = behind(p, 2 * kPage - 200, 70, 72);
    const auto w = s.ask(first, kPage + 200);
    s.run([&] { return first.size() + w->out.size() + left >= 2 * kPage; });
    const auto a = s.ask(p, 10), b = s.ask(q, 10), c = s.ask(r, 10);
    s.run([&] { return a->done || (s.sched->active() == 1 && s.sched->waiting() == 3); });
    paused += a->done == 0;
    s.run();
    s.right(*w, first, kPage + 200);
    s.right(*a, p, 10);
    s.right(*b, q, 10);
    s.right(*c, r, 10);
  }
  small::lends_pages(true);
  std::printf("a full pool, %u card%s%s: the reader left it in %u of 4 runs\n", cards, cards == 1 ? "" : "s", tight ? ", a prefix cache with little room" : "", paused);
  CHECK(paused != 0);
}

// A prefix cache with no room for the start: those with a place go on behind it on the cards all the same, and of those without one
// the first reads it again for the others.
void full_cache(std::span<l0::Context* const> all, uint32_t cards) {
  Server s(all, cards, 2, watched({.store = 4096}));
  const Ids start = prompt_of(kStart, 41);
  std::vector<Ids> p;
  std::vector<std::shared_ptr<Asked>> a;
  for (uint32_t i = 0; i < 6; ++i) p.push_back(behind(start, kStart, 30 + i, 42 + i)), a.push_back(s.ask(p[i], 12));
  s.run();
  for (uint32_t i = 0; i < 6; ++i) s.right(*a[i], p[i], 12);
  CHECK_EQ(a[1]->fin.cached_tokens, point(p[0], p[1]));
  CHECK(seen(s).went_on >= 2);
}

// Requests that wait for a prompt are no one's turn: one with another start behind them has its place in the tick it comes in,
// with one place free and with several; and a copy whose queue holds only such requests takes one from a copy without a place.
void nobodys_turn(std::span<l0::Context* const> all, uint32_t places) {
  Server s(all, 1, places, watched());
  const Ids p = prompt_of(5600, 51), other = prompt_of(70, 52);
  Middle m(s, p, 300);
  std::vector<std::shared_ptr<Asked>> wait;
  std::vector<Ids> q;
  for (uint32_t i = 0; i < 3; ++i) q.push_back(behind(p, 5000, 40 + i, 53 + i)), wait.push_back(s.ask(q[i], 8));
  const auto next = s.ask(other, 8);
  s.sched->tick();
  CHECK(next->fin.slot >= 0 || !next->out.empty() || s.sched->active() == 3);
  CHECK_EQ(s.sched->active(), size_t(3));
  CHECK_EQ(s.sched->waiting(), size_t(3));
  s.run([&] { return next->done != 0; });
  CHECK(m.reads->out.empty());   // while the start is still read
  s.run([&] { return std::ranges::all_of(wait, [](const auto& x) { return x->done != 0; }); });
  m.end();
  s.right(*next, other, 8);
  for (uint32_t i = 0; i < 3; ++i) s.right(*wait[i], q[i], 8);
}
void from_the_other_copy(std::span<l0::Context* const> all) {
  Server s(all, 1, 2, watched({.copies_of_it = 2}));
  const Ids p = prompt_of(5600, 61);
  std::vector<std::shared_ptr<Asked>> a;
  std::vector<Ids> q;
  for (uint32_t i = 0; i < 9; ++i) {
    q.push_back(i % 3 == 2 ? prompt_of(60 + i, 62 + i) : behind(p, 5200, 30 + i, 62 + i));
    a.push_back(s.ask(q[i], 20));
  }
  s.run();
  for (uint32_t i = 0; i < 9; ++i) s.right(*a[i], q[i], 20);
  uint32_t whole = 0;
  for (uint32_t i = 0; i < 9; ++i) whole += i % 3 != 2 && a[i]->fin.cached_tokens == 0;
  CHECK(whole <= 2);   // each copy reads the start once
}

// The start has an image in it: prompts with the same one share its rows, one with another image shares what lies before it.
void pictures(std::span<l0::Context* const> all, uint32_t cards) {
  Server s(all, cards, 8, watched());
  const small::SmallUnits units{{}};
  const mqb::media_tower::Engine::Seat seat{.units = &units, .card = all[cards - 1], .number = cards - 1};
  mqb::media_tower::Engine engine({&seat, 1});
  struct Prompt {
    mqb::media_tower::Placed placed;
    Ids reads;
  };
  const Ids before = prompt_of(600, 71), after = prompt_of(1000, 72);
  const auto prompt = [&](char with, uint32_t seed) {
    std::string text;
    for (uint32_t i = 0; i < 8 * 40; ++i) text += char(with + i % 20);
    const mqb::media_tower::File file = small::file_of(text);
    std::vector<mqb::media_tower::Rows> rows;
    rows.push_back(engine.encode(file, engine.probe(file), [] { return false; }));
    const Ids stands = small::tower_ids(text), own = prompt_of(30 + seed, seed);
    Ids ids = before, reads = before;
    ids.push_back(small::kFilePad), reads.insert(reads.end(), stands.begin(), stands.end());
    for (Ids* x : {&ids, &reads}) x->insert(x->end(), after.begin(), after.end()), x->insert(x->end(), own.begin(), own.end());
    return Prompt{mqb::media_tower::place(ids, rows, engine.layouts()), reads};
  };
  std::vector<Prompt> p;
  for (const auto& [with, seed] : {std::pair{'a', 81u}, {'a', 82u}, {'b', 83u}, {'a', 84u}, {'b', 85u}}) p.push_back(prompt(with, seed));
  std::vector<std::shared_ptr<Asked>> a;
  for (const Prompt& x : p)
    a.push_back(s.ask(x.placed.ids, 16, [&](SchedRequest& r, Asked&) {
      r.keys = x.placed.keys;
      r.media = std::make_shared<const mqb::media_tower::Placed>(x.placed);
    }));
  s.run();
  for (size_t i = 0; i < p.size(); ++i) s.right(*a[i], p[i].reads, 16);
  std::printf("a start with an image, %u card%s: %u, %u, %u, %u and %u ids not read again\n", cards, cards == 1 ? "" : "s", a[0]->fin.cached_tokens,
              a[1]->fin.cached_tokens, a[2]->fin.cached_tokens, a[3]->fin.cached_tokens, a[4]->fin.cached_tokens);
  CHECK(a[1]->fin.cached_tokens > 1600 && a[3]->fin.cached_tokens > 1600 && a[4]->fin.cached_tokens > 1600);
  const uint32_t before_it = point(p[0].placed.keys, p[2].placed.keys);
  CHECK(before_it <= before.size());
  CHECK_EQ(a[2]->fin.cached_tokens, before_it);
}
}  // namespace

int main(int argc, char** argv) {   // a number of cards: the parts on so many; 0: those on copies of one card
  const int only = argc > 1 ? std::atoi(argv[1]) : -1;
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
    if (only >= 0 && uint32_t(only) != cards) continue;
    for (const uint32_t requests : {1u, 2u, 8u, 16u})
      for (const bool int8 : {false, true})
        for (const auto kv : {model::KvForm::Bf16, model::KvForm::Int8}) burst(all, cards, requests, kv, int8);
    for (const bool ends : {false, true}) {
      for (const uint32_t requests : {1u, 2u, 8u, 16u})
        for (const bool keeps : {true, false}) beside_the_first(all, cards, requests, model::KvForm::Bf16, false, ends, keeps);
      beside_the_first(all, cards, 8, model::KvForm::Int8, false, ends, true);
      beside_the_first(all, cards, 8, model::KvForm::Int8, true, ends, true);
      beside_the_first(all, cards, 8, model::KvForm::Bf16, true, ends, true);
    }
    no_wait_for_company(all, cards);
    several(all, cards);
    for (const auto kv : {model::KvForm::Bf16, model::KvForm::Int8}) late(all, cards, kv);
    for (const Gone how : {Gone::Cancelled, Gone::Failed, Gone::WaiterCancelled}) gone(all, cards, how);
    for (const bool tight : {false, true}) full_pool(all, cards, tight);
    full_cache(all, cards);
    pictures(all, cards);
  }
  if (only <= 0) {
    for (const uint32_t places : {3u, 8u}) nobodys_turn(all, places);
    from_the_other_copy(all);
  }
  std::printf("small_family_shared_test: OK\n");
  return 0;
}
