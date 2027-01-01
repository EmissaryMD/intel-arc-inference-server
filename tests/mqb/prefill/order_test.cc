// The order of the chunks in flight (mqb/prefill/order.h) from units' facts alone, for one to four lanes: every order keeps
// what the facts say, whatever they are; and where the units leave room for it, each crossing has another chunk's work
// beside it that takes as long. A cut everywhere is taken only where it is surely faster. Units that cards compute alone stand
// beside each other, and units alike on every card have one order on any number of cards. A walk takes the order of the typical
// one near it (cut.h) where that is surely faster by its own units, and an hour of chats has a few typical walks. Host only.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/order.h"
#include "mqb/prefill/order_rules.h"

namespace {

using mqb::prefill::Cuts;
using mqb::prefill::Order;
using mqb::prefill::Unit;
using mqb::prefill::test::Chunks;

constexpr uint64_t kUs = 60'000'000, kCopied = 8'600;   // a microsecond's multiply-adds, its bytes over the link

// Layers of a short unit and a long one, both of which send rows; the long one keeps scratch between its halves where it
// is cut. A long one computes experts.
std::vector<Unit> layers(uint32_t n, bool cut) {
  std::vector<Unit> all;
  for (uint32_t l = 0; l < n; ++l) {
    const uint32_t before = 3 * l, own = 1u << (l % 2);
    all.push_back({.macs = 300 * kUs, .sends = 450 * kCopied, .reads = l % 2 ? before + 2 : 0, .leaves = before + 1, .writes = 4});
    const Unit rest{.macs = 500 * kUs, .sends = 450 * kCopied, .reads = before + 3, .leaves = before + 3, .ahead = l + 1, .writes = own};
    if (!cut) {
      all.push_back(rest);
      all.back().macs *= 2;
      continue;
    }
    all.push_back({.macs = 500 * kUs, .reads = before + 3, .leaves = before + 2, .ahead = l + 1, .writes = own, .keeps = own});
    all.push_back(rest);
  }
  return all;
}

// A walk's chunks at each of the Cuts.
using Forms = std::array<Chunks, mqb::prefill::kCuts>;
Forms same(const Chunks& chunks) { return {chunks, chunks, chunks}; }
// The same units with twice the work: where these are the plain form, the other one is taken.
Chunks slow(Chunks chunks) {
  for (std::vector<Unit>& units : chunks)
    for (Unit& u : units) u.macs *= 2;
  return chunks;
}

// The plain order over the chunks, over them as the cut where rows cross, and the searched one. `places`: of the read ahead.
void held(const Chunks& chunks, uint32_t lanes, uint32_t places, const char* what) {
  for (const Forms& forms : {same(chunks), Forms{slow(chunks), chunks, chunks}, Forms{slow(chunks), slow(chunks), chunks}}) {
    const Order o = mqb::prefill::order(forms, lanes, 1, places);
    const std::string why = mqb::prefill::test::problem(forms[size_t(o.cuts)], lanes, places, o.steps);
    if (!why.empty()) {
      std::fprintf(stderr, "%s, %zu chunks, %u lanes, %u places, cuts %u: %s\n", what, chunks.size(), lanes, places, uint32_t(o.cuts), why.c_str());
      std::exit(1);
    }
    // units alike on every card: the same order, by the same estimate, on any number of them
    for (const uint32_t cards : {1u, 2u, 3u, 4u}) {
      const Order again = mqb::prefill::order(forms, lanes, cards, places);
      CHECK(o.steps == again.steps && o.cuts == again.cuts && o.us == again.us && o.idle_us == again.idle_us);
    }
  }
}

// The share of the crossings, but for the first and last of each chunk, that have no work as long as the copy beside them.
double alone(const Chunks& chunks, const std::vector<uint32_t>& steps) {
  std::vector<size_t> at(chunks.size(), 0);
  std::vector<double> beside(chunks.size(), 0);
  uint32_t bare = 0, crossings = 0;
  for (const uint32_t c : steps) {
    const std::vector<Unit>& units = chunks[c];
    const size_t u = at[c]++;
    if (u > 6 && u + 6 < units.size() && units[u - 1].sends) {
      ++crossings;
      if (beside[c] < mqb::prefill::copy_us(units[u - 1])) ++bare;
    }
    for (size_t o = 0; o < chunks.size(); ++o)
      if (o != c) beside[o] += mqb::prefill::work_us(units[u]);
    beside[c] = 0;
  }
  return crossings ? double(bare) / crossings : 0;
}

void rule() {
  for (const uint32_t lanes : {1u, 2u, 3u, 4u})
    for (const uint32_t n : {1u, 2u, 3u, 4u, 7u})
      for (const bool cut : {false, true})
        for (const uint32_t places : {0u, 2u, 3u, 5u}) {
          if (places && n > lanes) continue;
          held(Chunks(n, layers(24, cut)), lanes, places, "layers");
          Chunks mixed;   // a short last chunk that is not cut
          for (uint32_t c = 0; c < n; ++c) mixed.push_back(layers(24, cut && c + 1 < n));
          held(mixed, lanes, places, "mixed layers");
        }
  // units that read nothing of the chunk before: one that keeps scratch goes past it and is not held back there
  Chunks past(2);
  for (uint32_t u = 0; u < 8; ++u) {
    past[0].push_back({.macs = kUs, .leaves = u + 1, .writes = 1});
    past[1].push_back({.macs = kUs, .leaves = u + 1, .writes = 1, .keeps = 1 - u % 2});
  }
  held(past, 2, 0, "a chunk past the one before");
  // one lane: chunk after chunk
  const Order alone_in_lane = mqb::prefill::order(same(Chunks(2, layers(2, true))), 1, 1, 2);
  CHECK(alone_in_lane.steps == (std::vector<uint32_t>{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}));
}

void beside() {
  for (const uint32_t places : {0u, 2u}) {
    const Chunks whole(2, layers(80, false)), cut(2, layers(80, true));
    const Order a = mqb::prefill::order(same(whole), 2, 2, places), b = mqb::prefill::order(Forms{whole, whole, cut}, 2, 2, places);
    CHECK(a.cuts == Cuts::None && b.cuts == Cuts::All);
    CHECK(b.us < (1 - mqb::prefill::kSure) * a.us);
    CHECK(alone(whole, a.steps) > 0.4);   // two crossings of four have the short unit alone
    CHECK(alone(cut, b.steps) < 0.05);
    CHECK(b.idle_us < 0.01 * b.us);
  }
  // more chunks in flight have work beside every copy without a cut: there is nothing to win, and none is taken
  for (const uint32_t lanes : {3u, 4u}) {
    const Chunks whole(lanes, layers(80, false)), cut(lanes, layers(80, true));
    const Order o = mqb::prefill::order(Forms{whole, whole, cut}, lanes, 2, 0);
    CHECK(o.cuts == Cuts::None && o.steps == mqb::prefill::order(same(whole), lanes, 2, 0).steps);
    CHECK(alone(whole, o.steps) < 0.05);
    CHECK(o.idle_us < 0.01 * o.us);
  }
  // nor for a chunk that has nobody to wait beside
  const Chunks whole(1, layers(80, false)), cut(1, layers(80, true));
  CHECK(mqb::prefill::order(Forms{whole, whole, cut}, 2, 2, 0).cuts == Cuts::None);
}

// Drawn facts: the rule finds an order and it keeps them.
void drawn() {
  std::mt19937 draw(7);
  for (uint32_t round = 0; round < 400; ++round) {
    const uint32_t lanes = 1 + draw() % 4, n = 1 + draw() % 6;
    const uint32_t places = n <= lanes && draw() % 2 ? 2 + draw() % 3 : 0;
    const bool free = draw() % 4 == 0;   // free: no unit reads the chunk before
    Chunks chunks;
    for (uint32_t c = 0; c < n; ++c) {
      std::vector<Unit> units;
      const uint32_t count = 12 + draw() % 3;
      for (uint32_t u = 0; u < count; ++u) {
        const uint32_t bit = 1u << (draw() % 3);
        Unit unit{.macs = (1 + draw() % 900) * kUs, .sends = draw() % 3 ? (draw() % 900) * kCopied : 0, .reads = free ? 0 : u + 1, .leaves = u + 1};
        unit.writes = bit | (draw() % 4 == 0 ? 1u << (draw() % 3) : 0);
        if (u + 1 < count && draw() % 3 == 0 && (u == 0 || units.back().keeps == 0)) unit.keeps = bit;
        if (u % 3 == 2) unit.ahead = u / 3 + 1;
        units.push_back(unit);
      }
      chunks.push_back(std::move(units));
    }
    held(chunks, lanes, places, "drawn units");
    // the same with units of one card, and units that read nothing of what crossed
    const uint32_t cards = 2 + draw() % 3;
    Chunks dealt = chunks;
    for (std::vector<Unit>& units : dealt)
      for (Unit& u : units) u.alone = draw() % 3 ? Unit::kEvery : uint32_t(draw() % cards), u.waits = draw() % 3 != 0;
    const Order o = mqb::prefill::order(same(dealt), lanes, cards, places);
    CHECK_EQ(mqb::prefill::test::problem(dealt, lanes, places, o.steps), std::string());
    // and whatever else the facts allow goes on to the end
    for (uint32_t seed = 0; seed < 3; ++seed) CHECK(!mqb::prefill::test::allowed(chunks, lanes, places, seed).empty());
  }
}

// Layers of three units, of which every fifth has a first one that a card computes alone, dealt to the cards in turn; the
// second computes experts and reads nothing of what crossed behind the first.
std::vector<Unit> dealt(uint32_t n, uint32_t cards) {
  std::vector<Unit> all;
  uint32_t given = 0;
  const auto unit = [&](uint64_t us, uint64_t copied) -> Unit& {
    const uint32_t u = uint32_t(all.size()) + 1;
    return all.emplace_back(Unit{.macs = us * kUs, .sends = copied * kCopied, .reads = u, .leaves = u});
  };
  for (uint32_t l = 0; l < n; ++l) {
    const bool one = l % 5 == 2;
    unit(one ? 3000 : 600, 400).alone = one ? given++ % cards : Unit::kEvery;
    Unit& experts = unit(500, 100);
    experts.waits = false, experts.ahead = l + 1;
    unit(400, 400);
  }
  return all;
}

// Units of one card: the chunks stand so far apart that the cards have such units beside each other, and no one distance of
// the chunks is faster.
void apart() {
  for (const uint32_t cards : {2u, 3u, 4u})
    for (const uint32_t lanes : {2u, 3u, 4u})
      for (const uint32_t n : {lanes, lanes + 3}) {
        const Chunks chunks(n, dealt(40, cards));
        Chunks shared = chunks;   // ... as if every card had a share: the chunks take turns
        for (std::vector<Unit>& units : shared)
          for (Unit& u : units) u.alone = Unit::kEvery;
        const auto before = std::chrono::steady_clock::now();
        const Order o = mqb::prefill::order(same(chunks), lanes, cards, 0);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
        const std::vector<uint32_t> turns = mqb::prefill::order(same(shared), lanes, cards, 0).steps;
        CHECK_EQ(mqb::prefill::test::problem(chunks, lanes, 0, o.steps), std::string());
        const mqb::prefill::test::Time now = mqb::prefill::test::time(chunks, cards, o.steps), was = mqb::prefill::test::time(chunks, cards, turns);
        CHECK(std::abs(now.us - o.us) < 1e-6 * o.us && std::abs(now.waited - o.idle_us) < 1e-6 * o.us);
        std::printf("%u cards, %u lanes, %u chunks of %zu units: %.0f ms, in turns %.0f; found in %.1f ms\n", cards, lanes, n,
                    chunks[0].size(), now.us / 1e3, was.us / 1e3, ms);
        CHECK(now.us < 0.95 * was.us && now.waited < 0.7 * was.waited);
        CHECK(now.us <= mqb::prefill::test::spaced_us(chunks, lanes, 0, cards) * (1 + 1e-9));
        CHECK(mqb::prefill::order(same(chunks), lanes, cards, 0).steps == o.steps);
        // the read ahead's places bind the chunks: the more of them, the nearer to that, and with enough it is the same
        double least = was.us * (1 + 1e-9);
        for (uint32_t places = 2; n <= lanes && places <= 40; places += places < 8 ? 1 : 32) {
          const Order bound = mqb::prefill::order(same(chunks), lanes, cards, places);
          CHECK_EQ(mqb::prefill::test::problem(chunks, lanes, places, bound.steps), std::string());
          CHECK(bound.us <= least * (1 + mqb::prefill::kSure));
          least = std::min(least, bound.us);
          CHECK(places < 40 || bound.steps == o.steps);
        }
      }
  // a card that has every such unit: nothing stands beside them on the others, and the order still keeps the facts
  Chunks one(2, dealt(20, 1));
  CHECK_EQ(mqb::prefill::test::problem(one, 2, 0, mqb::prefill::order(same(one), 2, 2, 0).steps), std::string());
}

// dealt()'s layers for a chunk: every time goes with its rows, that of a unit of one card also with their depth.
std::vector<Unit> of_chunk(const mqb::prefill::Chunk& c, uint32_t cards) {
  std::vector<Unit> all = dealt(40, cards);
  uint64_t seen = 0;
  for (const mqb::prefill::Part& p : c.parts) seen += p.rows * (uint64_t(p.pos) + p.rows / 2);
  for (Unit& u : all) {
    if (u.alone != Unit::kEvery) u.macs /= 2, u.bytes = 150 * seen;
    u.macs = u.macs / 4096 * c.rows, u.sends = u.sends * c.rows / 4096;
  }
  return all;
}

mqb::fiber::UbersMeerFiber whole(uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(1, rows); }

// The orders of the typical walks, each found once.
struct Known {
  uint32_t cards = 2, lanes = 2;
  std::map<Chunks, Order> orders{};
  double us = 0;           // the host's time in order_like()
  uint32_t asked = 0;

  Chunks units(std::span<const mqb::prefill::Chunk> walk) const {
    Chunks all;
    for (const mqb::prefill::Chunk& c : walk) all.push_back(of_chunk(c, cards));
    return all;
  }
  // The time of a walk in the order it takes and in turns: never slower, each unit behind what it needs.
  std::array<double, 2> take(std::span<const mqb::prefill::Chunk> walk) {
    namespace test = mqb::prefill::test;
    const Chunks own = units(walk);
    Chunks shared = own;
    for (std::vector<Unit>& c : shared)
      for (Unit& u : c) u.alone = Unit::kEvery;
    const mqb::prefill::Typical near = mqb::prefill::typical(walk, 4096, whole);
    const Chunks like = units(near.chunks);
    const auto [at, fresh] = orders.try_emplace(like);
    if (fresh) at->second = mqb::prefill::order(same(like), lanes, cards, 0);
    const Forms forms = same(own);
    const auto before = std::chrono::steady_clock::now();
    const Order o = mqb::prefill::order_like(forms, lanes, cards, 0, at->second);
    us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - before).count(), ++asked;
    const std::vector<uint32_t> turns = mqb::prefill::order(same(shared), lanes, cards, 0).steps;
    CHECK_EQ(test::problem(own, lanes, 0, o.steps), std::string());
    const double now = test::time(own, cards, o.steps).us, was = test::time(own, cards, turns).us;
    CHECK(std::abs(now - o.us) < 1e-6 * now);
    CHECK(o.steps == turns ? now == was : now < (1 - mqb::prefill::kSure) * was * (1 + 1e-9));
    return {now, was};
  }
};

// Walks beside the typical ones: a second chunk of a row, of a few and of nearly all, depths on both sides of a step, chunks
// of several requests.
void beside_typical() {
  using mqb::prefill::Chunk;
  using mqb::prefill::Part;
  for (const uint32_t cards : {2u, 3u, 4u}) {
    Known known{.cards = cards};
    for (const uint32_t step : {8192u, 32768u, 131072u, 524288u}) {
      std::array<uint32_t, 2> deep{};
      for (const uint32_t side : {0u, 1u})
        for (const uint32_t rows : {1u, 100u, 4095u}) {
          const uint32_t pos = side == 0 ? step - 2048 : step - 2047 + 1;   // the first chunk's mean depth: the step, or past it
          const std::array<Part, 2> parts{Part{.pos = pos, .rows = 4096}, Part{.pos = pos + 4096, .rows = rows}};
          const std::array<Chunk, 2> walk{Chunk{.index = 0, .of = 2, .rows = 4096, .parts = {&parts[0], 1}},
                                          Chunk{.index = 1, .of = 2, .rows = rows, .parts = {&parts[1], 1}}};
          const mqb::prefill::Typical near = mqb::prefill::typical(walk, 4096, whole);
          CHECK(near.chunks[0].rows == 4096 && near.chunks[1].rows == (rows == 4095 ? 4096u : 1024u));
          deep[side] = near.parts[0].pos;
          const auto [now, was] = known.take(walk);
          if (cards == 2 && rows == 4095) CHECK(now < 0.95 * was);
        }
      CHECK(deep[1] + 2048 == 4 * (deep[0] + 2048));
    }
    const std::array<Part, 5> parts{Part{.pos = 0, .rows = 1000}, {.pos = 150000, .rows = 2000, .row0 = 1000},
                                    {.pos = 30000, .rows = 1096, .row0 = 3000}, {.pos = 31096, .rows = 900},
                                    {.pos = 60000, .rows = 1500, .row0 = 900}};
    const std::array<Chunk, 2> several{Chunk{.index = 0, .of = 2, .rows = 4096, .parts = std::span(parts).first(3)},
                                       Chunk{.index = 1, .of = 2, .rows = 2400, .parts = std::span(parts).subspan(3)}};
    known.take(several);
    std::ranges::for_each(std::array{0, 1}, [&](int only) { known.take(std::span(several).subspan(size_t(only), 1)); });
  }
}

// 16 chats that grow from 4,096 ids to 200,000, up to four of them in a call: the walks of two chunks have a few typical ones.
void chats() {
  mqb::prefill::Cut cut;
  cut.rows = {{0, 2048}, {8193, 4096}};
  cut.lanes = 2, cut.multiple = 64, cut.runs = 16;
  std::mt19937 draw(5);
  std::lognormal_distribution<double> ids(std::log(2500.0), 1.0);
  std::vector<uint32_t> at(16, 4096);
  Known known;
  double now = 0, was = 0;
  uint32_t walks = 0;
  while (std::ranges::min(at) < 200'000) {
    std::vector<uint32_t> of;
    for (uint32_t r = 0; r < at.size(); ++r)
      if (at[r] < 200'000) of.push_back(r);
    std::ranges::shuffle(of, draw);
    of.resize(std::min<size_t>(of.size(), 1 + draw() % 4));
    std::vector<mqb::prefill::RunAt> runs;
    for (const uint32_t r : of) {
      const uint32_t n = uint32_t(std::clamp(ids(draw), 32.0, 20000.0));
      runs.push_back({.request = r, .pos = at[r], .n = n, .last = true});
      at[r] += n;
    }
    const mqb::prefill::Plan p =
        mqb::prefill::plan({.runs = runs, .cards = 2, .room = {.rows = 4096, .requests = 16}, .max_len = 1u << 20}, cut, whole);
    for (const mqb::prefill::Walk& w : p.walks) {
      if (w.chunks < 2) continue;
      const auto [own, turns] = known.take(std::span(p.chunks).subspan(w.chunk0, w.chunks));
      now += own, was += turns, ++walks;
    }
  }
  std::printf("16 chats: %u walks of two chunks, %zu orders looked for, %.1f s for %.1f in turns; a walk's own estimate %.0f us\n", walks,
              known.orders.size(), now / 1e6, was / 1e6, known.us / known.asked);
  CHECK(walks > 200 && known.orders.size() <= 50);
  CHECK(now < 0.8 * was);
}

// Two halves of a chunk, layers of a mixer whose rows cross, experts whose calls may take both halves' rows, and what follows them.
std::vector<Unit> halves(uint32_t n) {
  std::vector<Unit> all;
  for (uint32_t l = 0; l < n; ++l) {
    const uint32_t u = 3 * l + 1;
    all.push_back({.macs = 1000 * kUs, .sends = 600 * kCopied, .reads = u, .leaves = u});
    all.push_back({.macs = 1000 * kUs, .sends = 100 * kCopied, .leaves = u + 1, .ahead = l + 1, .waits = false,
                   .together = l + 1});
    all.push_back({.macs = 400 * kUs, .sends = 600 * kCopied, .reads = u + 2, .leaves = u + 2});
  }
  return all;
}
void together() {
  const auto order = [](const Chunks& chunks, uint32_t lanes, bool fits, uint32_t cards = 2) {
    return mqb::prefill::order(same(chunks), lanes, cards, 0, fits);
  };
  for (const uint32_t n : {2u, 3u, 4u}) {
    const Chunks walk(n, halves(20));
    const Order each = order(walk, n, false), all = order(walk, n, true);
    CHECK(each.takes.empty() && all.takes.size() == all.steps.size());
    CHECK_EQ(mqb::prefill::test::problem(walk, n, 0, all.steps), std::string());
    CHECK(all.us < 1.3 * each.us);
    // each call takes every chunk's rows in the first one's step, and the others' same units stand right behind it
    std::vector<size_t> at(n, 0);
    uint32_t calls = 0;
    for (size_t i = 0; i < all.steps.size(); ++i) {
      const uint32_t call = walk[0][at[all.steps[i]]++].together;
      if (call == 0) {
        CHECK_EQ(all.takes[i], 1u);
        continue;
      }
      const uint32_t c = calls++ % n;
      CHECK(all.steps[i] == c && all.takes[i] == (c == 0 ? n : 0u));
      if (c != 0) CHECK(walk[0][at[c] - 1].together == walk[0][at[all.steps[i - 1]] - 1].together);
    }
    CHECK_EQ(calls, 20 * n);
    // more chunks than lanes, chunks with other calls, one chunk: each its own
    CHECK(order(Chunks(n + 1, walk[0]), n, true).takes.empty());
    Chunks other = walk;
    other.back() = halves(19);
    CHECK(order(other, n, true).takes.empty() && order({walk[0]}, n, true).takes.empty());
  }
  // a mixer of one card: its rows are waited for by all
  Chunks alone(2, halves(20));
  for (std::vector<Unit>& units : alone)
    for (uint32_t l = 0; l < 20; l += 5) units[3 * l].alone = l / 5 % 2, units[3 * l].macs *= 4;
  const Order near = order(alone, 2, false), took = order(alone, 2, true);
  CHECK(near.takes.empty() && !took.takes.empty() && took.us < 1.3 * near.us);
  // a unit in front of a call that reads what the chunk before leaves behind it: no order has both
  Chunks behind(2, halves(20));
  behind[1][0].reads = 2;
  CHECK(order(behind, 2, true).takes.empty());
}

void refusals() {
  const auto refused = [](const Chunks& chunks, uint32_t lanes, uint32_t places = 0) {
    try {
      mqb::prefill::order(same(chunks), lanes, 2, places);
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  CHECK(refused({{}}, 1));
  CHECK(refused({{Unit{.writes = 1, .keeps = 1}}}, 1));
  CHECK(refused(Chunks(3, layers(4, false)), 2, 2));      // they wait for a chunk that has no lane yet
  CHECK(refused({{Unit{.alone = 2}}}, 1));                // of two cards
}

}  // namespace

int main() {
  rule();
  beside();
  drawn();
  apart();
  beside_typical();
  chats();
  together();
  refusals();
  std::printf("order_test OK\n");
  return 0;
}
