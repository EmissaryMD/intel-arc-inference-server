// mqb::andermatt::Planner, host only: equal odds share the rows evenly, likelier drafts come first, no plan's deal is one its
// list refuses, trees only where they are worth their time, the ask fills the passes its cut needs and takes no further one
// for it, of a step drafter it names no draft that its list has no row for, it lays a set of drafts' passes out once, a
// trial takes the list of the least time that would pay with every draft kept and none where no list would, a lucky one does
// not bring drafting back and a row of good ones does, and a
// round's ask and cut for 1, 8 and 16 requests are timed (printed). At the share of the plain speed in every model's settings
// the plans are those of 0.65.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <vector>

#include "model/settings.h"
#include "mqb/andermatt/planner.h"
#include "mqb/speculation/draft_pass.h"
#include "serve.h"

namespace {

using mqb::andermatt::Book;
using mqb::andermatt::Planner;

std::vector<double> chain(double q, uint32_t n) {
  std::vector<double> odds;
  double o = 1;
  for (uint32_t j = 0; j < n; ++j) odds.push_back(o *= q);
  return odds;
}

struct Rig {
  fake::Fake f;
  Book book;
  Planner planner;
  explicit Rig(uint32_t requests, double share = fake::kShare)
      : f(requests), book(f.cards.facts_, f.drafters.facts_, f.prompts.facts_), planner(book, share) {}
};

std::vector<Planner::Candidate> candidates(const std::vector<std::vector<double>>& odds, uint32_t room = 1000) {
  std::vector<Planner::Candidate> c;
  for (uint32_t i = 0; i < odds.size(); ++i) c.push_back({.request = i, .room = room, .drafts = mqb::draft_tree::chain({}, odds[i])});
  return c;
}

void test_shares() {
  Rig r(8);
  const Book::Shape s{.requests = 8};
  r.planner.begin(s);
  const std::vector<std::vector<double>> same(8, chain(0.9, 7));
  const Planner::Plan p = r.planner.cut(candidates(same), s, 0);
  CHECK(p.n[0] >= 1);
  for (const uint32_t n : p.n) CHECK_EQ(n, p.n[0]);
  std::vector<std::vector<double>> two(8, chain(0.3, 7));
  two[5] = chain(0.9, 7);
  Rig t(8, /*share=*/0);
  t.planner.begin(s);
  const Planner::Plan q = t.planner.cut(candidates(two), s, 0);
  for (uint32_t i = 0; i < 8; ++i) CHECK(i == 5 || q.n[i] < q.n[5]);
  CHECK(q.n[5] >= 4);
  std::printf("shares: 8 requests of 0.9 verify %u drafts each; one of 0.9 among 0.3 verifies %u, another %u\n", p.n[0],
              q.n[5], q.n[0]);
}

void test_deals() {
  Rig r(3);
  auto cards = r.f.cards.facts_;
  cards.lists = {{.rows = 4, .deal = {1, 1, 1, 1}, .ms = {{4, 1, 0, 8}}},
                 {.rows = 16, .deal = {8, 4, 4}, .ms = {{16, 1, 0, 9}}},
                 {.rows = 16, .deal = {4, 8, 4}, .ms = {{16, 1, 0, 9}}},
                 {.rows = 16, .deal = {4, 4, 8}, .ms = {{16, 1, 0, 9}}}};
  Book book(cards, {}, r.f.prompts.facts_);
  Planner planner(book, /*share=*/0);
  const Book::Shape s{.requests = 3};
  planner.begin(s);
  const std::vector<std::vector<double>> odds{chain(0.8, 7), chain(0.9, 7), chain(0.8, 7)};
  const Planner::Plan p = planner.cut(candidates(odds), s, 0);
  CHECK_EQ(p.list, 2);   // the likeliest request has the share of 8
  CHECK((p.n == std::vector<uint32_t>{3, 7, 3}));
  // a request at its end takes no more than it may write
  const std::vector<std::vector<double>> same(3, chain(0.9, 7));
  auto c = candidates(same);
  c[0].room = 2;
  const Planner::Plan e = planner.cut(c, s, 0);
  CHECK(e.n[0] == 1 && std::max(e.n[1], e.n[2]) == 7 && std::min(e.n[1], e.n[2]) == 3);
  std::printf("deals: 8, 4 and 4 rows are filled with 7, 3 and 3 drafts, the likeliest request with the most\n");
}

void test_trees() {
  Rig r(1);
  const Book::Shape s{.requests = 1};
  r.planner.begin(s);
  const std::vector<double> line = chain(0.5, 7);
  auto c = candidates({line});
  CHECK(!r.planner.cut(c, s, 0).trees);   // no branch, so no list of trees
  // one unlikely second choice beside the chain: a list of chains takes the trunk without it
  std::vector<uint8_t> parent{0xFF, 0, 1, 2, 3, 4, 5, 0xFF};
  std::vector<double> odds = line;
  odds.push_back(0.001);
  c[0].drafts = {.parent = parent, .odds = odds};
  const Planner::Plan level = r.planner.cut(c, s, 0);
  CHECK(!level.trees && level.n[0] <= 7);
  // branches worth their rows: seven ids deep, eight beside them
  odds = {0.6, 0.35, 0.33, 0.3, 0.2, 0.19, 0.17, 0.15, 0.14, 0.13, 0.12, 0.11, 0.1, 0.09, 0.08};
  parent = {0xFF, 0xFF, 0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 8, 11};
  c[0].drafts = {.parent = parent, .odds = odds};
  const Planner::Plan p = r.planner.cut(c, s, 0);
  CHECK(p.trees && r.book.facts(p.list).trees && p.n[0] > 7);
  std::printf("trees: %u nodes taken for %.2f ids where the chain promises %.2f\n", p.n[0], p.ids, 2.0 - line.back());
}

// Drafts with branches as a drafter scores them: row j's sixteen candidates behind any id, no matter which.
struct Branches final : mqb::draft_tree::Scores {
  uint32_t request;
  double best;   // the first candidate's share of a row
  Branches(uint32_t r, double q) : request(r), best(q) {}
  uint32_t id(uint32_t j, uint32_t c) const override { return 100 * (j + 1) + c; }
  void odds(uint32_t j, uint32_t sender, double* out) override {
    double sum = 0;
    for (uint32_t c = 0; c < 16; ++c) sum += out[c] = 1 + fake::hash(request * 1000 + sender, j, c) % 97;
    for (uint32_t c = 0; c < 16; ++c) out[c] = out[c] / sum * (1 - best) + (c == 0 ? best : 0);
  }
};

// A tree that makes its nodes as the cut asks for them gives the plan of the whole one, and few of its nodes are made.
void test_growing() {
  uint32_t trees = 0, made = 0, taken = 0;
  for (uint32_t round = 0; round < 200; ++round) {
    const uint32_t requests = std::array<uint32_t, 5>{1, 2, 4, 8, 16}[round % 5];
    Rig r(requests);
    std::vector<mqb::draft_tree::Growing> whole, some;
    std::vector<Planner::Candidate> a, b;
    for (uint32_t i = 0; i < requests; ++i) {
      const double q = 0.2 + fake::hash(round, i, 3) % 70 * 0.01;
      const uint32_t depth = 1 + fake::hash(round, i, 4) % 7;
      const auto tree = [&] {
        return mqb::draft_tree::Growing(7, 31, depth, 16, std::make_unique<Branches>(100 * round + i, q));
      };
      whole.push_back(tree());
      some.push_back(tree());
    }
    for (uint32_t i = 0; i < requests; ++i) {
      const uint32_t room = i % 5 == 3 ? 3 : 1000;
      a.push_back({.request = i, .room = room, .drafts = whole[i].whole().tree()});
      b.push_back({.request = i, .room = room, .drafts = some[i].line().tree(), .grows = &some[i]});
    }
    const Book::Shape s{.requests = requests};
    r.planner.begin(s);
    const Planner::Plan p = r.planner.cut(a, s, 2), q = r.planner.cut(b, s, 2);
    CHECK(p.list == q.list && p.trees == q.trees && p.n == q.n && p.each == q.each);
    CHECK(p.ids == q.ids && p.ms == q.ms && p.worth == q.worth);
    trees += p.trees;
    for (uint32_t i = 0; i < requests; ++i) {
      made += some[i].grown().size();
      taken += p.n[i];
    }
  }
  CHECK(trees > 0);
  std::printf("trees that grow: 200 plans equal, %u of them of trees; %u nodes made for %u verified\n", trees, made, taken);
}

void test_ask() {
  Rig r(8);
  std::vector<Planner::Asker> a;
  for (uint32_t i = 0; i < 8; ++i) a.push_back({.request = i, .room = 1000});
  r.f.drafters.q.assign(8, 0.9);
  const Book::Shape s{.requests = 8};
  r.planner.begin(s);
  const Planner::Ask ask = r.planner.ask(a, s, r.f.drafters);
  CHECK(ask.source >= 0);
  CHECK_EQ(ask.asks.size(), size_t(8));
  for (const auto& d : ask.asks) CHECK_EQ(d.depth, ask.asks[0].depth);
  r.f.drafters.q.assign(8, 0.05);
  CHECK_EQ(r.planner.ask(a, s, r.f.drafters).source, -1);   // nothing worth a pass
  // a request that copies its own text is not asked for
  r.f.drafters.q.assign(8, 0.9);
  const std::vector<double> copy = chain(0.95, 20);
  a[3].copy = copy;
  for (const auto& d : r.planner.ask(a, s, r.f.drafters).asks) CHECK(d.request != 3);
  std::printf("ask: source %d, %u drafts each\n", ask.source, ask.asks[0].depth);
}

// Block drafts in passes of up to 32 rows: a request's rows, its pending id and its drafts, lie in one block of 8.
struct Packed final : mqb::andermatt::Drafters {
  std::vector<mqb::andermatt::SourceFacts> facts;
  std::vector<std::vector<double>> odds;   // by request
  std::vector<mqb::andermatt::PassRows> rows;
  Packed(std::vector<double> q, std::vector<fake::Timed> ms) {
    facts.push_back({.name = "packed", .most = 7, .pass_ms = std::move(ms), .held_passes = 4});
    for (const double p : q) odds.push_back(chain(p, 7));
  }
  std::span<const mqb::andermatt::SourceFacts> sources() const override { return facts; }
  std::span<const double> expect(uint32_t, mqb::andermatt::Request r) override { return odds[r]; }
  std::span<const mqb::andermatt::PassRows> passes(uint32_t, std::span<const mqb::andermatt::DraftAsk> asks) override {
    std::vector<uint32_t> free;   // rows, by block
    for (const auto& a : asks) {
      auto b = std::ranges::find_if(free, [&](uint32_t n) { return n > a.depth; });
      if (b == free.end()) b = free.insert(b, 8);
      *b -= a.depth + 1;
    }
    rows.clear();
    for (uint32_t left = uint32_t(free.size()); left > 0; left -= std::min(left, 4u))
      rows.push_back({std::min(left, 4u) <= 2 ? 16u : 32u, uint32_t(asks.size()), 7});
    return rows;
  }
  void draft(uint32_t, std::span<const mqb::andermatt::DraftAsk>) override {}
  bool draft_behind(uint32_t, std::span<const mqb::andermatt::DraftAsk>) override { return false; }
  void go(std::span<const mqb::andermatt::DraftAsk>) override {}
  void drop() override {}
  mqb::draft_tree::DraftTree offer(uint32_t, mqb::andermatt::Request, uint32_t) override { return {}; }
  void checked(uint32_t, mqb::andermatt::Request, std::span<const uint8_t>, std::span<const uint8_t>) override {}
};

// The rows a pass has left are used, and no pass is taken for them: requests of like odds, with 8 and with 16 of them too,
// are all drafted for in one pass of the rows their list verifies.
void test_ask_passes() {
  for (const uint32_t requests : {2u, 4u, 8u, 16u}) {
    Rig r(requests);
    std::vector<double> q;
    for (uint32_t i = 0; i < requests; ++i) q.push_back(0.9 - 0.001 * i);
    Packed d(q, {{16, 1, 0, 2.0}, {32, 1, 0, 2.5}});
    auto cards = r.f.cards.facts_;
    std::erase_if(cards.lists, [](const auto& l) { return l.rows > 32; });   // as wide as one pass
    Book book(cards, d.facts, r.f.prompts.facts_);
    Planner planner(book, fake::kShare);
    std::vector<Planner::Asker> a;
    for (uint32_t i = 0; i < requests; ++i) a.push_back({.request = i, .room = i == 1 ? 3u : 1000u});
    const Book::Shape s{.requests = requests};
    planner.begin(s);
    const Planner::Ask ask = planner.ask(a, s, d);
    CHECK_EQ(ask.source, 0);
    CHECK_EQ(ask.passes.size(), size_t(1));
    std::vector<mqb::andermatt::DraftAsk> asks = ask.asks;
    CHECK_EQ(asks.size(), size_t(requests));
    CHECK(std::ranges::is_sorted(asks, {}, &mqb::andermatt::DraftAsk::request));
    uint32_t rows = 0;
    for (const auto& k : asks) {
      CHECK(k.depth >= 1 && k.depth <= (k.request == 1 ? 2u : 7u));
      rows += k.depth + 1;
    }
    const uint32_t list = ask.passes[0].rows;
    CHECK_NEAR(ask.ms, list == 16 ? 2.0 : 2.5, 1e-9);
    // no draft more fits beside them
    for (size_t i = 0; i < asks.size(); ++i) {
      if (asks[i].depth == (asks[i].request == 1 ? 2u : 7u)) continue;
      ++asks[i].depth;
      const auto wider = d.passes(0, asks);
      CHECK(wider.size() > 1 || wider[0].rows > list);
      --asks[i].depth;
    }
    std::printf("ask: %u requests, %zu drafted for in one pass, %u of its %u rows\n", requests, asks.size(), rows, list);
  }
}

// A step drafter pays a step a draft: where the cut's list has two rows for each request it is asked for one draft, and for
// one more than the cut where the list's rows are any request's.
void test_ask_steps() {
  Rig r(8);
  r.f.drafters.facts_[0].pass_ms.clear();   // the step drafter alone
  r.f.drafters.q.assign(8, 0.9);
  std::vector<Planner::Asker> a;
  for (uint32_t i = 0; i < 8; ++i) a.push_back({.request = i, .room = 1000});
  const Book::Shape s{.requests = 8};
  const auto ask = [&](bool places) {
    auto cards = r.f.cards.facts_;
    cards.lists.clear();
    for (const auto& [rows, ms] : {std::pair(8u, 8.0), std::pair(16u, 10.0), std::pair(32u, 30.0)})
      cards.lists.push_back({.rows = rows, .least = 1, .most = 8,
                             .deal = places ? std::vector<uint32_t>(8, rows / 8) : std::vector<uint32_t>(),
                             .ms = {{rows, 1, 0, ms}}});
    Book book(cards, r.f.drafters.facts_, r.f.prompts.facts_);
    Planner planner(book, fake::kShare);
    planner.begin(s);
    return planner.ask(a, s, r.f.drafters);
  };
  const Planner::Ask dealt = ask(true), free = ask(false);
  CHECK(dealt.source == 1 && dealt.asks.size() == 8 && free.source == 1);
  for (const auto& d : dealt.asks) CHECK_EQ(d.depth, 1u);
  CHECK_NEAR(dealt.ms, 0.8, 1e-9);
  CHECK(std::ranges::all_of(free.asks, [](const auto& d) { return d.depth == 2; }));
  std::printf("ask: a step drafter, 8 places of 2 rows: %u draft each in %.1f ms; 16 rows for any: %u\n", dealt.asks[0].depth,
              dealt.ms, free.asks[0].depth);
}

void bench() {
  Rig r(16);
  std::vector<Planner::Asker> a;
  std::vector<std::vector<double>> odds;
  for (uint32_t i = 0; i < 16; ++i) {
    r.f.drafters.q[i] = 0.5 + 0.03 * i;
    a.push_back({.request = i, .room = 1000});
    odds.push_back(chain(0.5 + 0.03 * i, 7));
  }
  auto c = candidates(odds);
  std::vector<uint8_t> parent{0xFF, 0, 1, 2, 3, 4, 5};   // ... and a second choice beside the first draft
  parent.push_back(0xFF);
  for (uint32_t i = 0; i < 16; ++i) {
    odds[i].push_back(odds[i].back() / 2);
    c[i].drafts = {.parent = parent, .odds = odds[i]};
  }
  const Book::Shape s{.requests = 16};
  const auto from = std::chrono::steady_clock::now();
  constexpr int kTimes = 200;
  double sum = 0;
  for (int t = 0; t < kTimes; ++t) {
    r.planner.begin(s);
    sum += r.planner.ask(a, s, r.f.drafters).ms + r.planner.cut(c, s, 7).ids;
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count() / kTimes;
  CHECK(sum > 0);
  std::printf("bench: the ask and the cut of a round of 16 requests: %.3f ms\n", ms);
}

// A step drafter whose passes are placed as the engine places them: a stage a draft, each one row a request.
struct Steps final : mqb::andermatt::Drafters {
  std::vector<mqb::andermatt::SourceFacts> facts;
  std::vector<std::vector<double>> odds;   // by request
  std::vector<mqb::andermatt::PassRows> rows;
  mqb::speculation::DraftTable table{.edge = 1, .deepest = 1};
  std::map<std::vector<uint32_t>, std::vector<mqb::andermatt::PassRows>> stages;
  std::map<std::vector<uint32_t>, uint32_t> laid;   // how often passes() was asked for these depths, 0 for who is left out
  Steps(std::span<const double> q, uint32_t most) {
    const uint32_t requests = uint32_t(q.size());
    for (uint32_t r = 0; r < requests; ++r) table.lists.push_back({.rows = 1, .first = r, .span = 1, .holds = 1});
    if (requests > 1) table.lists.push_back({.rows = 16, .first = 0, .span = 16, .holds = 16});
    facts.push_back({.name = "steps", .most = most, .stepwise = true, .samples = true,
                     .pass_ms = {{1, 1, 0, 1.25}, {16, 1, 0, 2}}});
    for (const double p : q) odds.push_back(chain(p, most));
  }
  std::span<const mqb::andermatt::SourceFacts> sources() const override { return facts; }
  std::span<const double> expect(uint32_t, mqb::andermatt::Request r) override { return odds[r]; }
  std::span<const mqb::andermatt::PassRows> passes(uint32_t, std::span<const mqb::andermatt::DraftAsk> asks) override {
    rows.clear();
    std::vector<uint32_t> depths(odds.size());
    for (const auto& a : asks) depths[a.request] = a.depth;
    ++laid[depths];
    uint32_t deepest = 0;
    for (const auto& a : asks) deepest = std::max(deepest, a.depth);
    for (uint32_t stage = 0; stage < deepest; ++stage) {
      std::vector<mqb::speculation::DraftAsk> of;
      std::vector<uint32_t> who;
      for (const auto& a : asks)
        if (a.depth > stage) {
          of.push_back({.slot = a.request, .rows = 1});
          who.push_back(a.request);
        }
      const auto [at, fresh] = stages.try_emplace(who);
      if (fresh)
        for (const auto& p : mqb::speculation::draft_passes(table, of))
          at->second.push_back({table.lists[p.list].rows, uint32_t(p.blocks.size()), 1});
      rows.insert(rows.end(), at->second.begin(), at->second.end());
    }
    return rows;
  }
  void draft(uint32_t, std::span<const mqb::andermatt::DraftAsk>) override {}
  bool draft_behind(uint32_t, std::span<const mqb::andermatt::DraftAsk>) override { return false; }
  void go(std::span<const mqb::andermatt::DraftAsk>) override {}
  void drop() override {}
  mqb::draft_tree::DraftTree offer(uint32_t, mqb::andermatt::Request, uint32_t) override { return {}; }
  void checked(uint32_t, mqb::andermatt::Request, std::span<const uint8_t>, std::span<const uint8_t>) override {}
};

// Behind drafts that were never kept: the trial's list among those of a server with one for every number of rows, among few
// wide ones, and where none pays.
void test_trials() {
  using Lists = std::vector<std::pair<uint32_t, double>>;
  Lists every;
  for (uint32_t rows = 8; rows <= 32; ++rows) every.push_back({rows, rows == 8 ? 20.2 : 25.6 + 0.95 * (rows - 9)});
  const auto trial = [](const Lists& of) {
    Rig r(8);
    r.f.drafters.facts_[0].pass_ms.clear();   // the step drafter alone
    auto cards = r.f.cards.facts_;
    cards.lists.clear();
    for (const auto& [rows, ms] : of) cards.lists.push_back({.rows = rows, .ms = {{rows, 1, 0, ms}}});
    Book book(cards, r.f.drafters.facts_, r.f.prompts.facts_);
    Planner planner(book, fake::kShare);
    const Book::Shape s{.requests = 8};
    std::vector<Planner::Asker> a;
    for (uint32_t i = 0; i < 8; ++i) a.push_back({.request = i, .room = 1000});
    std::vector<std::vector<double>> odds(8, chain(0.7, 3));
    auto c = candidates(odds);
    const std::vector<uint32_t> none(8, 0);
    Planner::Mode mode = planner.begin(s);
    for (uint32_t round = 0; round < 100 && mode != Planner::Mode::Retry; ++round) {
      const bool drafts = mode == Planner::Mode::Draft;
      const Planner::Plan p = planner.cut(c, s, 0);
      planner.planned(c, p);
      planner.wrote(c, p, none, s, p.ms + (drafts ? 2 : 0), drafts);
      mode = planner.begin(s);
    }
    CHECK(mode == Planner::Mode::Retry);
    const Planner::Ask ask = planner.ask(a, s, r.f.drafters);
    if (ask.source < 0) return std::pair(0u, 0u);
    const Planner::Plan p = planner.cut(c, s, ask.ms);
    const double plain = of[0].second + cards.rest_ms;
    uint32_t drafts = 0;
    for (const uint32_t n : p.n) drafts += n;
    const auto pays = [&](uint32_t rows, double ms) { return rows * plain >= Planner::kTrial * 8 * ms; };
    CHECK(pays(8 + drafts, p.ms));
    for (const auto& [rows, ms] : of)   // no list of less time does, with a draft in each of its rows
      CHECK(ms >= cards.lists[size_t(p.list)].ms[0].ms || !pays(rows, ms + ask.ms + cards.rest_ms));
    return std::pair(cards.lists[size_t(p.list)].rows, drafts);
  };
  const auto [rows, drafts] = trial(every);
  CHECK(rows > 9 && rows < 32 && drafts == rows - 8);
  CHECK(trial({{8, 14.5}, {16, 15.4}, {32, 23}}) == std::pair(16u, 8u));
  CHECK(trial({{8, 20.2}, {9, 25.6}}) == std::pair(0u, 0u));
  std::printf("trials: 8 requests, a list for every number of rows: %u drafts in %u rows\n", drafts, rows);
}

// Drafts that write less than plain rounds have sent the server to them. Behind a trial that wrote more by luck the next round
// is a trial too, and one that keeps nothing ends the row: the server does not go back to drafting for one round. Trials
// that all keep their drafts bring it back after four.
void test_lucky() {
  for (const bool good : {false, true}) {
    Rig r(8);
    const Book::Shape s{.requests = 8};
    const std::vector<std::vector<double>> odds(8, chain(0.7, 7));
    const auto c = candidates(odds);
    uint32_t trials = 0, rounds = 0, had = 0;
    bool plain = false;
    Planner::Mode mode = Planner::Mode::Draft;
    while (rounds < 400) {
      mode = r.planner.begin(s);
      plain = plain || mode == Planner::Mode::Retry;
      if (plain && mode == Planner::Mode::Draft) break;
      const Planner::Plan p = r.planner.cut(c, s, 0);
      const bool trial = mode == Planner::Mode::Retry;
      had = trial ? had + 1 : 0;   // of this row
      CHECK(!trial || std::ranges::any_of(p.n, [](uint32_t n) { return n > 0; }));
      const bool keeps = trial && (good || had == 1);
      r.planner.planned(c, p);
      r.planner.wrote(c, p, keeps ? p.n : std::vector<uint32_t>(8, 0), s, p.ms, trial || mode == Planner::Mode::Draft);
      trials += trial;
      ++rounds;
    }
    CHECK(plain);
    if (good) CHECK(mode == Planner::Mode::Draft && trials >= 4 && trials <= 6);
    else CHECK(mode != Planner::Mode::Draft && trials > 10);
    std::printf("trials that %s: %u in %u rounds, %s\n", good ? "keep every draft" : "keep them once and then none", trials, rounds,
                good ? "then the server drafts" : "the server stays with plain rounds");
  }
}

// An ask lays the same drafts' passes out once, whatever number of lists it weighs them for, and once more for the plan it
// takes. A deal's next row is weighed as the whole deal is.
void test_priced_once() {
  for (const uint32_t requests : {1u, 8u, 16u}) {
    fake::Fake f(requests);
    auto cards = f.cards.facts_;
    cards.lists.clear();
    for (uint32_t rows = 1; rows <= 64; ++rows)
      cards.lists.push_back({.rows = rows, .least = 1, .most = 16, .ms = {{rows, 1, 0, 11 + 0.5 * rows}}});
    cards.lists.push_back({.rows = 4 * requests, .deal = std::vector<uint32_t>(requests, 4), .padded = true,
                           .ms = {{4 * requests, 1, 0, 14}}});
    cards.lists.push_back({.rows = 40, .least = 1, .most = 16, .run = 5, .ms = {{40, 1, 0, 30}}});
    std::vector<double> q;
    for (uint32_t r = 0; r < requests; ++r) q.push_back(0.6 + 0.3 * r / requests);
    Steps d(q, 7);
    Book book(cards, d.facts, f.prompts.facts_);
    Planner planner(book, fake::kShare);
    const Book::Shape s{.requests = requests};
    std::vector<Planner::Asker> a;
    for (uint32_t r = 0; r < requests; ++r) a.push_back({.request = r, .room = 1000});
    planner.begin(s);
    CHECK(planner.ask(a, s, d).source == 0);
    for (const auto& [depths, times] : d.laid) CHECK(times <= 2);
    uint32_t deals = 0, no = 0;
    for (uint32_t t = 0; t < 2000; ++t) {
      std::vector<uint32_t> rows(requests, 1), room;
      for (uint32_t r = 0; r < requests; ++r) room.push_back(4 + fake::hash(t, r, 1) % 9);
      const int list = int(fake::hash(t, 0, 2) % cards.lists.size());
      uint32_t total = requests;
      for (uint32_t k = 0; book.takes(list, rows, room); ++k) {
        const uint32_t i = fake::hash(t, k, 3) % requests;
        ++rows[i];
        const bool more = book.takes_more(list, i, rows[i], ++total, room[i]);
        CHECK_EQ(more, book.takes(list, rows, room));
        ++(more ? deals : no);
      }
    }
    CHECK(deals > 0 && no > 0);
    std::printf("priced once: %2u requests, %zu sets of depths over %zu lists; %u rows more fit a deal, %u do not\n", requests,
                d.laid.size(), cards.lists.size(), deals, no);
  }
}

// The host's time in a round's ask and cut where the model has a list of every number of rows; `trees`: the drafts have
// branches and there are lists for them.
void bench_every_row(uint32_t requests, const char* name, bool trees, std::span<const double> q, mqb::andermatt::Drafters& d) {
  fake::Fake f(requests);
  auto cards = f.cards.facts_;
  cards.lists.clear();
  for (uint32_t rows = 1; rows <= 64; ++rows) {
    const std::vector<fake::Timed> ms{{rows, 1, 4096, 11 + 1.0 * rows}, {rows, 1, 32768, 13 + 1.1 * rows}};
    cards.lists.push_back({.rows = rows, .least = 1, .most = 16, .ms = ms});
    if (trees && rows % 8 == 0) cards.lists.push_back({.rows = rows, .trees = true, .least = 1, .most = 16, .ms = ms});
  }
  Book book(cards, d.sources(), f.prompts.facts_);
  Planner planner(book, fake::kShare);
  const Book::Shape s{.requests = requests, .depth = 6000, .deepest = 8000};
  std::vector<Planner::Asker> a;
  for (uint32_t r = 0; r < requests; ++r) a.push_back({.request = r, .room = 1000});
  constexpr int kTimes = 100;
  std::vector<double> ask, cut;
  const auto ms = [](auto from) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
  };
  for (int t = 0; t < kTimes; ++t) {
    planner.begin(s);
    auto from = std::chrono::steady_clock::now();
    const Planner::Ask got = planner.ask(a, s, d);
    ask.push_back(ms(from));
    std::vector<mqb::draft_tree::Growing> grown;
    std::vector<Planner::Candidate> c;
    for (uint32_t r = 0; trees && r < requests; ++r) grown.emplace_back(7, 31, 7, 16, std::make_unique<Branches>(r, q[r]));
    for (uint32_t r = 0; r < requests; ++r) {
      c.push_back({.request = r, .room = 1000});
      if (trees) c[r].drafts = grown[r].line().tree(), c[r].grows = &grown[r];
      else c[r].drafts = mqb::draft_tree::chain({}, d.expect(0, r));
    }
    from = std::chrono::steady_clock::now();
    CHECK(planner.cut(c, s, got.ms).list >= 0);
    cut.push_back(ms(from));
  }
  std::ranges::sort(ask);
  std::ranges::sort(cut);
  std::printf("bench: %2u requests, a %s drafter, %s, a list of every number of rows: the ask %.3f ms (one in ten %.3f), the "
              "cut %.3f (%.3f)\n", requests, name, trees ? "trees " : "chains", ask[kTimes / 2], ask[kTimes * 9 / 10],
              cut[kTimes / 2], cut[kTimes * 9 / 10]);
}

void bench_every_row() {
  for (const uint32_t requests : {1u, 8u, 16u}) {
    std::vector<double> q;
    for (uint32_t r = 0; r < requests; ++r) q.push_back(0.6 + 0.3 * r / requests);
    Steps steps(q, 7);
    bench_every_row(requests, "step ", false, q, steps);
    Packed block(q, {{16, 1, 0, 5}, {32, 1, 0, 9}});
    bench_every_row(requests, "block", false, q, block);
    bench_every_row(requests, "block", true, q, block);
  }
}

// What 8 requests of unlike odds have written after 256 rounds, and the lists those took: at the share of every model's
// settings what they are at 0.65, and at the whole plain speed not.
void test_settings_share() {
  const auto wrote = [](double share) {
    fake::Side s({0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 0.9, 0.95}, true, {.copies = false, .plain_share = share});
    s.rounds(256);
    std::vector<size_t> n;
    for (const fake::Job& j : s.s->jobs) n.push_back(j.out.size());
    n.insert(n.end(), s.f.cards.asked.begin(), s.f.cards.asked.end());
    return n;
  };
  const std::vector<size_t> at = wrote(0.65);
  CHECK(at != wrote(1));
  uint32_t values = 0;
  for (const model::Settings* s : model::kAllSettings)
    for (const uint32_t cards : model::kSplits)
      if (const model::PlainShare* const p = s->choices.plain_share.find(cards)) {
        CHECK(wrote(p->share) == at);
        ++values;
      }
  std::printf("the settings' share: the plans of 0.65 for %u values\n", values);
}

}  // namespace

int main() {
  test_shares();
  test_deals();
  test_trees();
  test_growing();
  test_ask();
  test_ask_passes();
  test_ask_steps();
  test_trials();
  test_lucky();
  test_priced_once();
  test_settings_share();
  bench();
  bench_every_row();
  std::printf("andermatt planner_test: ok\n");
}
