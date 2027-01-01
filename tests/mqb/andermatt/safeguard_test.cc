// The rules mqb::andermatt::Planner holds beside a plan's worth, through whole rounds, host only: drafts that are never right
// leave the server at its plain speed, and the text behind one of those is drafted from its start; texts whose
// drafts become right are drafted again; a slow search for drafts
// is no part of a plain round's time; a request whose odds are stated as 0 still has a draft verified within the
// window and drafts on; nobody waits longer than the window; and with weak requests among strong ones nobody falls
// below the share of its plain speed the floor names, its price printed for four shares.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "serve.h"

namespace {

using mqb::andermatt::Planner;
using fake::Side;

void test_never_right() {
  for (const uint32_t m : {1u, 8u, 16u}) {
    Side drafts(std::vector<double>(m, 0.8)), plain(std::vector<double>(m, 0.8), false);
    std::ranges::fill(drafts.f.drafters.q, 1e-9);      // never right ...
    std::ranges::fill(drafts.f.drafters.stated, 7e8);  // ... and stated as 0.7 for the first
    drafts.rounds(16);
    const double from = drafts.f.clock.now;
    const uint64_t had = drafts.s->total();
    drafts.rounds(640);
    plain.rounds(640);
    const double speed = double(drafts.s->total() - had) / (drafts.f.clock.now - from) * 1000;
    std::printf("never right, %2u requests: %.1f ids a second against %.1f in plain rounds\n", m, speed, plain.speed());
    CHECK(speed >= 0.98 * plain.speed());
  }
}

// A text whose drafts were never right has sent the server to plain rounds; the next request's are nearly all right.
void test_next_text() {
  Side s({0.95}), plain({0.95}, false);
  s.f.drafters.q[0] = 1e-9;
  s.f.drafters.stated[0] = 7e8;
  s.rounds(200);
  s.s->jobs[0].ended = true;
  s.f.drafters.q[0] = 0.95;
  s.f.drafters.stated[0] = 1;
  s.s->jobs.push_back({.request = 0, .arrives = s.f.clock.now});
  const double from = s.f.clock.now;
  s.rounds(32);
  plain.rounds(32);
  const double speed = double(s.s->jobs[1].out.size()) / (s.f.clock.now - from) * 1000;
  std::printf("behind a text whose drafts were never right: %.1f ids a second in the next one's first 32 rounds, %.1f in "
              "plain ones\n", speed, plain.speed());
  CHECK(speed >= 2 * plain.speed());
}

// Texts whose drafts are never right for 200 rounds and nearly always from there on, on cards with a list for every number of
// rows, the first of them past the plain one far dearer: a trial shows that drafts pay again.
void test_texts_turn() {
  const std::vector<double> q(8, 1e-9);
  const auto of = [&](bool drafts) {
    auto f = std::make_unique<fake::Fake>(8);
    f->drafters.q = q;
    if (drafts) f->drafters.facts_[0].pass_ms.clear();   // the step drafter alone
    else f->drafters.facts_.clear();
    std::ranges::fill(f->drafters.stated, 7e8);
    f->cards.facts_.lists.clear();
    for (uint32_t rows = 8; rows <= 40; ++rows)
      f->cards.facts_.lists.push_back({.rows = rows, .ms = fake::over_depth(rows, 1, rows == 8 ? 20.2 : 25.6 + 0.95 * (rows - 9))});
    f->cards.asked.assign(f->cards.facts_.lists.size(), 0);
    auto s = std::make_unique<fake::Serve>(*f, mqb::andermatt::Round::Rules{.copies = false, .plain_share = fake::kShare});
    for (uint32_t r = 0; r < 8; ++r) s->jobs.push_back({.request = r});
    return std::pair(std::move(f), std::move(s));
  };
  const auto rounds = [](fake::Fake& f, fake::Serve& s, uint32_t n) {   // ids a second
    const double from = f.clock.now;
    const uint64_t had = s.total();
    s.run([&, to = s.rounds + n] { return s.rounds >= to; });
    return double(s.total() - had) / (f.clock.now - from) * 1000;
  };
  auto [f, s] = of(true);
  auto [g, plain] = of(false);
  const double slow = rounds(*g, *plain, 200), before = rounds(*f, *s, 200);
  std::ranges::fill(f->drafters.q, 0.95);
  std::ranges::fill(f->drafters.stated, 1.0);
  rounds(*f, *s, 2 * Planner::kWindow);
  const double after = rounds(*f, *s, 200);
  std::printf("texts that turn: %.1f ids a second while no draft is right, %.1f once 0.95 are; %.1f in plain rounds\n", before,
              after, slow);
  CHECK(before >= 0.95 * slow);
  CHECK(after >= 1.2 * slow);
}

// The search for drafts takes the host's time, so a round that searched and then drafts nothing says nothing of a plain
// one's time. Drafts worth more than such rounds and less than plain ones leave the server at its plain speed, whether its
// first rounds draft or find nothing to draft; drafts worth the search are drafted from either start.
void test_slow_search() {
  for (const bool good : {false, true})
    for (const uint32_t m : {1u, 8u, 16u})
      for (const bool trees : {false, true})
        for (const uint32_t nothing : {0u, 24u}) {   // the rounds before there is anything to draft
          const std::vector<double> q(m, good ? 0.95 : 0.5);
          Side s(q), plain(q, false);
          if (trees) s.f.drafters.facts_.pop_back();   // the block drafter's drafts have branches
          else std::erase_if(s.f.cards.facts_.lists, [](const auto& l) { return l.trees; });
          s.s = std::make_unique<fake::Serve>(s.f, mqb::andermatt::Round::Rules{.copies = false, .plain_share = fake::kShare});
          for (uint32_t r = 0; r < m; ++r) s.s->jobs.push_back({.request = r});
          s.f.drafters.search = good ? 2 : 8;
          std::ranges::fill(s.f.drafters.stated, 1e-6);
          s.rounds(nothing);
          std::ranges::fill(s.f.drafters.stated, 1.0);
          s.rounds(2 * Planner::kWindow);
          const double from = s.f.clock.now;
          const uint64_t had = s.s->total(), drafts = s.f.drafters.drafts;
          s.rounds(512);
          plain.rounds(512);
          const double speed = double(s.s->total() - had) / (s.f.clock.now - from) * 1000 / plain.speed();
          std::printf("a slow search, odds %.2f, %2u requests, %s, %2u rounds without drafts first: %.3f of the plain speed, "
                      "%.0f %% of the rounds draft\n", q[0], m, trees ? "trees " : "chains", nothing, speed,
                      double(s.f.drafters.drafts - drafts) / 5.12);
          CHECK(speed >= (good ? 1.05 : 0.96));
        }
}

void test_understated() {
  Side s({0.9});
  s.f.drafters.stated[0] = 0;
  s.rounds(Planner::kWindow + 8);   // with the plain ones timed among them
  CHECK(s.f.drafters.checked_[0] > 0);
  s.rounds(400);
  std::printf("odds stated as 0, truly 0.9: %u drafts verified in 472 rounds, %u kept\n", s.f.drafters.checked_[0],
              s.f.drafters.kept_[0]);
  CHECK(s.f.drafters.checked_[0] > 50);   // a kept one is followed by the next until one misses
}

void test_all_right() {
  Side s(std::vector<double>(16, 1.0));
  uint32_t most = 0;
  for (uint32_t i = 0; i < 400; ++i) {
    s.rounds(1);
    for (uint32_t r = 0; r < 16; ++r) most = std::max(most, s.s->round.planner().waited(r));
  }
  std::printf("every draft right, 16 requests: at most %u rounds without a verified draft\n", most);
  CHECK(most < Planner::kWindow);
}

// What each answer wrote in 512 rounds against what it writes in plain rounds of the same time, for four shares of the plain
// speed that no request may fall below: the slowest holds the share, where the odds promise more than is kept too, and
// a lower share never writes fewer ids in all.
void test_floor() {
  const std::vector<double> mixed{0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 0.9, 0.95};
  struct Case {
    std::vector<double> q;
    double stated, least;   // the odds over the true ones; the speed over the plain one at a share of 1
  };
  for (const Case& c : {Case{mixed, 1.0, 0.99}, Case{mixed, 1.6, 0.99}, Case{std::vector<double>(8, 0.7), 1.0, 1.04},
                        Case{std::vector<double>(8, 0.9), 1.0, 1.3}}) {
    double before = 0;
    for (const double share : {1.0, 0.8, 0.65, 0.0}) {
      Side s(c.q, true, {.copies = false, .plain_share = share}), plain(c.q, false);
      for (size_t r = 0; r < c.q.size(); ++r) s.f.drafters.stated[r] = std::min(c.stated, 1 / c.q[r]);
      s.rounds(512);
      plain.until(s.f.clock.now);
      uint32_t slowest = 0;
      for (uint32_t r = 0; r < 8; ++r)
        if (s.s->jobs[r].out.size() < s.s->jobs[slowest].out.size()) slowest = r;
      const double held = double(s.s->jobs[slowest].out.size()) / plain.s->least(), speed = s.speed() / plain.speed();
      std::printf("odds %.2f to %.2f, stated %.1f times, a share of %.2f: %.1f ids a second, plain %.1f (%.3f x); the "
                  "slowest (%.2f) writes %.3f of its plain speed\n", c.q.front(), c.q.back(), c.stated, share, s.speed(),
                  plain.speed(), speed, c.q[slowest], held);
      CHECK(held >= share - 0.03);
      if (share == 1.0) CHECK(speed >= c.least);
      CHECK(speed >= before - 0.02);
      before = speed;
    }
  }
}

}  // namespace

int main() {
  test_never_right();
  test_next_text();
  test_texts_turn();
  test_slow_search();
  test_understated();
  test_all_right();
  test_floor();
  std::printf("andermatt safeguard_test: ok\n");
}
