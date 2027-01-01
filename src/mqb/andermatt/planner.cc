#include "mqb/andermatt/planner.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace mqb::andermatt {

double Planner::plain_price(const Book::Shape& shape) const {
  const std::vector<uint32_t> one(shape.requests, 1), any(shape.requests, UINT32_MAX);
  const Book::Pick p = book_.list(shape, false, one, any);
  if (p.list < 0) throw std::logic_error("Planner: no list takes a row of each request");
  return p.ms + book_.rest();
}

double Planner::Outcome::plain_ratio() const {
  const uint32_t n = std::min(plain_rounds, kPlain);
  std::array<double, kPlain> of = plain;
  std::ranges::nth_element(of.begin(), of.begin() + n / 2, of.begin() + n);
  return of[n / 2];
}

std::pair<double, double> Planner::Outcome::ahead(double speed) const {
  const double more = since.ids - speed * since.ms;
  const double square = since.ids2 - 2 * speed * since.both + speed * speed * since.ms2;
  return {more, square > 1e-12 ? more / std::sqrt(square) : 0.0};
}

template <class F>
const Planner::Outcome* Planner::nearest(const Book::Shape& shape, F&& has) const {
  const uint32_t most = book_.cards().requests;
  for (uint32_t far = 0; far <= most; ++far)
    for (const int64_t n : {int64_t(shape.requests) - far, int64_t(shape.requests) + far}) {
      if (n < 1 || n > int64_t(most)) continue;
      Book::Shape s = shape;
      s.requests = uint32_t(n);
      if (const Outcome& o = outcome(s); has(o)) return &o;
    }
  return nullptr;
}

double Planner::plain_ms(const Book::Shape& shape) const {
  // what this server's plain rounds take over the book's price is nearly the same for every number of requests
  const Outcome* const o = nearest(shape, [](const Outcome& x) { return x.plain_rounds >= kFew; });
  return plain_price(shape) * (o ? o->plain_ratio() : 1.0);
}

bool Planner::plain_due(const Book::Shape& shape, uint32_t more) const {
  const Outcome& o = outcome(shape);
  if (!book_.learns()) return false;   // the book's price is a plain round's time then
  if (!nearest(shape, [](const Outcome& x) { return x.plain_rounds >= kPlain; })) return o.drafted + more >= kRetry;
  return o.drafted + more >= kWindow && o.speed() * plain_ms(shape) - shape.requests <= kCost * o.written;
}

void Planner::part(std::span<const Request> requests, const Book::Shape& shape) {
  for (const Request r : requests) step_.of.push_back({.request = r});
  const double plain = plain_price(shape);
  step_.plain += plain;
  step_.left += plain;
}

Planner::Mode Planner::begin(const Book::Shape& shape) {
  Outcome& o = outcome(shape);
  weighed_ = false;
  if (!o.met) {
    if (const Outcome* const near = nearest(shape, [](const Outcome& x) { return x.met; }))
      o.drafts = near->drafts, o.wait = near->wait;
    o.met = true;
  }
  if (o.drafts) return mode_ = plain_due(shape, 0) ? Mode::Plain : Mode::Draft;
  if (!o.trial) {
    if (++o.skipped < o.wait) return mode_ = Mode::Plain;
    o.skipped = 0;
    o.trial = true;
    o.since = {};
  }
  return mode_ = Mode::Retry;
}

void Planner::reset(Request r) {
  of_[r] = {};
  for (size_t i = 0; i < outcome_.size(); ++i) {
    Outcome& o = outcome_[i];
    const uint32_t requests = uint32_t(i % (book_.cards().requests + 1));
    if (o.drafts || o.trial || requests == 0) continue;
    const uint32_t nearer = kWindow / requests;
    o.skipped += nearer;
    o.wait = std::max(kRetry, o.wait - std::min(o.wait, nearer));
  }
}

void Planner::trunks(std::span<const Candidate> c) {
  trunk_.resize(std::max(trunk_.size(), c.size()));
  line_.clear();
  branches_ = false;
  std::vector<uint8_t> nodes;
  for (size_t i = 0; i < c.size(); ++i) {
    draft_tree::trunk(c[i].drafts, nodes);
    const bool branches = nodes.size() < c[i].drafts.size();
    branches_ = branches_ || branches;
    trunk_[i].clear();
    if (c[i].grows) branches_ = true;   // its drafts are its trunk
    if (branches)
      for (const uint8_t n : nodes) trunk_[i].push_back(c[i].drafts.odds[n]);
    line_.push_back(branches ? std::span<const double>(trunk_[i]) : c[i].drafts.odds);
  }
}

Planner::Plan Planner::fill(std::span<const Candidate> c, const Book::Shape& shape, const Spent& spent, double sunk,
                            bool drafts, std::span<const uint32_t> tests, uint32_t due, double spare) {
  const uint32_t m = uint32_t(c.size());
  const double speed = outcome(shape).speed(), plain = plain_price(shape);
  // the step's other lists: their time, their plain rounds, and what the one of their requests with the least to spare has:
  // it may come to be one id behind, all rounds together
  double beside_ms = 0, beside_plain = 0, beside = std::numeric_limits<double>::infinity();
  if (shape.parted) {
    beside_ms = step_.ms + step_.left - plain;
    beside_plain = step_.plain - plain;
    for (const Step::Of& o : step_.of)
      if (!std::ranges::contains(c, o.request, &Candidate::request)) beside = std::min(beside, o.ids + of_[o.request].ahead + 1.0);
  }
  Plan top, trial;   // trial: on a list this server has hardly timed
  top.worth = trial.worth = -std::numeric_limits<double>::infinity();
  std::vector<Book::Pick> lists;
  std::vector<uint32_t> n(m);
  std::vector<double> ids(m);
  std::vector<uint32_t> rows(m), room(m);
  std::vector<double> behind(m), right(m), first(m), head(m);   // head: the odds of i's next draft, below 0: none goes in
  for (uint32_t i = 0; i < m; ++i) {
    room[i] = c[i].room;
    behind[i] = owed(c[i].request);
    right[i] = rate(c[i].request);
  }
  for (const bool trees : {false, true}) {
    if (trees && !branches_) break;
    // the odds of candidate i's draft `at`, below 0 where it has none; a tree that grows makes the node here
    const auto odds = [&](uint32_t i, uint32_t at) {
      if (trees && c[i].grows) return c[i].grows->odds(at);
      const std::span<const double> of = trees ? c[i].drafts.odds : line_[i];
      return at < of.size() ? of[at] : -1.0;
    };
    const auto next_odds = [&](uint32_t i) { return drafts && n[i] + 1 < c[i].room ? odds(i, n[i]) : -1.0; };
    std::ranges::fill(n, 0u);
    for (uint32_t i = 0; i < m; ++i) first[i] = next_odds(i);
    book_.lists(shape, trees, lists);
    bool tested = false;   // the cheapest list that takes the test drafts has been filled
    for (const Book::Pick& l : lists) {
      // The first list that takes the due test drafts runs them whatever the floor says; a trial takes the first that pays
      // (kTrial) and goes no wider.
      const bool exempt = due > 0 && !tested;
      if (mode_ == Mode::Retry && due > 0 && !exempt) break;
      bool refused = false;   // the floor refused a deal of the likeliest drafts
      for (const bool weakest : {false, true}) {   // whose rows come first: the likeliest drafts', the requests' below the floor
        if (weakest && (!refused || exempt)) break;
        std::ranges::fill(n, 0u);
        std::ranges::fill(ids, 1.0);
        std::ranges::fill(rows, 1u);
        head = first;
        uint32_t total = m;
        if (!book_.takes(l.list, rows, room)) break;
        std::optional<double> pass = spent(l.list, n);
        // one draft more of candidate i, or i is barred: what does not fit now fits no wider deal either
        const auto add = [&](uint32_t i) {
          ++rows[i];
          ++n[i];
          if (book_.takes_more(l.list, i, rows[i], total + 1, room[i]))
            if (const std::optional<double> p = spent(l.list, n); p) {
              pass = p;
              ids[i] += head[i];
              head[i] = next_odds(i);
              ++total;
              return true;
            }
          --rows[i];
          --n[i];
          head[i] = -1.0;
          return false;
        };
        bool all = true;   // of the tests that must be in; those behind them join where rows are free
        for (uint32_t t = 0; t < tests.size(); ++t) {
          const bool in = head[tests[t]] >= 0 && add(tests[t]);
          if (!in && t < std::max(due, 1u)) all = false;
        }
        if (!all) break;
        while (true) {
          const double ms = *pass + l.ms + book_.rest(), floor = share_ * (ms - sunk + beside_ms) / (plain + beside_plain);
          uint32_t next = m;
          const bool none = total == m;   // a plain round always holds
          bool holds = floor <= beside + 1e-9;
          double most = 0;
          for (uint32_t i = 0; i < m; ++i) {
            const double below = floor + behind[i] - 1.0 - std::min(double(n[i]), right[i] * (ids[i] - 1.0));
            if (below <= 1e-9) continue;
            holds = false;
            if (weakest && head[i] >= 0 && below > most) {
              most = below;
              next = i;
            }
          }
          refused = refused || !holds;
          const bool pays = total * plain >= kTrial * m * (ms - spare);
          if ((mode_ == Mode::Retry && due > 0 ? pays : holds || none || exempt) && book_.fills(l.list, rows)) {
            tested = tested || due > 0;
            const double sum = std::accumulate(ids.begin(), ids.end(), 0.0);
            const auto keep = [&](Plan& p, double w) {
              if (w <= p.worth) return;
              p = {l.list, trees, n, ids, sum, ms, w};
            };
            keep(top, worth(sum, ms, speed));
            if (l.untimed) keep(trial, worth(sum, ms - 0.1 * l.ms, speed));
          }
          if (total == book_.facts(l.list).rows) break;
          if (next == m) {   // the likeliest draft not yet in
            most = 0;
            for (uint32_t i = 0; i < m; ++i)
              if (head[i] > most) {
                most = head[i];
                next = i;
              }
          }
          if (next == m) break;
          add(next);
        }
      }
    }
  }
  return trial.list >= 0 && trial.worth >= top.worth ? trial : top;
}

Planner::Plan Planner::best(std::span<const Candidate> c, const Book::Shape& shape, const Spent& spent, double sunk) {
  // The requests whose first draft goes in whatever its odds: the due ones, the longest without a verified draft
  // first (a retry: at least one), then those whose last test draft was kept, then those that join.
  trunks(c);
  std::vector<uint32_t> tests;
  uint32_t due_n = 0;
  if (mode_ != Mode::Plain) {
    for (uint32_t i = 0; i < c.size(); ++i)
      if (!c[i].drafts.empty() && c[i].room > 1) tests.push_back(i);
    const auto rank = [&](uint32_t i) {
      const Standing& s = of_[c[i].request];
      if (due(c[i].request)) return 3;
      return s.follow || s.testing ? 2 : s.waited >= kWindow / 2 || mode_ == Mode::Retry ? 1 : 0;
    };
    std::ranges::stable_sort(tests, [&](uint32_t a, uint32_t b) {
      return rank(a) != rank(b) ? rank(a) > rank(b) : of_[c[a].request].waited > of_[c[b].request].waited;
    });
    due_n = uint32_t(std::ranges::count_if(tests, [&](uint32_t i) { return rank(i) == 3; }));
    if (mode_ == Mode::Retry && !tests.empty()) due_n = std::max(due_n, 1u);
    if (tests.empty() || (due_n == 0 && rank(tests[0]) < 2)) tests.clear();   // nobody to join
    std::erase_if(tests, [&](uint32_t i) { return rank(i) == 0; });
  }
  if (!tests.empty()) {
    if (Plan p = fill(c, shape, spent, sunk, true, tests, due_n); p.list >= 0) return p;
    // the pass of a trial has run: where no list earns its time too, one that earns its own
    if (mode_ == Mode::Retry && sunk > 0)
      if (Plan p = fill(c, shape, spent, sunk, true, tests, due_n, sunk); p.list >= 0) return p;
  }
  Plan p = fill(c, shape, spent, sunk, mode_ == Mode::Draft, {}, 0);
  if (p.list < 0) throw std::logic_error("Planner: no list takes a row of each request");
  return p;
}

// What the asks' passes have room for beside them, at no pass more and none of more rows: a draft for each request that has
// none, then one more at a time for the one with the fewest.
void Planner::fill_up(std::vector<DraftAsk>& asks, std::span<const Asker> askers, uint32_t source, Drafters& drafters) {
  const SourceFacts& f = book_.sources()[source];
  std::vector<uint32_t> rows;
  for (const PassRows& p : drafters.passes(source, asks)) rows.push_back(p.rows);
  const auto fits = [&] { return std::ranges::equal(drafters.passes(source, asks), rows, {}, &PassRows::rows); };
  std::vector<uint32_t> most;   // of each ask
  for (size_t i = 0; i < askers.size(); ++i) {
    const Asker& a = askers[i];
    const uint32_t deepest = std::min(f.most, a.room - 1);
    if (most.size() < asks.size() && asks[most.size()].request == a.request) {
      most.push_back(deepest);
      continue;
    }
    if (!a.copy.empty() || deepest == 0 || (a.sampled && !f.samples)) continue;
    const auto at = asks.insert(asks.begin() + std::ptrdiff_t(most.size()),
                                DraftAsk{.request = a.request, .pos = a.pos, .anchor = a.anchor,
                                         .depth = f.whole_block ? deepest : 1, .temperature = a.temperature, .seed = a.seed});
    if (fits()) most.push_back(deepest);
    else asks.erase(at);
  }
  while (true) {
    DraftAsk* next = nullptr;
    for (size_t i = 0; i < asks.size(); ++i)
      if (asks[i].depth < most[i] && (!next || asks[i].depth < next->depth)) next = &asks[i];
    if (!next) return;
    ++next->depth;
    if (!fits()) most[size_t(next - asks.data())] = --next->depth;
  }
}

bool Planner::steps(std::span<const Asker> askers, const Book::Shape& shape) const {
  const std::vector<uint32_t> one(askers.size(), 1);
  std::vector<uint32_t> room;
  for (const Asker& a : askers) room.push_back(a.room);
  return book_.list(shape, false, one, room).list >= 0;
}

Planner::Ask Planner::ask(std::span<const Asker> askers, const Book::Shape& shape, Drafters& drafters) {
  Ask out;
  if (mode_ == Mode::Plain) return out;
  const std::span<const SourceFacts> sources = book_.sources();
  std::vector<Candidate> c(askers.size());
  std::vector<std::vector<double>> expected(askers.size());
  std::vector<DraftAsk> asks;
  double most_worth = -std::numeric_limits<double>::infinity(), least_ms = std::numeric_limits<double>::infinity();
  for (uint32_t s = 0; s < sources.size(); ++s) {
    const SourceFacts& f = sources[s];
    for (size_t i = 0; i < askers.size(); ++i) {
      const Asker& a = askers[i];
      c[i] = {.request = a.request, .room = a.room};
      if (!a.copy.empty()) {
        c[i].drafts = draft_tree::chain({}, a.copy);
        continue;
      }
      if (!a.sampled || f.samples) {
        const std::span<const double> odds = drafters.expect(s, a.request);
        expected[i].assign(odds.begin(), odds.end());
        c[i].drafts = draft_tree::chain({}, expected[i]);
        of_[a.request].drafts = true;
      }
    }
    weighed_ = weighed_ || std::ranges::any_of(c, [](const Candidate& x) { return !x.drafts.empty(); });
    // How deep asker i is asked for where list `list` verifies n of its drafts; 0: not at all.
    const auto depth = [&](int list, size_t i, uint32_t n) -> uint32_t {
      const Asker& a = askers[i];
      if (n == 0 || !a.copy.empty()) return 0;
      const uint32_t more = f.whole_block ? f.most : f.stepwise ? std::min(n + 1, book_.share(list, i) - 1) : n;
      return std::min({more, f.most, a.room - 1});
    };
    const auto name = [&](int list, std::span<const uint32_t> n) {
      asks.clear();
      for (size_t i = 0; i < askers.size(); ++i) {
        const Asker& a = askers[i];
        if (n[i] == 0 || !a.copy.empty()) continue;
        asks.push_back({.request = a.request, .pos = a.pos, .anchor = a.anchor, .depth = depth(list, i, n[i]),
                        .temperature = a.temperature, .seed = a.seed});
      }
    };
    // The lists deal the same drafts out in nearly the same order, so the same depths come once a list: their passes are
    // laid out and priced once.
    priced_.clear();
    const Spent spent = [&](int list, std::span<const uint32_t> n) -> std::optional<double> {
      depths_.clear();
      for (size_t i = 0; i < askers.size(); ++i) depths_.push_back(char16_t(depth(list, i, n[i])));
      const auto [at, fresh] = priced_.try_emplace(depths_, 0.0);
      if (fresh) {
        name(list, n);
        if (!asks.empty()) {
          const double ms = book_.pass(s, drafters.passes(s, asks), shape.depth);
          at->second = ms > 0 ? std::optional(ms) : std::nullopt;
        }
      }
      return at->second;
    };
    const Plan p = best(c, shape, spent, 0.0);
    if (mode_ == Mode::Retry) {   // of the sources' trials the one of the least time
      if (p.ms >= least_ms || std::ranges::all_of(p.n, [](uint32_t n) { return n == 0; })) continue;
      least_ms = p.ms;
    } else {
      if (p.worth <= most_worth) continue;
      most_worth = p.worth;
    }
    name(p.list, p.n);
    out = {};
    if (asks.empty()) continue;
    if (!f.stepwise) fill_up(asks, askers, s, drafters);
    const std::span<const PassRows> passes = drafters.passes(s, asks);
    out = {int(s), asks, {passes.begin(), passes.end()}, book_.pass(s, passes, shape.depth)};
  }
  const double speed = outcome(shape).speed();
  if (out.source < 0 || !sources[size_t(out.source)].stepwise || speed == 0.0) return out;
  // A step of the pass is shared by its requests: a draft less likely than its part of that time is not worth it.
  uint32_t deepest = 0;
  for (const DraftAsk& a : out.asks) deepest = std::max(deepest, a.depth);
  const double below = kTimeWeight * speed * out.ms / deepest / double(out.asks.size());
  for (DraftAsk& a : out.asks) {
    const Standing& s = of_[a.request];
    const bool test = mode_ == Mode::Retry || s.waited >= kWindow / 2 || s.follow || s.testing;
    a.stop_below = test ? 0.0 : below;
  }
  return out;
}

Planner::Plan Planner::cut(std::span<const Candidate> c, const Book::Shape& shape, double spent) {
  return best(c, shape, [&](int, std::span<const uint32_t>) { return std::optional(spent); }, spent);
}

void Planner::planned(std::span<const Candidate> c, const Plan& plan) {
  if (mode_ == Mode::Plain) return;
  for (size_t i = 0; i < c.size(); ++i) {
    Standing& s = of_[c[i].request];
    s.testing = plan.n[i] > 0 && (due(c[i].request) || s.follow || mode_ == Mode::Retry);
    s.follow = false;
    if (plan.n[i] > 0) s.waited = 0;
    else s.waited += s.drafts || !c[i].drafts.empty();
  }
}

void Planner::wrote(std::span<const Candidate> c, const Plan& plan, std::span<const uint32_t> kept,
                    const Book::Shape& shape, double ms, bool passed) {
  if (!book_.learns()) ms = plan.ms;   // a plan never follows the clock then
  Outcome& o = outcome(shape);
  const double plain = plain_ms(shape);
  const uint32_t ids = std::accumulate(kept.begin(), kept.end(), uint32_t(c.size()));
  const bool drafted = passed || std::ranges::any_of(plan.n, [](uint32_t n) { return n > 0; });
  const auto offered = [](const Candidate& x) { return !x.drafts.empty(); };
  if (drafted || weighed_ || (mode_ != Mode::Plain && std::ranges::any_of(c, offered))) {
    const auto add = [](double& sum, double fade, double x) { sum = sum * fade + x; };
    add(o.ids, kFade, ids);
    add(o.ms, kFade, ms);
    add(o.since.ids, kFade, ids);
    add(o.since.ms, kFade, ms);
    add(o.since.ids2, kFade * kFade, double(ids) * ids);
    add(o.since.both, kFade * kFade, ids * ms);
    add(o.since.ms2, kFade * kFade, ms * ms);
    const auto [more, sure] = o.ahead(shape.requests / plain);
    if (o.drafts && sure <= -kSure) {
      o.drafts = o.trial = false;
      o.wait = kRetry, o.skipped = 0;
    } else if (!o.drafts && sure >= kSure) {   // what drafts were worth before is over
      o.drafts = true;
      o.trial = false;
      o.wait = kRetry;
      o.ids = o.since.ids;
      o.ms = o.since.ms;
    } else if (!o.drafts && more <= 0) {
      o.trial = false;
      o.wait = std::min(2 * o.wait, kWindow);
    }
    ++o.rounds;
    ++o.drafted;
    o.written += ids;
  } else {
    o.plain[o.plain_rounds++ % kPlain] = ms / plan.ms;
    o.drafted = 0;
    o.written = 0;
  }
  constexpr double kKeeps = 1.0 - 1.0 / kWindow;
  // in a step of `took` plain rounds
  const auto ahead = [&](Request r, double wrote, double took) { of_[r].ahead = of_[r].ahead * kKeeps + wrote - share_ * took; };
  for (size_t i = 0; i < c.size(); ++i) {
    Standing& s = of_[c[i].request];
    if (std::exchange(s.testing, false)) s.follow = kept[i] > 0;
    if (plan.n[i] > 0) {
      s.promised = s.promised * kKeeps + plan.each[i] - 1.0;
      s.kept = s.kept * kKeeps + kept[i];
    }
    if (!shape.parted) ahead(c[i].request, kept[i] + 1.0, drafted ? ms / plain : 1.0);
  }
  if (!shape.parted) return;
  step_.ms += ms;
  step_.left -= plain_price(shape);
  step_.drafted = step_.drafted || drafted;
  for (size_t i = 0; i < c.size(); ++i)
    if (const auto o = std::ranges::find(step_.of, c[i].request, &Step::Of::request); o != step_.of.end())
      o->ids = kept[i] + 1.0, o->stepped = true;
  if (!std::ranges::all_of(step_.of, &Step::Of::stepped)) return;
  for (const Step::Of& o : step_.of) ahead(o.request, o.ids, step_.drafted ? step_.ms / step_.plain : 1.0);
}

}  // namespace mqb::andermatt
