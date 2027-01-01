#include "mqb/prefill/order.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace mqb::prefill {

namespace {

// What a card does in a microsecond: multiply-adds of a bf16 product, bytes of its memory, bytes to another card while
// that one sends too. From the launches of prompts of 4,096 and 32,768 ids on two B70s, PCIe 3.0 x16. A faster link leaves
// more room beside the same units.
constexpr double kMacs = 60e6, kBytes = 500e3, kLink = 8.6e3;

// A unit, and how far every chunk behind has to have left its state before it: past the layer whose place it reads.
struct Step : Unit {
  uint32_t behind = 0;
};
using Chunks = std::vector<std::vector<Step>>;
Chunks steps_of(const std::vector<std::vector<Unit>>& chunks, uint32_t lanes, uint32_t places) {
  Chunks out;
  for (const std::vector<Unit>& units : chunks) {
    std::vector<uint32_t> through{0};   // by layer read ahead: what the chunk has left behind it
    std::vector<Step>& steps = out.emplace_back();
    for (const Unit& u : units) {
      Step s{u};
      // chunks that take turns in one lane each have the places for themselves
      if (lanes > 1 && places > 0 && u.ahead > places) s.behind = through.at(u.ahead - places);
      if (u.ahead > 0) through.resize(std::max(through.size(), size_t(u.ahead) + 1)), through[u.ahead] = u.leaves;
      steps.push_back(s);
    }
  }
  return out;
}

using PerCard = std::array<double, kMostCards>;

// The walk of the chunks in flight as far as it is recorded.
struct Walk {
  struct Lane {
    uint32_t chunk = 0, unit = 0, left = 0, keeps = 0, turns = 0;   // turns: still to pass before its first unit
    PerCard ready{};                                                // the rows its next unit waits for are there
  };
  std::span<const std::vector<Step>> chunks;
  uint32_t lanes = 1;
  uint32_t clocks = 1;          // the cards told apart; 1: one stands for all, whose units are alike
  bool estimate = false;        // the chunks that have not begun are left out
  bool apart = false;           // a unit stands behind one more of the chunk before than its state asks for
  std::vector<Lane> open{};     // the chunks that have begun or may begin, in their order
  uint32_t next = 0;            // the chunk behind them
  size_t turn = 0;              // whose turn it is of `open`; past the last: the first's
  PerCard now{}, link{}, idle{};
  std::vector<uint32_t> steps{}, takes{};   // takes: Order's

  double us() const { return *std::ranges::max_element(now); }
  double waited() const { return std::accumulate(idle.begin(), idle.end(), 0.0); }   // the cards' together

  bool ended(const Lane& l) const { return l.unit == chunks[l.chunk].size(); }
  // The chunk behind has its lane, which chunk `next - lanes` had, and the one before it has begun.
  bool may_open() const {
    return next < chunks.size() && (open.empty() || (open.front().chunk + lanes > next && open.back().unit > 0));
  }
  void begin(uint32_t turns) { open.push_back({.chunk = next++, .turns = turns, .ready = now}); }

  // A chunk's next units up to the one that keeps nothing, together: once the first is recorded the others can follow.
  struct Run {
    uint32_t reads = 0, behind = 0, writes = 0, keeps = 0;
  };
  Run run_of(const Lane& l) const {
    Run r;
    for (size_t u = l.unit; u < chunks[l.chunk].size(); ++u) {
      const Step& unit = chunks[l.chunk][u];
      r.reads = std::max(r.reads, unit.reads), r.behind = std::max(r.behind, unit.behind);
      r.writes |= unit.writes, r.keeps |= unit.keeps;
      if (unit.keeps == 0) break;
    }
    return r;
  }
  bool may_record(size_t at) const {
    const Run r = run_of(open[at]);
    if (at > 0 && open[at - 1].left < r.reads) return false;
    // but for a unit inside a cut, or behind one
    if (apart && at > 0 && r.reads > 0 && r.keeps == 0 && open[at].keeps == 0 && open[at - 1].keeps == 0 &&
        open[at - 1].left == r.reads)
      return false;
    if (r.behind > 0 && !estimate && next < chunks.size()) return false;
    for (size_t i = at + 1; i < open.size(); ++i)
      if (open[i].left < r.behind) return false;
    for (size_t i = 0; i < open.size(); ++i) {
      if (i == at || open[i].keeps == 0) continue;
      if (open[i].keeps & r.writes) return false;
      // nor does it begin to keep what that chunk writes before it lets go: each could wait for the next
      if (open[at].keeps == 0 && (run_of(open[i]).writes & r.keeps)) return false;
    }
    return true;
  }
  void record(size_t at) { record(at, work_us(chunks[open[at].chunk][open[at].unit])); }
  void record(size_t at, double work) {
    Lane& l = open[at];
    const Unit& u = chunks[l.chunk][l.unit++];
    const auto computes = [&](uint32_t card) { return clocks == 1 || u.alone == Unit::kEvery || u.alone == card; };
    const PerCard waited_for = l.ready;
    for (uint32_t c = 0; c < clocks; ++c) {
      if (!computes(c)) continue;
      const double from = u.waits ? waited_for[c] : 0;
      idle[c] += std::max(0.0, from - now[c]);
      now[c] = std::max(now[c], from) + work;
      if (u.waits) l.ready[c] = now[c];
    }
    for (uint32_t from = 0; u.sends && from < clocks; ++from) {
      if (!computes(from)) continue;
      link[from] = std::max(link[from], now[from]) + copy_us(u);
      for (uint32_t to = 0; to < clocks; ++to)
        if (to != from || clocks == 1) l.ready[to] = std::max(l.ready[to], link[from]);
    }
    l.left = u.leaves, l.keeps = u.keeps;
    steps.push_back(l.chunk);
  }
  // The next unit of the chunk at `at`; a chunk that ends leaves, and the one behind it reads whatever it wants.
  void pass(size_t at) {
    record(at);
    if (ended(open[at])) {
      open.erase(open.begin() + std::ptrdiff_t(at));
      turn = at;
    }
  }
  // The chunk before it, where that has not ended, is not `distance` units further.
  bool near(size_t at, uint32_t distance) const { return at > 0 && open[at - 1].unit < open[at].unit + distance; }
  // One turn that is not passed over. `distance`: a chunk that near the one before waits, unless all the others wait for it.
  void take(uint32_t distance = 0) {
    for (size_t passed = 0; passed < open.size(); ++passed) {
      const size_t at = turn < open.size() ? turn : 0;
      turn = at + 1;
      Lane& l = open[at];
      if (!may_record(at) || (distance > 0 && near(at, distance))) continue;
      if (l.unit == 0 && l.turns > 0 && open.size() > 1) {
        --l.turns;
        return;
      }
      pass(at);
      return;
    }
    if (distance > 0) return take();
    throw std::logic_error("prompt order: the units of the chunks in flight wait for each other");
  }
  // To the end. `turns(w)`: how many turns later than it could the next chunk begins.
  template <class Turns>
  void run(Turns&& turns) {
    while (next < chunks.size() || !open.empty()) {
      if (may_open()) begin(open.empty() ? 0 : turns(*this));
      else take();
    }
  }
};

bool reads_none(const std::vector<Step>& units) { return units.front().reads == 0; }

Walk plain(std::span<const std::vector<Step>> chunks, uint32_t lanes, uint32_t clocks) {
  Walk w{.chunks = chunks, .lanes = lanes, .clocks = clocks, .apart = reads_none(chunks.front())};
  w.run([](const Walk& now) { return reads_none(now.chunks[now.next]) ? 1u : 0u; });
  return w;
}

Walk searched(std::span<const std::vector<Step>> chunks, uint32_t lanes, uint32_t clocks) {
  Walk w{.chunks = chunks, .lanes = lanes, .clocks = clocks};
  w.run([](const Walk& now) {
    uint32_t best = 0;
    double least = 0;
    for (uint32_t turns = 0; turns < kMostTurns; ++turns) {
      Walk with = now;
      with.estimate = true;
      with.begin(turns);
      while (!with.open.empty()) with.take();
      if (turns == 0 || with.us() < least) best = turns, least = with.us();
    }
    return best;
  });
  return w;
}

// The chunks take turns, each `distance` units behind the one before.
Walk spaced(std::span<const std::vector<Step>> chunks, uint32_t lanes, uint32_t clocks, uint32_t distance) {
  Walk w{.chunks = chunks, .lanes = lanes, .clocks = clocks};
  while (w.next < chunks.size() || !w.open.empty()) {
    if (w.may_open()) w.begin(0);
    else w.take(distance);
  }
  return w;
}

// The search for units that cards compute alone, unit by unit.
Walk balanced(std::span<const std::vector<Step>> chunks, uint32_t lanes, uint32_t clocks) {
  constexpr size_t kFirst = SIZE_MAX;
  struct Kept {
    Walk walk;                // without its steps
    size_t last = kFirst;     // its last one in `steps`
  };
  struct Taken {
    size_t before = kFirst;
    uint32_t chunk = 0;
  };
  std::vector<Taken> steps;   // of every walk kept, each with the one before it
  std::vector<Kept> kept{{Walk{.chunks = chunks, .lanes = lanes, .clocks = clocks}}};
  struct Next {
    size_t walk = 0;
    Taken step{};
    int64_t waited = 0;   // in whole nanoseconds: the same waits in another order are the same number
    double work = 0;
    std::vector<uint32_t> recorded{};   // the chunks before the open ones have ended, those from `next` on have not begun
  };
  const auto recorded = [](const Walk& w) {
    std::vector<uint32_t> at{w.next};
    for (const Walk::Lane& l : w.open) at.push_back(l.chunk), at.push_back(l.unit);
    return at;
  };
  size_t units = 0;
  for (const std::vector<Step>& c : chunks) units += c.size();
  for (size_t n = 0; n < units; ++n) {
    std::vector<Walk> walks;
    std::vector<Next> all;
    for (Kept& k : kept) {
      while (k.walk.may_open()) k.walk.begin(0);
      for (size_t at = 0; at < k.walk.open.size(); ++at) {
        if (!k.walk.may_record(at)) continue;
        Walk& on = walks.emplace_back(k.walk);
        on.pass(at);
        all.push_back({.walk = walks.size() - 1, .step = {k.last, on.steps.back()}, .waited = std::llround(1e3 * on.waited()),
                       .work = std::accumulate(on.now.begin(), on.now.end(), 0.0),
                       .recorded = recorded(on)});
        on.steps.clear();
      }
    }
    if (all.empty()) throw std::logic_error("prompt order: the units of the chunks in flight wait for each other");
    // of walks that waited alike the one that has done more work is ahead: with the least done first, the chunks never get apart
    std::ranges::sort(all, [](const Next& a, const Next& b) {
      return std::tie(a.waited, b.work, a.walk) < std::tie(b.waited, a.work, b.walk);
    });
    kept.clear();
    std::map<std::vector<uint32_t>, uint32_t> alike;
    for (Next& x : all) {
      if (kept.size() == kKept) break;
      if (++alike[std::move(x.recorded)] > kAlike) continue;
      steps.push_back(x.step);
      kept.push_back({std::move(walks[x.walk]), steps.size() - 1});
    }
  }
  Kept& best = *std::ranges::min_element(kept, {}, [](const Kept& k) { return k.walk.us(); });
  for (size_t s = best.last; s != kFirst; s = steps[s].before) best.walk.steps.push_back(steps[s].chunk);
  std::ranges::reverse(best.walk.steps);
  return std::move(best.walk);
}

// The fastest of what the search finds and of the chunks at any one distance.
Walk apart(std::span<const std::vector<Step>> chunks, uint32_t lanes, uint32_t clocks) {
  Walk best = balanced(chunks, lanes, clocks);
  size_t most = 0;
  for (const std::vector<Step>& c : chunks) most = std::max(most, c.size());
  for (uint32_t distance = 1; distance <= most; ++distance)
    if (Walk w = spaced(chunks, lanes, clocks, distance); w.us() < best.us()) best = std::move(w);
  return best;
}

// The chunks take turns and meet in front of each call that may take all their rows. None: they do not have the same such calls, or
// a unit in front of one waits for what stands behind it.
std::optional<Walk> together(std::span<const std::vector<Step>> chunks, uint32_t lanes, uint32_t clocks) {
  const size_t n = chunks.size();
  const auto calls = [](const std::vector<Step>& units) {
    std::vector<uint32_t> of;
    for (const Step& u : units)
      if (u.together != 0) of.push_back(u.together);
    return of;
  };
  const std::vector<uint32_t> of = calls(chunks.front());
  if (n < 2 || n > lanes || of.empty()) return {};
  for (const std::vector<Step>& units : chunks)
    if (calls(units) != of) return {};
  Walk w{.chunks = chunks, .lanes = lanes, .clocks = clocks};
  const auto next = [&](const Walk::Lane& l) -> const Unit& { return chunks[l.chunk][l.unit]; };
  // One turn: a chunk's own unit, or a call with the rows of all. False: every chunk waits.
  const auto take = [&] {
    for (size_t passed = 0; passed < w.open.size(); ++passed) {
      const size_t at = w.turn < w.open.size() ? w.turn : 0;
      w.turn = at + 1;
      const uint32_t call = next(w.open[at]).together;
      if (call == 0) {
        if (!w.may_record(at)) continue;
        w.pass(at);
        w.takes.push_back(1);
        return true;
      }
      if (w.open.size() < n || !std::ranges::all_of(w.open, [&](const Walk::Lane& l) { return next(l).together == call; })) continue;
      // the first one's launches wait for every chunk's rows
      double work = 0;
      for (const Walk::Lane& l : w.open) {
        const Unit& u = next(l);
        work += work_us(u);
        for (uint32_t c = 0; u.waits && c < clocks; ++c) w.open[0].ready[c] = std::max(w.open[0].ready[c], l.ready[c]);
      }
      for (size_t i = 0; i < n; ++i) {
        if (!w.may_record(i)) return false;
        w.record(i, i == 0 ? work : 0);
        w.takes.push_back(i == 0 ? uint32_t(n) : 0);
      }
      std::erase_if(w.open, [&](const Walk::Lane& l) { return w.ended(l); });
      w.turn = 0;
      return true;
    }
    return false;
  };
  while (w.next < n || !w.open.empty()) {
    if (w.may_open()) w.begin(0);
    else if (!take()) return {};
  }
  return w;
}

// The walk in the order `steps`; none where a unit may not be recorded there or the walk does not end with it.
std::optional<Walk> replayed(std::span<const std::vector<Step>> chunks, uint32_t lanes, uint32_t clocks, std::span<const uint32_t> steps) {
  Walk w{.chunks = chunks, .lanes = lanes, .clocks = clocks};
  for (const uint32_t chunk : steps) {
    while (w.may_open()) w.begin(0);
    const auto at = std::ranges::find(w.open, chunk, &Walk::Lane::chunk);
    if (at == w.open.end() || !w.may_record(size_t(at - w.open.begin()))) return {};
    w.pass(size_t(at - w.open.begin()));
  }
  if (w.next < chunks.size() || !w.open.empty()) return {};
  return w;
}

using Forms = std::span<const std::vector<std::vector<Unit>>, kCuts>;

// The clocks its estimate takes: one where the units are alike on every card, else one a card.
uint32_t clocks_of(Forms forms, uint32_t lanes, uint32_t cards, uint32_t places) {
  bool alike = true;
  for (const std::vector<std::vector<Unit>>& chunks : forms) {
    if (chunks.size() != forms[0].size()) throw std::logic_error("prompt order: a walk whose forms differ in their chunks");
    for (const std::vector<Unit>& units : chunks) {
      if (units.empty() || units.back().keeps != 0)
        throw std::logic_error("prompt order: a chunk without a unit, or whose last one keeps scratch");
      for (const Unit& u : units) {
        if (u.alone == Unit::kEvery) continue;
        if (u.alone >= cards || cards > kMostCards) throw std::logic_error("prompt order: a unit of a card the walk has not");
        alike = false;
      }
      if (places > 0 && lanes > 1 && chunks.size() > lanes && std::ranges::any_of(units, [](const Unit& u) { return u.ahead != 0; }))
        throw std::logic_error("prompt order: experts read ahead in a walk of more chunks than lanes");
    }
  }
  return alike ? 1 : cards;
}

// A walk at each of the Cuts, and the best order so far.
struct Found {
  std::array<Chunks, kCuts> steps;
  uint32_t clocks = 1;
  Walk best{};
  Cuts cuts = Cuts::None;

  void surely(Walk w, Cuts at) {
    if (w.us() < (1 - kSure) * best.us()) best = std::move(w), cuts = at;
  }
  // The order whose calls take the rows of several chunks, of those at each of the Cuts the shortest; false: none has such calls.
  bool take_together(Forms forms, uint32_t lanes) {
    std::optional<Walk> of;
    for (uint32_t c = 0; c < kCuts; ++c)
      if (c == 0 || forms[c] != forms[c - 1])
        if (std::optional<Walk> w = together(steps[c], lanes, clocks); w && (!of || w->us() < of->us())) of = std::move(w), cuts = Cuts(c);
    if (of) best = std::move(*of);
    return of.has_value();
  }
  Order order() && { return {cuts, std::move(best.steps), std::move(best.takes), best.us(), *std::ranges::max_element(best.idle)}; }
};
// The first two orders. The walk points into `f.steps`.
void first_two(Found& f, Forms forms, uint32_t lanes) {
  f.best = plain(f.steps[0], lanes, f.clocks);
  if (forms[1] != forms[0])
    if (Walk w = plain(f.steps[1], lanes, f.clocks); w.us() < f.best.us()) f.best = std::move(w), f.cuts = Cuts::Crossings;
  if (forms[2] != forms[1]) f.surely(searched(f.steps[2], lanes, f.clocks), Cuts::All);
}

}  // namespace

double work_us(const Unit& u) { return double(u.macs) / kMacs + double(u.bytes) / kBytes + double(u.holds) / kLink; }
double copy_us(const Unit& u) { return double(u.sends) / kLink; }

std::vector<Unit> units_alike(uint32_t n, const Unit& one) {
  std::vector<Unit> units(n, one);
  for (uint32_t u = 0; u < n; ++u) units[u].reads = units[u].leaves = u + 1;
  return units;
}

Order order(Forms forms, uint32_t lanes, uint32_t cards, uint32_t places, bool together) {
  lanes = std::max(lanes, 1u);
  if (forms[0].empty()) return {};
  Found f{.steps = {}, .clocks = clocks_of(forms, lanes, cards, places)};
  for (uint32_t c = 0; c < kCuts; ++c) f.steps[c] = steps_of(forms[c], lanes, places);
  if (together && f.take_together(forms, lanes)) return std::move(f).order();
  first_two(f, forms, lanes);
  if (f.clocks > 1 && lanes > 1 && forms[0].size() > 1)
    for (uint32_t c = 0; c < kCuts; ++c)
      if (c == 0 || forms[c] != forms[c - 1]) f.surely(apart(f.steps[c], lanes, f.clocks), Cuts(c));
  return std::move(f).order();
}

Order order_like(Forms forms, uint32_t lanes, uint32_t cards, uint32_t places, const Order& like) {
  lanes = std::max(lanes, 1u);
  if (forms[0].empty()) return {};
  Found f{.steps = {}, .clocks = clocks_of(forms, lanes, cards, places)};
  for (uint32_t c = 0; c < kCuts; ++c) f.steps[c] = steps_of(forms[c], lanes, places);
  first_two(f, forms, lanes);
  if (like.takes.empty())
    if (std::optional<Walk> w = replayed(f.steps[size_t(like.cuts)], lanes, f.clocks, like.steps)) f.surely(std::move(*w), like.cuts);
  return std::move(f).order();
}

}  // namespace mqb::prefill
