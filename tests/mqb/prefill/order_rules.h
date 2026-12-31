#pragma once
// What a model's facts (mqb/prefill/order.h) allow, written a second time for the tests: the chunks whose next unit may be
// recorded, step by step. An order is held to it, and any order it allows has to be one the model's launches run right
// in: allowed(seed) draws them. `places`: of the read ahead, 0 where nothing is copied ahead (order()).
#include <algorithm>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "mqb/prefill/order.h"

namespace mqb::prefill::test {

using Chunks = std::vector<std::vector<Unit>>;

class Rules {
 public:
  Rules(const Chunks& chunks, uint32_t lanes, uint32_t places) : chunks_(chunks), lanes_(lanes), places_(places), at_(chunks.size(), 0) {}
  bool ended(uint32_t c) const { return at_[c] == chunks_[c].size(); }
  bool all() const {
    for (uint32_t c = 0; c < chunks_.size(); ++c)
      if (!ended(c)) return false;
    return true;
  }
  // Why chunk `c`'s next unit may not be recorded now; empty: it may.
  std::string refused(uint32_t c) const {
    if (c >= chunks_.size() || ended(c)) return "the chunk has no further unit";
    if (at_[c] == 0 && c > 0 && at_[c - 1] == 0) return "the chunk before has not begun";
    if (at_[c] == 0 && c >= lanes_ && !ended(c - lanes_)) return "its lane is taken";
    // together with the units it keeps scratch for: nothing may stand in the way of the last of them
    const bool begins = at_[c] == 0 || chunks_[c][at_[c] - 1].keeps == 0;
    for (size_t u = at_[c]; u < chunks_[c].size(); ++u) {
      const Unit& unit = chunks_[c][u];
      if (c > 0 && !ended(c - 1) && left(c - 1) < unit.reads) return "the chunk before has not left the state it reads";
      for (uint32_t o = 0; o < chunks_.size(); ++o) {
        if (o == c) continue;
        if (o > c && !ended(o) && left(o) < freed(c, unit.ahead)) return "a chunk behind holds what it takes";
        if (at_[o] == 0 || chunks_[o][at_[o] - 1].keeps == 0) continue;
        if (chunks_[o][at_[o] - 1].keeps & unit.writes) return "it writes what another chunk keeps";
        for (size_t v = at_[o]; begins && v < chunks_[o].size(); ++v) {
          if (chunks_[o][v].writes & unit.keeps) return "it keeps what another chunk writes before it lets go";
          if (chunks_[o][v].keeps == 0) break;
        }
      }
      if (unit.keeps == 0) break;
    }
    return {};
  }
  void take(uint32_t c) { ++at_[c]; }

 private:
  // What a chunk has left once it is past the layer whose place its layer `ahead` of experts takes.
  uint32_t freed(uint32_t c, uint32_t ahead) const {
    uint32_t most = 0;
    if (lanes_ > 1 && places_ > 0 && ahead > places_)
      for (const Unit& u : chunks_[c])
        if (u.ahead == ahead - places_) most = std::max(most, u.leaves);
    return most;
  }
  uint32_t left(uint32_t c) const { return at_[c] == 0 ? 0 : chunks_[c][at_[c] - 1].leaves; }
  const Chunks& chunks_;
  uint32_t lanes_, places_;
  std::vector<uint32_t> at_;
};

// The time of a walk on `cards` cards by the units' estimates, and the most one of them waits for rows in it: a card begins
// a unit once the rows it reads are there, a card's copies leave one behind the other.
struct Time {
  double us = 0, waited = 0;
};
inline Time time(const Chunks& chunks, uint32_t cards, std::span<const uint32_t> steps) {
  std::vector<double> ends(cards, 0), left(cards, 0), waited(cards, 0);
  std::vector<std::vector<double>> there(chunks.size(), std::vector<double>(cards, 0));   // the rows a chunk's units wait for
  std::vector<size_t> at(chunks.size(), 0);
  for (const uint32_t h : steps) {
    const Unit& unit = chunks[h][at[h]++];
    const auto has = [&](uint32_t card) { return unit.alone == Unit::kEvery || unit.alone == card; };
    for (uint32_t c = 0; c < cards; ++c) {
      if (!has(c)) continue;
      if (unit.waits && there[h][c] > ends[c]) waited[c] += there[h][c] - ends[c], ends[c] = there[h][c];
      ends[c] += work_us(unit);
    }
    for (uint32_t c = 0; unit.sends && c < cards; ++c) {
      if (!has(c)) continue;
      left[c] = std::max(left[c], ends[c]) + copy_us(unit);
      for (uint32_t to = 0; to < cards; ++to)
        if (to != c) there[h][to] = std::max(there[h][to], left[c]);
    }
  }
  return {*std::ranges::max_element(ends), *std::ranges::max_element(waited)};
}

// What is wrong with an order; empty: nothing.
inline std::string problem(const Chunks& chunks, uint32_t lanes, uint32_t places, std::span<const uint32_t> steps) {
  Rules rules(chunks, lanes, places);
  for (size_t i = 0; i < steps.size(); ++i) {
    if (const std::string why = rules.refused(steps[i]); !why.empty())
      return "step " + std::to_string(i) + ", chunk " + std::to_string(steps[i]) + ": " + why;
    rules.take(steps[i]);
  }
  return rules.all() ? "" : "a chunk is not recorded to its end";
}

// The chunks in turns, each `distance` units behind the one before; empty where that leaves none to go on.
inline std::vector<uint32_t> spaced(const Chunks& chunks, uint32_t lanes, uint32_t places, uint32_t distance) {
  Rules rules(chunks, lanes, places);
  std::vector<size_t> at(chunks.size(), 0);
  std::vector<uint32_t> steps;
  for (bool any = true; any;) {
    any = false;
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      if (rules.ended(c) || !rules.refused(c).empty()) continue;
      if (c > 0 && !rules.ended(c - 1) && at[c - 1] < at[c] + distance) continue;
      rules.take(c), ++at[c], steps.push_back(c), any = true;
    }
  }
  return rules.all() ? steps : std::vector<uint32_t>();
}
// The time of the fastest of them.
inline double spaced_us(const Chunks& chunks, uint32_t lanes, uint32_t places, uint32_t cards) {
  double least = 0;
  for (uint32_t distance = 1; distance <= chunks[0].size(); ++distance)
    if (const std::vector<uint32_t> steps = spaced(chunks, lanes, places, distance); !steps.empty())
      if (const double us = time(chunks, cards, steps).us; least == 0 || us < least) least = us;
  return least;
}

// An order the facts allow, drawn; empty where they allow none to the end.
inline std::vector<uint32_t> allowed(const Chunks& chunks, uint32_t lanes, uint32_t places, uint32_t seed) {
  std::mt19937 draw(seed);
  Rules rules(chunks, lanes, places);
  std::vector<uint32_t> steps;
  // a chunk goes on for a while, so that the others fall as far behind as they may
  uint32_t now = 0;
  while (!rules.all()) {
    std::vector<uint32_t> may;
    for (uint32_t c = 0; c < chunks.size(); ++c)
      if (rules.refused(c).empty()) may.push_back(c);
    if (may.empty()) return {};
    if (!std::ranges::contains(may, now) || draw() % 6 == 0) now = may[draw() % may.size()];
    steps.push_back(now);
    rules.take(now);
  }
  return steps;
}

}  // namespace mqb::prefill::test
