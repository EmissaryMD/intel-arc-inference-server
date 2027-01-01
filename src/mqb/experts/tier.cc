#include "mqb/experts/tier.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

namespace mqb::experts {

uint32_t Tier::n_vram(uint32_t l) const {
  uint32_t n = 0;
  for (uint32_t e = 0; e < experts; ++e) n += resident(l, e);
  return n;
}

bool Tier::all() const {
  return std::all_of(vram.begin(), vram.end(), [](uint8_t v) { return v != 0; });
}

size_t Tier::host_bytes(std::function_ref<size_t(uint32_t)> bytes) const {
  size_t n = 0;
  for (uint32_t l = 0; l < layers; ++l) n += size_t(experts - n_vram(l)) * bytes(l);
  return n;
}

double Tier::share(std::span<const uint32_t> profile) const {
  double hit = 0, all = 0;
  for (size_t i = 0; i < vram.size(); ++i) {
    if (!away.empty() && away[i / experts]) continue;
    const double c = profile.empty() ? 1.0 : profile[i];
    all += c;
    hit += vram[i] ? c : 0.0;
  }
  return all > 0 ? hit / all : 1.0;
}

Tier whole(uint32_t layers, uint32_t experts) {
  Tier t;
  t.layers = layers;
  t.experts = experts;
  t.vram.assign(size_t(layers) * experts, 1);
  t.source = "every expert resident";
  return t;
}

uint32_t held(const Room& r, uint32_t experts, bool whole) {
  if (experts == 0 || r.each == 0) return experts;
  const size_t all = size_t(experts) * r.whole, rest = r.each - r.whole;
  if (all == 0 || r.bytes < all) return uint32_t(std::min<size_t>(experts, r.bytes / r.each));
  if (whole) return experts;
  return rest ? uint32_t(std::min<size_t>(experts, (r.bytes - all) / rest)) : 0u;
}

size_t take_ahead(Room& r, uint32_t experts, uint32_t places) {
  if (experts == 0 || r.each == 0) return 0;
  const size_t E = experts, x = r.largest * places, P = r.each, W = r.whole;   // x: a miss in every place
  if (W != 0 && P > W) {
    const auto cost = [&](size_t n) { return E * W + (P - W) * n + (E - n) * x; };
    if (cost(0) <= r.bytes) {
      size_t n = E;
      while (n > 0 && cost(n) > r.bytes) --n;
      r.bytes -= (E - n) * x;
      return (E - n) * x;
    }
  }
  const auto cost = [&](size_t n) { return P * n + (E - n) * x; };
  // Beside places for few misses the room may still take the layers held whole first, and held() then gives the others
  // fewer than n: the places grow until it does not.
  const auto whole_first = [&](size_t n) { return W != 0 && n < E && r.bytes - (E - n) * x >= E * W; };
  size_t n = std::min(E, r.bytes / P);   // the count without the read ahead: at least the answer
  while (n > 0 && (cost(n) > r.bytes || whole_first(n))) --n;
  r.bytes = cost(n) > r.bytes ? 0 : r.bytes - (E - n) * x;
  return (E - n) * x;
}

size_t ahead_bytes(const Tier& t, size_t largest) {
  uint32_t least = t.experts;
  for (uint32_t l = 0; l < t.layers; ++l) least = std::min(least, t.n_vram(l));
  return least == t.experts ? 0 : std::max(t.ahead, kAheadBuffers * ahead_buffer(t.experts, least, largest));
}

namespace {
void give_ahead(Budget::Card& c, uint32_t experts, bool apart) {
  const size_t before = c.room.bytes;
  Room far = c.room;
  c.ahead = take_ahead(c.room, experts, kAheadBuffers);
  if (apart && c.ahead != 0) {
    const size_t more = take_ahead(far, experts, kAheadPlaces);
    if (far.bytes + more == before && 100 * (held(c.room, experts, false) - held(far, experts, false)) <= experts)
      c.room = far, c.ahead = more;
  }
  c.fits = c.room.bytes + c.ahead == before;
}
}  // namespace

Budget::Card& Budget::add(size_t capacity, size_t other, size_t each, size_t whole, size_t largest) {
  Card c;
  c.other = other;
  c.room = {.bytes = other >= capacity ? 0 : capacity - other, .each = each, .whole = whole, .largest = largest};
  give_ahead(c, experts, apart);
  c.fits = c.fits && other <= capacity;
  return cards.emplace_back(std::move(c));
}

bool all_held(const Budget& b) {
  for (const Budget::Card& c : b.cards) {
    if (c.room.bytes == 0 && (c.room.each != 0 || b.experts == 0)) return false;
    for (const uint8_t first : b.first)
      if (held(c.room, b.experts, first) != b.experts) return false;
  }
  return true;
}

Tier fill(const Budget& b, uint32_t card, const std::vector<uint32_t>* counts, const std::string& forced) {
  const uint32_t layers = b.layers(), experts = b.experts;
  const Room& room = b.cards.at(card).room;
  Tier t;
  t.layers = layers;
  t.experts = experts;
  if (b.apart) t.ahead = b.cards.at(card).ahead;
  t.vram.assign(size_t(layers) * experts, 0);
  t.away = b.cards.at(card).away;
  if (counts && counts->size() < size_t(layers) * experts)
    throw std::invalid_argument("the routing profile has fewer than " + std::to_string(layers) + " x " +
                                std::to_string(experts) + " counts");
  // A layer's experts by descending profile count (ties to the lower id), or by id without a profile.
  const auto ranked = [&](uint32_t l) {
    std::vector<uint32_t> o(experts);
    for (uint32_t e = 0; e < experts; ++e) o[e] = e;
    if (counts) {
      const uint32_t* c = counts->data() + size_t(l) * experts;
      std::stable_sort(o.begin(), o.end(), [&](uint32_t x, uint32_t y) { return c[x] > c[y]; });
    }
    return o;
  };
  const auto take = [&](uint32_t l, const std::vector<uint32_t>& order, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) t.vram[size_t(l) * experts + order[i]] = 1;
  };
  if (forced.empty()) {
    t.rank.reserve(size_t(layers) * experts);
    for (uint32_t l = 0; l < layers; ++l) {
      const std::vector<uint32_t> o = ranked(l);
      take(l, o, held(room, experts, b.first[l]));
      t.rank.insert(t.rank.end(), o.begin(), o.end());
    }
    t.source = counts ? "the routing profile's most-routed experts, the same count a layer"
                      : "id order (no routing profile in or beside the snapshot)";
  } else if (forced == "all" || forced == "none") {
    std::fill(t.vram.begin(), t.vram.end(), uint8_t(forced == "all"));
  } else if (forced == "adversarial") {
    for (uint32_t l = 0; l < layers; ++l) {
      std::vector<uint32_t> o = ranked(l);
      std::reverse(o.begin(), o.end());
      take(l, o, held(room, experts, b.first[l]));
    }
  } else if (forced.starts_with("random:")) {
    const size_t c = forced.find(':', 7);
    double f = -1;
    uint64_t seed = 0;
    try {
      f = std::stod(forced.substr(7, c - 7));
      seed = c == std::string::npos ? 0 : std::stoull(forced.substr(c + 1));
    } catch (const std::exception&) {
    }
    if (c == std::string::npos || !(f >= 0.0 && f <= 1.0))
      throw std::invalid_argument("the experts' placement '" + forced + "': random:<fraction 0..1>:<seed>");
    for (uint32_t l = 0; l < layers; ++l) {
      std::vector<uint32_t> o(experts);
      for (uint32_t e = 0; e < experts; ++e) o[e] = e;
      std::mt19937_64 rng(seed * 1000003ull + l);
      for (uint32_t i = experts - 1; i > 0; --i) std::swap(o[i], o[uint32_t(rng() % (i + 1))]);
      take(l, o, uint32_t(std::lround(f * experts)));
    }
  } else {
    throw std::invalid_argument("the experts' placement '" + forced +
                                "': all, none, random:<fraction>:<seed> or adversarial");
  }
  for (uint32_t l = 0; l < t.away.size(); ++l)
    if (t.away[l]) std::fill_n(t.vram.begin() + size_t(l) * experts, experts, uint8_t(1));
  if (!forced.empty()) t.source = "'" + forced + "' (a test placement)";
  return t;
}

uint32_t most_segments(const Budget& b, std::span<const size_t> segment, uint32_t want, uint32_t least) {
  uint32_t n = want, few = std::min(want, least);   // few: with experts leaving a card that holds them all
  const size_t E = b.experts;
  for (size_t r = 0; r < b.cards.size(); ++r) {
    if (segment[r] == 0) return 0;
    const Budget::Card& c = b.cards[r];
    const size_t room = c.room.bytes + c.ahead;   // before the read ahead's memory
    // every expert resident at this budget: the segments only take what is left over
    const bool all = c.ahead == 0 && c.room.bytes >= E * c.room.each;
    const size_t streamed = kAheadBuffers * E * c.room.largest, floor = all ? E * c.room.each : streamed;
    n = uint32_t(std::min<uint64_t>(n, room > floor ? (room - floor) / segment[r] : 0));
    few = uint32_t(std::min<uint64_t>(few, room > streamed ? (room - streamed) / segment[r] : 0));
  }
  return std::max(n, few);
}

Budget with_segments(Budget b, std::span<const size_t> segment, uint32_t n) {
  if (n == 0) return b;
  for (size_t r = 0; r < b.cards.size(); ++r) {
    Budget::Card& c = b.cards[r];
    c.segments = size_t(n) * segment[r];
    c.room.bytes += c.ahead - c.segments;
    give_ahead(c, b.experts, b.apart);
  }
  return b;
}

double token_ms(size_t other, size_t routed, double h, bool cpu) {
  const double R = double(routed), host = kHostGbps + (cpu ? kCpuGbps : 0.0);
  return ((double(other) + h * R) / kVramGbps + (1.0 - h) * R / host) / 1e6;
}

}  // namespace mqb::experts
