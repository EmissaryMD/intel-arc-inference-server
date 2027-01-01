#pragma once
// Weights in a second form, which a model does without where a card has no room for them (the prompt pass's unpacked copies): a
// model states their bytes in the order they are worth it, and which of them a card takes follows from the memory left over.
// Host arithmetic.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mqb::serve {

struct SecondForms {
  std::vector<size_t> bytes{};   // the first one is worth the most
  bool in_turn = false;          // the first without room ends it; else a later one that fits is taken
};

struct Place {
  enum class In : uint32_t { None, Own, Segments };
  In in = In::None;
  size_t bytes = 0, at = 0;   // at: its offset in the segments
};
// Each one's place: in `own` bytes, or of what does not fit there, back to back in the `lent` bytes of the K/V pool's segments, which
// hold it until requests need their pages.
inline std::vector<Place> places(const SecondForms& forms, size_t own, size_t lent = 0) {
  std::vector<Place> out;
  size_t at = 0;
  bool ended = false;
  for (const size_t bytes : forms.bytes) {
    Place& p = out.emplace_back(Place{.bytes = bytes});
    if (ended) continue;
    if (bytes <= own) {
      p.in = Place::In::Own;
      own -= bytes;
    } else if (bytes <= lent - at) {
      p.in = Place::In::Segments;
      p.at = at;
      at += bytes;
    } else {
      ended = forms.in_turn;
    }
  }
  return out;
}

// The segments of `seg` pages that a pool of `pages` cuts out of `spare` bytes a card, to grow to `most` pages: 0 where its
// pages are no whole segments.
inline uint32_t segments_of(uint32_t pages, uint32_t most, uint32_t seg, size_t seg_bytes, size_t spare) {
  if (most <= pages || pages % seg != 0) return 0;
  return uint32_t(std::min<size_t>((most - pages) / seg, spare / seg_bytes));
}

}  // namespace mqb::serve
