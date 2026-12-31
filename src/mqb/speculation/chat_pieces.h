#pragma once
// Where a chat's rows lie on card r of N and in the image (mqb/mnemosyne/mqb_copier.h), for models whose cards each
// hold a share of every row, and whose K/V rows lie on the pool's pages or in a ring a request.
//
// The image is one card's layout whatever the number of cards: a row is the cards' shares side by side in rank order,
// so a chat saved on one card is taken up on two and the other way round. A card names its own share's pieces.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

#include "mqb/engine/seat.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/mnemosyne/mqb_copier.h"

namespace mqb::speculation {

// A tensor of this card: rows of `row_bytes`, its share of a row, from `base` on, which lies `offset` bytes into its
// allocation (CopyPiece::dev_end counts from the allocation's start).
struct CardRows {
  // What of a row the card holds: its share, side by side with the other cards' in the image; its share, the cards'
  // lying behind each other in the image a page at a time (each card's part of a page is then one run of bytes); the
  // row whole, on every card alike (saved from the first, restored to all); or whole on this card alone.
  enum class Holds : uint8_t { Share, PageShare, Whole, Alone };
  uint8_t* base = nullptr;
  size_t row_bytes = 0;
  size_t offset = 0;
  Holds holds = Holds::Share;
  uint32_t positions = 1;   // the positions a row stands for
  // A row that needs the id behind its last position (a drafting layer's): the call that begins there writes it, one row
  // before its own. The image's part for positions [b, e) is then what the calls up to e have written since b, the rows one
  // before: it hangs on the ids before e alone, whether the text ended there or went on.
  bool behind = false;
  // Rows whose 32-bit words lie turned: `turned` positions share a tile, word after word of all of them (1: they do not).
  // Such a tensor is whole on its card.
  uint32_t turned = 1;
};
// A tensor another card holds has no `base` here: it keeps its place in the image.

// A tensor a layer, all in one allocation: the first layer's rows, and the bytes from one layer's to the next one's.
struct LayerRows {
  CardRows first;
  uint32_t layers = 1;
  size_t apart = 0;
};
// The tensors of a chat's image in order: one group behind the other, the members of a group (alike in their layers) a
// layer at a time. One without bytes a row (the scales of rows that have none) is left out.
inline std::vector<CardRows> layer_tensors(std::initializer_list<std::vector<LayerRows>> groups) {
  std::vector<CardRows> out;
  for (const std::vector<LayerRows>& group : groups)
    for (uint32_t l = 0; !group.empty() && l < group.front().layers; ++l)
      for (const LayerRows& t : group) {
        if (t.first.row_bytes == 0) continue;
        CardRows& rows = out.emplace_back(t.first);
        rows.offset += l * t.apart;
        if (rows.base) rows.base += l * t.apart;
      }
  return out;
}

// Positions [p, p + n) of one tile of such rows, at `at` of the image: a whole tile as it lies, of a part of one the words
// that are its positions'.
inline mqb::mnemosyne::CopyPiece turned_piece(const mqb::engine::Seat& s, const CardRows& t, size_t p, size_t n, size_t at) {
  const size_t in = p % t.turned, tile = p - in, words = t.row_bytes / 4;
  if (in == 0 && n % t.turned == 0) return {.card = s.rank, .dev = t.base + p * t.row_bytes, .at = at, .row_bytes = n * t.row_bytes};
  return {.card = s.rank,
          .dev = t.base + tile * t.row_bytes + in * 4,
          .at = at,
          .row_bytes = n * 4,
          .count = words,
          .dev_pitch = size_t(t.turned) * 4,
          .dev_end = t.offset + (tile + t.turned) * t.row_bytes};
}

// `n` rows of `t` from row `row` on, at row `at_row` of a tensor of the image that starts at byte `at`.
inline mqb::mnemosyne::CopyPiece share_piece(const mqb::engine::Seat& s, const CardRows& t, size_t row, size_t n, size_t at, size_t at_row) {
  return {.card = s.rank,
          .dev = t.base + row * t.row_bytes,
          .at = at + (at_row * s.cards + s.rank) * t.row_bytes,
          .row_bytes = t.row_bytes,
          .count = n,
          .host_pitch = s.cards * t.row_bytes,
          .dev_end = t.offset + (row + n) * t.row_bytes};
}

// The newest `keep` rows before position `pos` of request `request`'s rings: `rings` in image order, each `ring` rows a
// request, position p in row p % ring. A load zeroes the rest of each ring. The image's rows before position 0, where
// `pos` < `keep`, are neither written by a save nor read by a load: their bytes are whatever the host's memory held.
inline void ring_pieces(const mqb::engine::Seat& s, std::span<const CardRows> rings, uint32_t request, uint32_t ring,
                        uint32_t keep, uint32_t pos, bool load, std::vector<mqb::mnemosyne::CopyPiece>& out) {
  const uint32_t have = std::min(pos, keep), from = (pos - have) % ring;
  const uint32_t first = std::min(have, ring - from), second = have - first;   // up to the ring's end, and wrapped
  size_t at = 0;
  for (const CardRows& t : rings) {
    const size_t row0 = size_t(request) * ring;
    const auto zero = [&](uint32_t a, uint32_t b) {
      if (load && a < b)
        out.push_back({.card = s.rank, .dev = t.base + (row0 + a) * t.row_bytes, .row_bytes = (b - a) * t.row_bytes,
                       .zero = true});
    };
    if (first) out.push_back(share_piece(s, t, row0 + from, first, at, keep - have));
    if (second) out.push_back(share_piece(s, t, row0, second, at, keep - have + first));
    zero(second, from);   // before the window's start, behind its wrapped rows
    zero(second ? ring : from + first, ring);
    at += size_t(keep) * s.cards * t.row_bytes;
  }
}

// Bytes [at, at + bytes) of an image that lies in host memory every card reads: this card's equal part of the copies.
inline void image_piece(const mqb::engine::Seat& s, const uint8_t* image, size_t at, size_t bytes, std::vector<mqb::mnemosyne::CopyPiece>& out) {
  const auto cut = [&](size_t card) { return card == s.cards ? bytes : (bytes * card / s.cards) & ~size_t(63); };
  const size_t a = cut(s.rank), b = cut(s.rank + 1);
  if (a < b) out.push_back({.card = s.rank, .dev = const_cast<uint8_t*>(image) + at + a, .at = at + a, .row_bytes = b - a});
}

// The rows an image of `n` positions has of `t`; it begins at a row's first position.
inline uint32_t image_rows(const CardRows& t, uint32_t n) { return t.behind ? (n + t.positions - 1) / t.positions : n / t.positions; }

// The rows of positions [begin, end): `tensors` in image order, each a row a position of the pool's pages (or a row
// CardRows::positions of them, whole ones: `begin` stands at such a row). `pages`: the request's pages. Pages next to
// each other in the pool are one piece. `load`: a restore's. `front`: with the rows before `begin` of tensors that lie one
// behind (CardRows::behind); false: a restore whose card has them. Before position 0 there are none: zeros in the image.
inline void kv_pieces(const mqb::engine::Seat& s, std::span<const CardRows> tensors, uint32_t begin, uint32_t end,
                      std::span<const uint32_t> pages, bool load, std::vector<mqb::mnemosyne::CopyPiece>& out, bool front = true) {
  using Holds = CardRows::Holds;
  if (begin >= end) return;
  size_t at = 0;
  for (const CardRows& t : tensors) {
    const uint32_t each = mnemosyne::kKvPage / t.positions, last = (end - t.behind) / t.positions;   // rows
    const bool paged = t.holds == Holds::PageShare && s.cards > 1;
    const bool here = t.base && (t.holds != Holds::Whole || load || s.rank == 0);
    contract_assert(!(paged && t.behind));
    uint32_t first = begin / t.positions, before = 0;   // before: the image's rows in front of row `first`
    if (t.behind && begin != 0 && front) --first;
    else if (t.behind) before = 1;
    if (here && !load && t.behind && begin == 0)
      out.push_back({.card = s.rank, .at = at + (t.holds == Holds::Share ? s.rank * t.row_bytes : 0), .row_bytes = t.row_bytes, .zero = true});
    for (uint32_t r = first; here && r < last;) {
      const uint32_t page = pages[r / each];
      uint32_t to = std::min(last, (r / each + 1) * each);
      while (!paged && to < last && pages[to / each] == pages[to / each - 1] + 1) to = std::min(last, to + each);
      const size_t row = size_t(page) * each + r % each, n = to - r, in = before + r - first;
      if (t.turned > 1) {   // up to a tile's end, whole tiles, the start of one
        const size_t whole = row % t.turned == 0 && n >= t.turned ? n / t.turned * t.turned : std::min<size_t>(n, t.turned - row % t.turned);
        to = r + uint32_t(whole);
        out.push_back(turned_piece(s, t, row, whole, at + in * t.row_bytes));
      } else if (t.holds == Holds::Share)
        out.push_back(share_piece(s, t, row, n, at, in));
      else   // one run of bytes
        out.push_back({.card = s.rank,
                       .dev = t.base + row * t.row_bytes,
                       .at = at + (in * (paged ? s.cards : 1) + (paged ? s.rank * n : 0)) * t.row_bytes,
                       .row_bytes = n * t.row_bytes});
      r = to;
    }
    at += size_t(image_rows(t, end - begin)) * t.row_bytes * (t.holds == Holds::Share || t.holds == Holds::PageShare ? s.cards : 1);
  }
}

// The bytes of `n` positions in that image.
inline size_t kv_bytes(const mqb::engine::Seat& s, std::span<const CardRows> tensors, uint32_t n) {
  using Holds = CardRows::Holds;
  size_t bytes = 0;
  for (const CardRows& t : tensors)
    bytes += size_t(image_rows(t, n)) * t.row_bytes * (t.holds == Holds::Share || t.holds == Holds::PageShare ? s.cards : 1);
  return bytes;
}

// Rows [0, rows) of page `page` in every tensor, the card's share alone, in whole 32-bit words: what lies behind an odd
// count belongs to a row that is not written yet.
inline void page_pieces(const mqb::engine::Seat& s, std::span<const CardRows> tensors, uint32_t page, uint32_t rows,
                        std::vector<mqb::mnemosyne::CopyPiece>& out) {
  size_t at = 0;
  for (const CardRows& t : tensors) {
    if (!t.base || rows == 0) continue;
    const uint32_t each = std::max(t.positions, t.turned);   // a tile goes whole
    const size_t n = (rows + each - 1) / each * (each / t.positions), bytes = (n * t.row_bytes + 3) / 4 * 4;
    out.push_back({.card = s.rank, .dev = t.base + size_t(page) * (mnemosyne::kKvPage / t.positions) * t.row_bytes, .at = at,
                   .row_bytes = bytes});
    at += bytes;
  }
}

}  // namespace mqb::speculation
