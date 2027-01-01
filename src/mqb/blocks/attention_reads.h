#pragma once
// Which way an attention reads its keys, once for every model (the launches: mqb/blocks/attention.h). A model's settings say from which
// lengths and row counts on another way is faster (model/settings.h: key_spans, read_launches, read_groups), the model what its kernels
// do: whether a row read in spans rounds as in one walk, and what they are built for. Decided here:
//   a chunk   one walk over all keys, in how many launches, or spans of the keys side by side and their fold
//   a step    the work-groups a block of keys, and what stands behind a launch's own arguments
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

#include "model/settings.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/attention.h"

namespace mqb::blocks {

// How a model's kernels cut a chunk's keys into spans.
struct SpanCut {
  // The keys of a span, whatever the chunk: a row folds the same spans in every chunk and in the walk, so its bits are one. 0: the spans
  // are cut from the chunk's own rows and depth, at least two and at most `most`, as many as fill the card's `groups` work-groups with
  // a work-group a row and kv head. A row then rounds by its chunk.
  uint32_t keys = 0;
  uint32_t most = 16, groups = 512;
  static constexpr uint32_t kTile = 64;   // the keys a kernel takes at once

  bool alike() const { return keys != 0; }
  // Of a chunk of `rows` rows whose last one sees `depth` keys.
  uint32_t of(uint32_t rows, uint32_t depth, uint32_t kv_heads) const {
    if (keys != 0) return keys;
    const uint32_t want = std::clamp(groups / kv_heads / std::max(rows, 1u), 2u, most);
    return round_up((depth + want - 1) / want, kTile);
  }
  static uint32_t count(uint32_t depth, uint32_t keys) { return (depth + keys - 1) / keys; }
};

// The reads of a prompt pass's chunks on so many cards.
struct PromptReads {
  const model::KeySpans* spans = nullptr;         // null: every chunk walks
  const model::ReadLaunches* launches = nullptr;  // null: a walk is one launch
  SpanCut cut{};

  static PromptReads of(const model::Settings& s, uint32_t cards, SpanCut cut) {
    const auto at = [&](const auto& by) { return by ? by->find(cards) : nullptr; };
    return {at(s.prompt.key_spans), at(s.prompt.read_launches), cut};
  }

  // The keys of a span for a chunk of `rows` rows from position `pos` on; 0: it walks. `approximates`: the pass may round a row by its
  // chunk.
  uint32_t span(uint32_t pos, uint32_t rows, uint32_t kv_heads, bool approximates) const {
    if (!spans || rows > spans->rows || pos + (spans->with_own ? rows : 0) < spans->from) return 0;
    return cut.alike() || approximates ? cut.of(rows, pos + rows, kv_heads) : 0;
  }
  // Whether a chunk that reads in spans reads an int8 cache as it lies.
  bool as_they_lie(uint32_t rows) const { return spans && rows <= spans->int8_rows; }

  // What a walk reads: the entries of the settings that hold for it.
  struct Walk {
    bool pages = false, int8 = false, int8_scores = false;   // the cache in pages, its rows int8, the scores
    bool wave = false;                                       // the build holds the binary for launches of one wave
    uint32_t chunk = 0;                                      // the chunk's rows
  };
  struct Launch {
    uint32_t rows = 0;
    bool wave = false;
  };
  // The next launch of a chunk with `left` rows still to go, the first of them at `pos`.
  Launch launch(const Walk& w, uint32_t pos, uint32_t left) const {
    Launch out{left};
    if (!launches) return out;
    for (const model::ReadLaunch& l : launches->launches)
      if (pos >= l.from && w.chunk >= l.chunk && l.pages == w.pages && l.int8_scores == w.int8_scores && (w.int8 || !l.int8_only) &&
          (w.wave || !l.wave))
        out = {std::min(l.rows, left), l.wave};
    return out;
  }
  // The launches of a whole chunk.
  uint32_t count(const Walk& w, uint32_t pos) const {
    uint32_t n = 0;
    for (uint32_t r = 0; r < w.chunk; r += launch(w, pos + r, w.chunk - r).rows) ++n;
    return n;
  }
};

// What a step's launches over a cache take behind their own arguments, and what that adds to a binary's name.
struct StepBehind {
  const void* table = nullptr;   // the rows of several requests, a table of them
  const void* pages = nullptr;   // the cache's table of pages
  const void* trees = nullptr;   // the rows of draft trees
  const char* tree_form = "";

  void out(ArgList& a) const {
    for (const void* const p : {table, pages, trees})
      if (p) a.ptr(p);
  }
  ArgList args() const {
    ArgList a;
    out(a);
    return a;
  }
  // `v` as its build over this cache and these rows is named; a table of rows is another kernel, which the caller names.
  std::string form(const std::string& v) const { return (pages ? kernels::kv_paged(v) : v) + (trees ? tree_form : ""); }
};

// The work-groups a block of keys of a step's read over `rows` rows.
inline uint32_t read_groups(const model::Settings& s, uint32_t cards, uint32_t rows) {
  const model::ReadGroups* const g = s.read_groups ? s.read_groups->find(cards) : nullptr;
  return g ? g->at(rows) : 1;
}

}  // namespace mqb::blocks
