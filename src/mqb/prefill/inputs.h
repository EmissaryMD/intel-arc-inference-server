#pragma once
// What the chunks of a prompt call read from the host: their ids, and the rows of files (pictures, sound) that stand in
// place of the embedding's. One host memory a copy, which every card reads.
//
// The ids of a call lie behind each other. The files' rows are large and most chunks have none: a chunk's are staged right
// before its first commands, into memory the chunks take in turn, twice as many as are in flight, so that a chunk's has
// been read when another takes it.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "l0/context.h"
#include "mqb/media_tower/media.h"
#include "mqb/prefill/call_memory.h"
#include "mqb/prefill/cut.h"

namespace mqb::prefill {

class Inputs {
 public:
  // `width`: a row's values, `value_bytes` each (Room::file_value_bytes: 2 bf16, as the files' rows come, or 4 fp32).
  Inputs(l0::Context& ctx, uint32_t lanes, uint32_t width, uint32_t value_bytes)
      : ctx_(ctx), width_(width), value_bytes_(value_bytes), staged_(2 * size_t(lanes)), files_(staged_.size()) {}

  // A call, no list of the copy's prompts running: every chunk is told where its ids lie (Chunk::ids).
  void begin(Plan& plan, std::span<const Run> runs) {
    size_t rows = 0;
    for (const Chunk& c : plan.chunks) rows += c.rows;
    uint32_t* to = ids_.take<uint32_t>(ctx_, rows);
    const std::vector<uint32_t> from = starts(plan);
    for (Chunk& c : plan.chunks) {
      c.ids = to;
      chunk_ids(c, runs, from, to);
      to += c.rows;
    }
  }

  // Before chunk `at` of the plan has its first commands: its files' rows (Chunk::files). `placed(request)`: the files a
  // request was given, or null.
  template <class F>
  void chunk(Chunk& c, uint32_t at, F&& placed) {
    std::vector<FileRows>& files = files_[at % files_.size()];
    files.clear();
    const auto each = [&](auto&& f) {
      for (const Part& p : c.parts)
        media_tower::rows_in(placed(p.request), p.pos, p.rows, width_, [&](uint32_t first, uint32_t rows, std::span<const uint16_t> values) {
          f(p.row0 + first, rows, values);
        });
    };
    size_t values = 0;
    each([&](uint32_t, uint32_t, std::span<const uint16_t> v) { values += v.size(); });
    if (values != 0) {
      auto* to = staged_[at % staged_.size()].template take<std::byte>(ctx_, values * value_bytes_);
      each([&](uint32_t row, uint32_t rows, std::span<const uint16_t> v) {
        files.push_back({row, rows, to});
        if (value_bytes_ == 2) std::memcpy(to, v.data(), v.size_bytes());
        else   // bf16 to fp32 is a shift: the same values
          for (size_t i = 0; i < v.size(); ++i) reinterpret_cast<uint32_t*>(to)[i] = uint32_t(v[i]) << 16;
        to += v.size() * value_bytes_;
      });
    }
    c.files = files;
  }

 private:
  l0::Context& ctx_;
  const uint32_t width_, value_bytes_;
  HostStage ids_;
  std::vector<HostStage> staged_;              // [2 x lanes]
  std::vector<std::vector<FileRows>> files_;   // [2 x lanes]
};

// The files' rows among the chunk's rows [lo, hi) over the embedding's, on any list that copies: the chunk's row 0 lies at
// `x`, `row_bytes` a row.
template <class List>
void files_over(List& list, const Chunk& c, void* x, size_t row_bytes, uint32_t lo = 0, uint32_t hi = UINT32_MAX) {
  for (const FileRows& f : c.files) {
    const uint32_t a = std::max(f.row, lo), b = std::min(f.row + f.rows, hi);
    if (a < b)
      list.copy(static_cast<std::byte*>(x) + a * row_bytes, static_cast<const std::byte*>(f.values) + (a - f.row) * row_bytes,
                (b - a) * row_bytes);
  }
}

}  // namespace mqb::prefill
