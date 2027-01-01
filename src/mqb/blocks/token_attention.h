#pragma once
// Attention over the best 2,048 positions a row's own index scores, a key a position (kernels/sparse_attention/tokens.cl), for
// any rows of any requests over the pool's pages. The products around it are the linear layer's.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch.h"
#include "mqb/mnemosyne/pool_rows.h"

namespace mqb::blocks {

struct TokenAttention {
  static constexpr uint32_t kHeads = 16, kDim = 256, kIndexHeads = 4, kIndexDim = 128, kTop = 2048;
  static constexpr uint32_t kProducts = (kHeads + 2) * kDim;   // q || k || v
  static constexpr uint32_t kKeyProducts = 144;                // the key || the head weights || unread
  static constexpr uint32_t kGroup = 16;                       // the rows of one request that are scored at once: a run (row_lists.h)
  static constexpr uint32_t kSlice = 4096;                     // the positions scores are laid out in steps of
  static constexpr size_t kListRow = (kTop + 16) * 4, kHistRow = 3 * 2048 * 4;
  bool bf16 = false;   // K and V are kept as bf16 rows, else as E4M3 with a scale for 128

  // A position's bytes in the pool: K and V, their scales.
  size_t kv_row() const { return size_t(2) * kDim * (bf16 ? 2 : 1); }
  size_t scales_row() const { return bf16 ? 0 : 4; }
  struct Cache {
    void *kv = nullptr, *kv_scales = nullptr, *keys = nullptr, *key_scales = nullptr;
  };
  // What a position leaves in the pool. The keys lie in tiles of sixteen positions (kernels/sparse_attention/tokens.cl).
  std::vector<mnemosyne::PoolTensor> pool_tensors() const {
    using mnemosyne::RowOf;
    constexpr auto kAlone = mnemosyne::PoolTensor::Holds::Alone;
    return {{.is = RowOf::K, .row_bytes = kv_row(), .holds = kAlone}, {.is = RowOf::KScales, .row_bytes = scales_row(), .holds = kAlone},
            {.is = RowOf::Keys, .row_bytes = kIndexDim, .turned = 16, .holds = kAlone}, {.is = RowOf::KeyScales, .row_bytes = 1, .holds = kAlone}};
  }
  static Cache cache(const mnemosyne::PoolRows::Layer& l) {
    using mnemosyne::RowOf;
    return {l[RowOf::K], l[RowOf::KScales], l[RowOf::Keys], l[RowOf::KeyScales]};
  }
  // What the rows ask: bf16 [rows][16][256], bf16 [rows][4][128], fp32 [rows][4].
  struct Asked {
    void *q = nullptr, *index_q = nullptr, *index_w = nullptr;
  };
  // For a turn of rows: scores fp32 [turn][stride], histograms and counts, and every row's list.
  struct Room {
    void *scores = nullptr, *hist = nullptr, *counts = nullptr, *lists = nullptr;
    void* tops = nullptr;   // u32 [turn][stride / 8], the largest of each eight scores; null: the choice reads every score
  };
  // Memory that is free while a chunk's positions are chosen: the scores lie in the larger of two.
  struct Memory {
    void* ptr = nullptr;
    size_t bytes = 0;
  };
  static Memory larger(const Memory& a, const Memory& b) { return a.bytes < b.bytes ? b : a; }
  // The rows whose positions are chosen at once, a turn: as many as `bytes` have scores of `stride` positions for, in whole
  // groups, and `most` at the most. A row's bits do not depend on it. Less than a group where the bytes hold no more.
  static uint32_t turn_rows(size_t bytes, uint32_t stride, uint32_t most, bool tops = false) {
    const uint32_t rows = uint32_t(std::min<size_t>(bytes / (size_t(stride) * 4 + (tops ? tops_row(stride) : 0)), most));
    return rows < kGroup ? rows : rows - rows % kGroup;
  }
  // A chunk of `rows` rows in turns of `turn`, each with its groups for choose(). `runs`: each request's rows of the chunk,
  // {first row, rows}, in their order.
  struct Turn {
    uint32_t row0 = 0, rows = 0;
    std::vector<std::array<uint32_t, 2>> groups{};   // {row, rows}, the row counted from the turn's first one
  };
  static std::vector<Turn> turns(std::span<const std::array<uint32_t, 2>> runs, uint32_t rows, uint32_t turn)
    pre(turn != 0) {
    std::vector<Turn> out;
    for (uint32_t row0 = 0; row0 < rows; row0 += turn) {
      Turn& t = out.emplace_back(Turn{.row0 = row0, .rows = std::min(turn, rows - row0)});
      for (const auto& [from, n] : runs)
        for (uint32_t r = std::max(row0, from), end = std::min(row0 + t.rows, from + n); r < end; r += kGroup)
          t.groups.push_back({r - row0, std::min(kGroup, end - r)});
    }
    return out;
  }
  static size_t counts_row(uint32_t stride) { return size_t(stride / kSlice) * 8; }
  static size_t tops_row(uint32_t stride) { return size_t(stride / 8) * 4; }
  // Where a turn's lie, behind its scores.
  static void* tops(void* scores, uint32_t rows, uint32_t stride) { return static_cast<float*>(scores) + size_t(rows) * stride; }
  // Whether the build can choose by the largest of each eight positions: the same lists, from an eighth of the scores and the
  // blocks that are left. A work-group takes a whole row there, so few rows leave most of a card idle.
  bool by_tops(KernelSet& kernels) const { return kernels.has(binary(), "sparse_attention_tokens_pick"); }
  // The bytes `rows` rows read and write in choose() and read(), which see `seen` positions together: of each its key, a
  // scale and its score, written once and read five times; of the chosen ones K and V.
  uint64_t touched(uint64_t rows, uint64_t seen) const {
    return seen * (kIndexDim + 1 + 6 * 4) + std::min(seen, rows * kTop) * (kv_row() + scales_row());
  }

  // `y`, `kw`, `iq`: the products' fp32 rows; iq null: the rows ask nothing, `to` is empty.
  template <class Kernel, class Launch>
  void store(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* words, const void* pages, const void* y, const void* kw,
             const void* iq, const void* key_norm, const Cache& c, const Asked& to) const {
    run(kernel, launch, at("sparse_attention_tokens_store", 1, rows), words, pages, y, kw, iq, key_norm, c.kv, c.kv_scales, c.keys, c.key_scales, to.q,
        to.index_q, to.index_w);
  }
  // `rows` rows from the turn's first one on (every pointer there): `groups` u32 [n][2], up to kGroup rows of one request each,
  // counted from it. `stride`: the positions a row of scores has room for.
  template <class Kernel, class Launch>
  void choose(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* words, const void* pages, const void* groups, uint32_t n,
              const Asked& a, const Cache& c, const Room& r, uint32_t stride) const {
    if (r.tops) {
      run(kernel, launch, at("sparse_attention_tokens_score_tops", stride / 256, n), words, pages, groups, a.index_q, a.index_w, c.keys,
          c.key_scales, r.scores, stride, r.hist, r.tops);
      return run(kernel, launch, at("sparse_attention_tokens_pick", 1, rows), words, r.scores, stride, r.tops, r.lists);
    }
    run(kernel, launch, at("sparse_attention_tokens_score", stride / 256, n), words, pages, groups, a.index_q, a.index_w, c.keys, c.key_scales,
        r.scores, stride, r.hist);
    const Slices s = slices(rows, stride);
    const auto over = [&](const char* entry) { return Binding{s.binary, entry, 256, s.n, rows}; };
    for (uint32_t pass = 0; pass < 3; ++pass)
      run(kernel, launch, over("sparse_attention_tokens_hist"), words, r.scores, stride, r.hist, pass);
    run(kernel, launch, over("sparse_attention_tokens_count"), words, r.scores, stride, r.hist, r.counts);
    run(kernel, launch, over("sparse_attention_tokens_list"), words, r.scores, stride, r.hist, r.counts, r.lists);
  }
  // Whether work-groups that take `positions` of a row each put the whole card to work on `rows` rows: 64 of them do. A step's
  // rows, up to a group, keep the short slices at every depth.
  static constexpr bool fills(uint32_t rows, uint32_t stride, uint32_t positions) {
    return rows > kGroup && uint64_t(rows) * ((stride + positions - 1) / positions) >= 64;
  }
  // `out`: bf16 [rows][16 x 256], rounded to E4M3 for 32 columns.
  template <class Kernel, class Launch>
  void read(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* words, const void* pages, const void* q, const void* lists,
            const Cache& c, void* out) const {
    run(kernel, launch, Binding{binary(), "sparse_attention_tokens_read", 0, 1, rows}, words, pages, q, lists, c.kv, c.kv_scales, out);
  }
  // The kept paths of up to `n` runs of draft rows, moved to positions that follow each other.
  template <class Kernel, class Launch>
  void keep(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* pages, const void* runs, const void* path,
            const Cache& c) const {
    run(kernel, launch, at("sparse_attention_tokens_keep", 1, n), words, pages, runs, path, c.kv, c.kv_scales, c.keys, c.key_scales);
  }

 private:
  std::string binary() const { return bf16 ? "sparse_attention_tokens_bf16" : "sparse_attention_tokens_fp8"; }
  Binding at(const char* entry, uint32_t x, uint32_t y) const { return {binary(), entry, 256, x, y}; }

  // The choice's binary and the work-groups a row's positions are cut into: the same lists at any cut. A binary whose
  // work-groups take more than kSlice positions says them in its name, `_S<positions>`, and a build holds one at most; it is
  // launched where it fills the card. The counts are laid out by it, u32 [rows][n][2].
  static constexpr uint32_t kLongest = 1u << 20;
  struct Slices {
    std::string binary{};
    uint32_t n = 0;
  };
  Slices slices(uint32_t rows, uint32_t stride) const {
    const std::string own = binary();
    for (uint32_t positions = 2 * kSlice; positions <= kLongest && fills(rows, stride, positions); positions *= 2)
      if (std::string wide = own + "_S" + std::to_string(positions); KernelSet::built(wide))
        return {std::move(wide), (stride + positions - 1) / positions};
    return {own, stride / kSlice};
  }
};

}  // namespace mqb::blocks
