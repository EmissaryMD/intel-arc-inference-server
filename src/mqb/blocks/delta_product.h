#pragma once
// A gated delta net whose token is several key-value updates of a head's state (kernels/delta/product.cl), for any rows of any
// requests: a step's, a draft tree's and a prompt chunk's take the same launches, but that a prompt's rows may go through the
// state in blocks (kernels/delta/product_blocks.cl). The products around it are the linear layer's.
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch.h"

namespace mqb::blocks {

struct DeltaProduct {
  uint32_t heads = 0, keys = 0, values = 0, updates = 0;   // on this card; a key's width, a value's, a token's updates

  uint32_t channels() const { return heads * (keys + updates * (keys + values)); }   // of the convolution
  uint32_t outputs() const { return channels() + heads * values; }                   // q || keys || values || gate
  uint32_t gates() const { return heads * (1 + updates); }                           // decay || beta
  uint32_t out() const { return heads * values; }
  // Bytes: a request's state and the three rows its next one reads; a row's convolution input, its keys and values, its gates.
  size_t state_bytes() const { return size_t(heads) * values * keys * 4; }
  size_t kept_bytes() const { return size_t(3) * channels() * 2; }
  size_t raw_row() const { return size_t(channels()) * 2; }
  size_t mixed_row() const { return size_t(heads) * (keys + updates * (keys + values)) * 2; }
  size_t gate_row() const { return size_t(heads) * 16; }

  // The rows' own memory, which what a request keeps of them is made from.
  struct Rows {
    void *raw = nullptr, *mixed = nullptr, *gates = nullptr;
  };
  struct Memory {
    void *state = nullptr, *kept = nullptr;   // [requests] each
  };

  // The rows' queries, keys, values and gates. `words`: mqb::blocks::RowWords a row.
  template <class Kernel, class Launch>
  void rows(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* y, const void* gates, const void* weights,
            const Memory& m, const Rows& r) const {
    run(kernel, launch, at("delta_product_rows", keys, heads, n), words, y, gates, weights, m.kept, r.raw, r.mixed, r.gates);
  }
  // Up to `n` runs of rows through their requests' states: `runs` u32 [n][4]: the first row, how many, the request, whether the
  // state is written. `path`: null, or the rows of each run that are taken. `out`: null where nobody reads the rows.
  template <class Kernel, class Launch>
  void walk(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* runs, const void* path, const Memory& m,
            const Rows& r, void* out) const {
    const Scan s = scan();
    run(kernel, launch, Binding{s.binary, "delta_product_scan", kLanes * (s.values / kSubGroupValues), heads * (values / s.values), n},
        words, runs, path, r.mixed, r.gates, m.state, out);
  }
  // A prompt chunk's rows in blocks of up to `tokens`: `table`, mqb::blocks::BlockWords a block, and `made`, room for made_bytes()
  // that is free again behind the chunk's last walk.
  struct Blocks {
    uint32_t tokens = 0, n = 0;
    const void* table = nullptr;
    void* made = nullptr;
  };
  size_t made_bytes(size_t blocks, uint32_t tokens) const {
    const size_t block = size_t(updates) * tokens;
    return blocks * heads * (block + tokens) * block * 4;
  }
  std::string blocks_binary(uint32_t tokens) const { return named("delta_product_blocks") + "_C" + std::to_string(tokens); }
  // What the tokens of every block do to each other, behind rows(). It reads no state: once a chunk.
  template <class Kernel, class Launch>
  void prepare(Kernel&& kernel, Launch&& launch, const Blocks& b, const Rows& r) const {
    run(kernel, launch, Binding{blocks_binary(b.tokens), "delta_product_blocks", 0, heads, b.n}, b.table, r.mixed, r.gates, b.made);
  }
  // walk() over the blocks of `n` runs. `spans`: mqb::blocks::BlockSpan a run.
  template <class Kernel, class Launch>
  void walk_blocks(Kernel&& kernel, Launch&& launch, uint32_t n, const void* runs, const void* spans, const Blocks& b, const Memory& m,
                   const Rows& r, void* out) const {
    run(kernel, launch, Binding{blocks_binary(b.tokens), "delta_product_walk", 0, heads * (values / kBlockValues), n}, runs, spans, b.table,
        r.mixed, r.gates, b.made, m.state, out);
  }
  // The three rows each run's request reads next, behind walk().
  template <class Kernel, class Launch>
  void keep(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* runs, const void* path, const Memory& m,
            const Rows& r) const {
    run(kernel, launch, at("delta_product_tail", 256, (channels() + 255) / 256, n), words, runs, path, r.raw, m.kept);
  }
  // The gate and the norm: bf16 [n][out()].
  template <class Kernel, class Launch>
  void gate(Kernel&& kernel, Launch&& launch, uint32_t n, const void* walked, const void* y, const void* weights, void* to) const {
    run(kernel, launch, at("delta_product_out", values, heads, n), walked, y, weights, to);
  }

  // Runs of rows whose requests' states no other run of the turn touches: `runs` as walk() takes them, `tails` as keep() does, `spans`
  // where the rows go through in blocks.
  struct Turn {
    uint32_t n = 0;
    const void *runs = nullptr, *tails = nullptr, *spans = nullptr;
  };
  // The rows of a step or of a prompt chunk: the products' `y` and `gates` into rows, turn by turn through the states, and their gate
  // into `to`. `blocks.n` 0: one row after the other. `behind(turn)`: what a caller records once a turn's states are written.
  template <class Kernel, class Launch, class Behind>
  void pass(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* y, const void* gates, const void* weights,
            const Memory& m, const Rows& r, std::span<const Turn> turns, const Blocks& blocks, void* walked, void* to, Behind&& behind) const {
    rows(kernel, launch, n, words, y, gates, weights, m, r);
    if (blocks.n != 0) prepare(kernel, launch, blocks, r);
    for (uint32_t i = 0; i < turns.size(); ++i) {
      const Turn& t = turns[i];
      if (blocks.n != 0) walk_blocks(kernel, launch, t.n, t.runs, t.spans, blocks, m, r, walked);
      else walk(kernel, launch, t.n, words, t.runs, nullptr, m, r, walked);
      keep(kernel, launch, t.n, words, t.tails, nullptr, m, r);
      behind(i);
    }
    gate(kernel, launch, n, walked, y, weights, to);
  }
  // The rows that are taken of a step whose states were left as they were.
  template <class Kernel, class Launch>
  void take(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* runs, const void* path, const Memory& m,
            const Rows& r) const {
    walk(kernel, launch, n, words, runs, path, m, r, nullptr);
    keep(kernel, launch, n, words, runs, path, m, r);
  }

 private:
  static constexpr uint32_t kLanes = 16, kSubGroupValues = 4;   // a sub-group's lanes, and the value rows of the state it walks
  static constexpr uint32_t kBlockValues = 16;                  // a work-group's value rows in blocks

  std::string binary() const { return named("delta_product"); }
  std::string named(const char* what) const {
    return std::string(what) + "_H" + std::to_string(heads) + "_KD" + std::to_string(keys) + "_VD" + std::to_string(values) + "_U" +
           std::to_string(updates);
  }
  Binding at(const char* entry, uint32_t lanes, uint32_t x, uint32_t y) const { return {binary(), entry, lanes, x, y}; }

  // The walk's binary and the value rows of a head that a work-group of it takes. A row of the state reads its own value and
  // the head's keys and gates, no other row: a head may be cut between rows, every bit the same, so that a few heads reach
  // every core. A binary that cuts says the rows in its name, `_R<rows>`, and a build holds one at most; without it a
  // work-group takes the whole head.
  struct Scan {
    std::string binary{};
    uint32_t values = 0;
  };
  Scan scan() const {
    const std::string whole = binary();
    for (uint32_t rows = values / 2; rows >= kSubGroupValues; rows /= 2)
      if (std::string cut = whole + "_R" + std::to_string(rows); KernelSet::built(cut)) return {std::move(cut), rows};
    return {whole, values};
  }
};

}  // namespace mqb::blocks
