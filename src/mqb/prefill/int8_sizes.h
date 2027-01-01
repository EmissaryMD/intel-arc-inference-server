#pragma once
// The scratch of the int8 prompt pass (int8.h, Int8State) as arithmetic, for a plan made before anything is allocated.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/linear/kernels.h"

namespace mqb::prefill {

// A row's K inputs in whole blocks of the rotation.
inline uint32_t int8_padded_k(uint32_t K) { return (K + 1023) / 1024 * 1024; }
// Every slab of an int4 weight's columns, one behind the other: turned to int8 over whole blocks of inputs, or bf16 with the last slab
// in whole tiles of 256 columns.
inline size_t slabs_bytes(bool int8, uint32_t K, uint32_t N) {
  return int8 ? size_t(int8_padded_k(K)) * N : size_t(K) * ((N + 255) / 256 * 256) * 2;
}

// The buffers Int8State makes for its `max_k`: the rows as int8 [chunk_cap][max_k] with a scale each, and a slab of a
// rotated weight.
struct Int8ScratchSizes {
  size_t xq, xs, w8;
  size_t total() const { return xq + xs + w8; }
};
inline Int8ScratchSizes int8_scratch_sizes(uint32_t max_k, uint32_t chunk_cap) {
  if (chunk_cap != 2048 && chunk_cap != 4096 && chunk_cap != 8192 && chunk_cap != 16384)
    throw std::invalid_argument("int8_scratch_sizes: chunk cap " + std::to_string(chunk_cap) +
                                " is not 2048, 4096, 8192 or 16384");
  Int8ScratchSizes s{};
  s.xq = size_t{chunk_cap} * max_k;                             // int8 [chunk_cap][max_k]
  s.xs = size_t{chunk_cap} * 4;                                 // fp32 [chunk_cap]
  s.w8 = size_t{max_k / 4} * kernels::linear::kPfSlabWidth * 4;         // u32 [max_k / 4][1024]
  return s;
}
// The rows the state is made for where a chunk has at most `rows`.
inline uint32_t int8_chunk_cap(uint32_t rows) { return std::max(2048u, std::bit_ceil(rows)); }
// All an Int8State holds for these weights and chunks (int8_state): the scratch, a scale and its inverse for each column, the rotation of
// each width as fp32 signs and as bits. Without the fp32 rows of int8_f32_rows_bytes. 0: nothing of theirs is multiplied in int8.
struct Int8Weights {
  uint32_t K, N, count;
};
inline size_t int8_state_bytes(bool int8, std::span<const Int8Weights> weights, uint32_t rows) {
  uint32_t max_k = 0;
  size_t b = 0;
  std::vector<uint32_t> widths;
  for (const Int8Weights& w : weights) {
    if (!int8 || w.count == 0) continue;
    const uint32_t Kq = int8_padded_k(w.K);
    max_k = std::max(max_k, Kq);
    b += size_t(w.count) * w.N * 2 * 4;
    if (std::ranges::contains(widths, Kq)) continue;
    widths.push_back(Kq);
    b += size_t(Kq) * 4 + size_t(Kq / 32) * 4;
  }
  return max_k == 0 ? 0 : b + int8_scratch_sizes(max_k, int8_chunk_cap(rows)).total();
}

}  // namespace mqb::prefill
