// attention/step_window_halves.cl - Inkling 2 Mini's decode attention over the whole context on the matrix unit: q and the
// weights P as two bf16 halves each, so that a row's fp32 sums lose next to nothing, and every block, tile and sum of a row
// cut by the row's own position, so that its bits are the same in every list.
//
//   attention_rows_halves(ctrl, attn_q, kv_k, kv_v, [k_scale, v_scale,] attn_part, relative_q, relative_table, rows, pages
//                         [, tree])                          grid (runs, KV_HEADS, 32), WG 96: 6 sub-groups of 16
//     attn_q         fp32 [M][Q_HEADS][128]    (KV8: the rotated q)
//     kv_k, kv_v     the page pool, bf16 (KV8: int8, with the fp16 scales k_scale, v_scale [rows][KV_HEADS]) [rows][KV_HEADS][128]
//     attn_part      fp32 [Q_HEADS][32][M][130]   {m, l, O[128]} a block, what attention_step_window_reduce reads
//     relative_q     fp32 [M][Q_HEADS][16]; relative_table fp32 [16][1024]
//     rows           the row table, BROW_* words a row; pages: every request's page table
//     tree           TREE: 32 bytes a row (mqb::draft_tree::TreeRow): its depth, its place among the request's rows, and from
//                    byte 16 on the places of its ancestors
//
// A run is up to 8 rows of one request that follow each other in the list; work-group x takes the x-th run, one kv head's
// three q heads and one block. A row whose BROW_FAR word is 0 is read by attention/step_window.cl, not here.
//
// A row at position p sees the keys 0 .. p. Its blocks are attention/step_window.cl's: s = v2_ppw(p + 1) keys each. A block is
// walked in tiles of 64 keys from its start, in order; {m, l, O} start at {-INF, 0, 0}. Of a tile:
//   dot   the matrix unit's sums over the 128 dims, 16 at a time: q's high half, then its low one (KV8: times the key's scale)
//   sc    fma(dot, 1 / sqrt(128), the relative bias); -INF for a key the row does not see
//   m     the largest sc so far; corr = exp(old m - m), and exactly 1 where it stands
//   P     exp(sc - m) (KV8: for O times the value's scale), as two halves for O
//   l     fma(l, corr, sum P): the four key atoms a lane in order, then the lanes in pairs
//   O     O * corr, then the matrix unit's sums over the 64 keys, 16 at a time: P's high half, then its low one
// A key the row does not see adds +0 to l and O and leaves m, so neither the tiles a longer row of the run adds nor the keys
// the others see change a word of it.
//
// Two sub-groups a q head: sub-group f of it scores the key atoms 2 f, 2 f + 1 (lane = key) and sums the dims 64 f .. + 63 of
// O (lane = dim); the maxima and P cross through local memory.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef KV8
#define KV8 0
#endif
#ifndef TREE
#define TREE 0
#endif
#if !defined(M) || !defined(TGT) || !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(KV_PAGED) || !defined(CTRL_NACT)
#error "attention_rows_halves: M, TGT, Q_HEADS, KV_HEADS, KV_PAGED and CTRL_NACT must be defined"
#endif
#if Q_HEADS != 3 * KV_HEADS || KV_PAGED % 64 != 0 || !defined(BROW_FAR)
#error "attention_rows_halves: three q heads a kv head, a page of whole tiles, the row table's BROW_* words"
#endif

#include "bf16.h"

#define HD 128
#define SG 16
#define GQA 3
#define RUN 8                       /* the matrix unit's rows */
#define PART (HD + 2)
#define REL_KEYS 1024
#define REL_DIM 16
#define SSCALE 0.08838834764831845f /* 1 / sqrt(128) */
#define EACH_ROW(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

#if KV8
#define KV_T char
#define KV_BYTES 1
inline uint widen(char a, char b) {   // two codes as bf16 words, exact
  return (uint)rne_bf16((float)a) | (uint)rne_bf16((float)b) << 16;
}
#else
#define KV_T ushort
#define KV_BYTES 2
#endif
#define ROW_BYTES (KV_HEADS * HD * KV_BYTES)

inline uint v2_ppw(uint len) {
  uint p = (len + TGT - 1) / TGT;
  p = (p + 63u) & ~63u;
  return max(64u, p);
}
inline uint cache_row(__global const uint* restrict pages, uint x) { return pages[x / KV_PAGED] * KV_PAGED + x % KV_PAGED; }

// Two dim atoms of K, 32 c .. + 31, for 16 keys, a key a lane: word z of atom a holds its dims 2 z and 2 z + 1.
// `at`: the first key's cache row, the 16 lying behind one another up to `height`.
inline void keys_block(__global const KV_T* restrict k, uint c, uint at, int height, __private int8* out) {
#if KV8
  uint w[8];
  intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)k, ROW_BYTES, height, ROW_BYTES,
                                                      (int2)((int)(8u * c), (int)at), w);
  uint8 lo, hi;
#define WIDEN(z, half, a, b)                                      \
  {                                                               \
    const char4 v = as_char4(w[z]);                               \
    half.s##a = widen(v.s0, v.s1), half.s##b = widen(v.s2, v.s3); \
  }
  WIDEN(0, lo, 0, 1) WIDEN(1, lo, 2, 3) WIDEN(2, lo, 4, 5) WIDEN(3, lo, 6, 7)
  WIDEN(4, hi, 0, 1) WIDEN(5, hi, 2, 3) WIDEN(6, hi, 4, 5) WIDEN(7, hi, 6, 7)
#undef WIDEN
  out[0] = as_int8(lo), out[1] = as_int8(hi);
#else
  for (uint a = 0; a < 2u; ++a) {
    uint w[8];
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)k, ROW_BYTES, height, ROW_BYTES,
                                                        (int2)((int)(16u * c + 8u * a), (int)at), w);
    out[a] = as_int8(vload8(0, w));
  }
#endif
}

// Two key atoms of V, 32 keys behind one another from cache row `at`, for 16 dims from `dim` on, a dim a lane: word z of atom b
// holds its keys 2 z and 2 z + 1.
inline void values_block(__global const KV_T* restrict v, uint dim, uint at, int height, __private int8* out) {
#if KV8
  uint w[8];
  intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void*)v, ROW_BYTES, height, ROW_BYTES, (int2)((int)dim, (int)at), w);
  uint8 lo, hi;
#define WIDEN(z, half, a, b)                                      \
  {                                                               \
    const char4 c = as_char4(w[z]);                               \
    half.s##a = widen(c.s0, c.s1), half.s##b = widen(c.s2, c.s3); \
  }
  WIDEN(0, lo, 0, 1) WIDEN(1, lo, 2, 3) WIDEN(2, lo, 4, 5) WIDEN(3, lo, 6, 7)
  WIDEN(4, hi, 0, 1) WIDEN(5, hi, 2, 3) WIDEN(6, hi, 4, 5) WIDEN(7, hi, 6, 7)
#undef WIDEN
  out[0] = as_int8(lo), out[1] = as_int8(hi);
#else
  for (uint b = 0; b < 2u; ++b) {
    uint w[8];
    intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void*)v, ROW_BYTES, height, ROW_BYTES,
                                                         (int2)((int)dim, (int)(at + 16u * b)), w);
    out[b] = as_int8(vload8(0, w));
  }
#endif
}

#if TREE
// The cache row of a tree row's key x: below the request's first row where a chain has it, from there on its ancestor's place.
inline uint path_row(__global const uint* restrict pages, __global const uchar* restrict node, uint anchor, uint p, uint x) {
  x = min(x, p);
  return cache_row(pages, x < anchor ? x : anchor + node[16u + x - anchor]);
}
// keys_block and values_block for keys at any cache rows.
inline void keys_path(__global const KV_T* restrict k, uint c, uint row, __private int8* out) {
  __global const KV_T* restrict at = k + (size_t)row * KV_HEADS * HD + 32u * c;
  uint w[16];
  for (uint z = 0; z < 16u; ++z)
#if KV8
    w[z] = widen(at[2u * z], at[2u * z + 1u]);
#else
    w[z] = (uint)at[2u * z] | (uint)at[2u * z + 1u] << 16;
#endif
  out[0] = as_int8(vload8(0, w)), out[1] = as_int8(vload8(1, w));
}
inline void values_path(__global const KV_T* restrict v, __global const uint* restrict pages, __global const uchar* restrict node,
                        uint anchor, uint p, uint x, uint dim, __private int8* out) {
  uint w[16];
  for (uint z = 0; z < 16u; ++z) {
    const KV_T a = v[(size_t)path_row(pages, node, anchor, p, x + 2u * z) * KV_HEADS * HD + dim];
    const KV_T b = v[(size_t)path_row(pages, node, anchor, p, x + 2u * z + 1u) * KV_HEADS * HD + dim];
#if KV8
    w[z] = widen(a, b);
#else
    w[z] = (uint)a | (uint)b << 16;
#endif
  }
  out[0] = as_int8(vload8(0, w)), out[1] = as_int8(vload8(1, w));
}
#endif

__attribute__((reqd_work_group_size(6 * SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attention_rows_halves(__global const uint* restrict ctrl, __global const float* restrict attn_q,
                                    __global const KV_T* restrict kv_k, __global const KV_T* restrict kv_v,
#if KV8
                                    __global const ushort* restrict k_scale, __global const ushort* restrict v_scale,
#endif
                                    __global float* restrict attn_part, __global const float* restrict relative_q,
                                    __global const float* restrict relative_table, __global const uint* restrict rows,
                                    __global const uint* restrict pages
#if TREE
                                    , __global const uchar* restrict tree
#endif
                                    ) {
  const uint j = get_group_id(1), blk = get_group_id(2);
  const uint sg = get_sub_group_id(), hl = sg / 2u, f = sg % 2u, lane = get_sub_group_local_id();
  const uint h = j * GQA + hl;
  const uint n = min(ctrl[CTRL_NACT], (uint)M);

  // the work-group's run: list rows [m0, m0 + nr)
  uint m0 = 0, nr = 0;
  for (uint z = get_group_id(0);; --z) {
    m0 += nr;
    if (m0 >= n) return;
    const uint slot = rows[m0 * BROW_WORDS + BROW_SLOT];
    nr = 1;
    while (nr < RUN && m0 + nr < n && rows[(m0 + nr) * BROW_WORDS + BROW_SLOT] == slot) ++nr;
    if (z == 0) break;
  }
  if (rows[m0 * BROW_WORDS + BROW_FAR] == 0) return;
  pages += rows[m0 * BROW_WORDS + BROW_KVB] / KV_PAGED;
  uint pos[RUN], least = UINT_MAX, most = 0;
  for (uint r = 0; r < RUN; ++r) {
    pos[r] = rows[(m0 + min(r, nr - 1u)) * BROW_WORDS + BROW_POS];
    least = min(least, pos[r]), most = max(most, pos[r]);
  }
#if TREE
  const uint anchor = pos[0] - tree[m0 * 32u];
#endif
  kv_k += j * HD, kv_v += j * HD;

  // q's halves, a dim a lane, and the relative q, a relative dim a lane
  short8 qh[HD / SG], ql[HD / SG];
#pragma unroll
  for (uint a = 0; a < HD / SG; ++a) {
#define HALVES_OF_Q(r)                                                                                                        \
  {                                                                                                                           \
    const float v = r < nr ? as_float(intel_sub_group_block_read((__global const uint*)(attn_q +                              \
                                 ((size_t)(m0 + min((uint)r, nr - 1u)) * Q_HEADS + h) * HD + SG * a))) : 0.0f;                \
    const ushort hi = rne_bf16(v);                                                                                            \
    qh[a].s##r = as_short(hi), ql[a].s##r = as_short(rne_bf16(v - bf16f(hi)));                                                \
  }
    EACH_ROW(HALVES_OF_Q)
#undef HALVES_OF_Q
  }
  float8 rq;
#define RELATIVE_Q(r)                                                                                                         \
  rq.s##r = as_float(intel_sub_group_block_read(                                                                              \
      (__global const uint*)(relative_q + ((size_t)(m0 + min((uint)r, nr - 1u)) * Q_HEADS + h) * REL_DIM)));
  EACH_ROW(RELATIVE_Q)
#undef RELATIVE_Q

  __local float top[GQA][2][RUN];                // a tile's largest scores, a half each
  __local float weight[GQA][RUN][64];            // P
  __local ushort high[GQA][RUN][64], low[GQA][RUN][64];   // ... for O, its halves

  // the run's rows of one block length after the other: at most two
  const uint strides[2] = {v2_ppw(least + 1u), v2_ppw(most + 1u)};
  for (uint g = 0; g < (strides[0] == strides[1] ? 1u : 2u); ++g) {
    const uint s = strides[g], start = blk * s;
    uint end = 0;                                // behind the last key a row of this length sees
    bool of[RUN];
    for (uint r = 0; r < RUN; ++r) {
      of[r] = r < nr && v2_ppw(pos[r] + 1u) == s;
      if (of[r]) end = max(end, pos[r] + 1u);
    }
    if (start >= end) continue;
    float8 m = (float8)(-INFINITY), l = (float8)(0.0f), o[4];
    for (uint dd = 0; dd < 4u; ++dd) o[dd] = (float8)(0.0f);

    for (uint t0 = start; t0 < min(end, start + s); t0 += 64u) {
      const uint at = cache_row(pages, t0);                                     // a tile lies on one page
      const int height = (int)(at + min(most + 1u - t0, KV_PAGED - t0 % KV_PAGED));
      bool in[RUN];
#if TREE
      // the tiles that reach the tree are walked a row at a time, along the row's path
      const bool paths = t0 + 64u > anchor;
      for (uint one = 0; one < (paths ? nr : 1u); ++one) {
        __global const uchar* restrict node = tree + (m0 + one) * 32u;
        for (uint r = 0; r < RUN; ++r) in[r] = of[r] && (!paths || r == one);
#else
      {
        for (uint r = 0; r < RUN; ++r) in[r] = of[r];
#endif
        // the scores of this half's keys and the largest of them
        float8 sc[2], tmax = (float8)(-INFINITY);
#pragma unroll
        for (uint bb = 0; bb < 2u; ++bb) {
          const uint b16 = 16u * (2u * f + bb), x = t0 + b16 + lane;
#if TREE
          const uint row = paths ? path_row(pages, node, anchor, pos[one], x) : min(at + b16 + lane, (uint)height - 1u);
#elif KV8
          const uint row = min(at + b16 + lane, (uint)height - 1u);
#endif
          float8 dot = (float8)(0.0f);
#pragma unroll
          for (uint c = 0; c < 4u; ++c) {
            int8 k[2];
#if TREE
            if (paths) keys_path(kv_k, c, row, k);
            else
#endif
              keys_block(kv_k, c, at + b16, height, k);
#pragma unroll
            for (uint a = 0; a < 2u; ++a) {
              dot = intel_sub_group_bf16_bf16_matrix_mad_k16(qh[2u * c + a], k[a], dot);
              dot = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[2u * c + a], k[a], dot);
            }
          }
#if KV8
          dot *= vload_half((size_t)row * KV_HEADS + j, (__global const half*)k_scale);
#endif
          float8 bias = (float8)(0.0f);
          if ((int)least - (int)(t0 + 63u) < REL_KEYS) {   // uniform: some key of the tile is this near
#pragma unroll
            for (uint d = 0; d < REL_DIM; ++d) {
#define BIAS(r)                                                                                                               \
  bias.s##r = fma(sub_group_broadcast(rq.s##r, d),                                                                            \
                  relative_table[d * REL_KEYS + min(pos[r] - x, (uint)(REL_KEYS - 1))], bias.s##r);
              EACH_ROW(BIAS)
#undef BIAS
            }
          }
#define SCORE(r)                                                                                                              \
  sc[bb].s##r = in[r] && x <= pos[r] ? fma(dot.s##r, SSCALE, pos[r] - x < REL_KEYS ? bias.s##r : 0.0f) : -INFINITY;
          EACH_ROW(SCORE)
#undef SCORE
          tmax = fmax(tmax, sc[bb]);
        }
#define TOP(r)                                                                                                                \
  {                                                                                                                           \
    const float v = sub_group_reduce_max(tmax.s##r);                                                                          \
    if (lane == 0) top[hl][f][r] = v;                                                                                         \
  }
        EACH_ROW(TOP)
#undef TOP
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 safe, corr;
#define LARGEST(r)                                                                                                            \
  {                                                                                                                           \
    const float now = fmax(m.s##r, fmax(top[hl][0][r], top[hl][1][r]));                                                       \
    safe.s##r = now == -INFINITY ? 0.0f : now;                                                                                \
    corr.s##r = m.s##r == now ? 1.0f : exp(m.s##r - safe.s##r);                                                               \
    m.s##r = now;                                                                                                             \
  }
        EACH_ROW(LARGEST)
#undef LARGEST
#pragma unroll
        for (uint bb = 0; bb < 2u; ++bb) {
          const uint key = 16u * (2u * f + bb) + lane;
          const float8 p = exp(sc[bb] - safe);
#if KV8
#if TREE
          const uint row = paths ? path_row(pages, node, anchor, pos[one], t0 + key) : min(at + key, (uint)height - 1u);
#else
          const uint row = min(at + key, (uint)height - 1u);
#endif
          const float8 pv = p * vload_half((size_t)row * KV_HEADS + j, (__global const half*)v_scale);
#else
          const float8 pv = p;
#endif
#define WEIGHT(r)                                                                                                             \
  {                                                                                                                           \
    const ushort hi = rne_bf16(pv.s##r);                                                                                      \
    weight[hl][r][key] = p.s##r, high[hl][r][key] = hi, low[hl][r][key] = rne_bf16(pv.s##r - bf16f(hi));                      \
  }
          EACH_ROW(WEIGHT)
#undef WEIGHT
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#define SUM(r)                                                                                                                \
  {                                                                                                                           \
    __local const float* w = weight[hl][r] + lane;                                                                            \
    float u = ((w[0] + w[16]) + w[32]) + w[48];                                                                               \
    u += intel_sub_group_shuffle(u, (lane + 8u) % SG);                                                                        \
    u += intel_sub_group_shuffle(u, (lane + 4u) % SG);                                                                        \
    u += intel_sub_group_shuffle(u, (lane + 2u) % SG);                                                                        \
    u += intel_sub_group_shuffle(u, (lane + 1u) % SG);                                                                        \
    l.s##r = fma(l.s##r, corr.s##r, sub_group_broadcast(u, 0u));                                                              \
  }
        EACH_ROW(SUM)
#undef SUM
#pragma unroll
        for (uint dd = 0; dd < 4u; ++dd) o[dd] *= corr;
#pragma unroll
        for (uint b = 0; b < 4u; b += 2u) {
          short8 ph[2], pl[2];
#pragma unroll
          for (uint k = 0; k < 2u; ++k) {
            const uint key = 16u * (b + k) + lane;
#define OPERAND(r) ph[k].s##r = as_short(high[hl][r][key]), pl[k].s##r = as_short(low[hl][r][key]);
            EACH_ROW(OPERAND)
#undef OPERAND
          }
#pragma unroll
          for (uint dd = 0; dd < 4u; ++dd) {
            const uint dim = SG * (4u * f + dd);
            int8 v[2];
#if TREE
            if (paths) values_path(kv_v, pages, node, anchor, pos[one], t0 + 16u * b, dim + lane, v);
            else
#endif
              values_block(kv_v, dim, at + 16u * b, height, v);
#pragma unroll
            for (uint k = 0; k < 2u; ++k) {
              o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(ph[k], v[k], o[dd]);
              o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[k], v[k], o[dd]);
            }
          }
        }
        // the next tile's maxima are written once everybody has read this one's
      }
    }

#define STORE(r)                                                                                                              \
  if (of[r] && start <= pos[r]) {                                                                                             \
    __global float* restrict out = attn_part + (((size_t)h * TGT + blk) * M + m0 + r) * PART;                                 \
    if (f == 0 && lane == 0) out[0] = m.s##r, out[1] = l.s##r;                                                                \
    for (uint dd = 0; dd < 4u; ++dd) out[2u + SG * (4u * f + dd) + lane] = o[dd].s##r;                                        \
  }
    EACH_ROW(STORE)
#undef STORE
  }
}
