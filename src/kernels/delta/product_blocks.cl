// delta/product_blocks.cl - product.cl's delta net over a prompt's rows, C tokens at a time: what a block's tokens do to each
// other is worked out first, for all blocks side by side; then each run's blocks go through its state one behind the other.
// H heads of a [VD][KD] state each, fp32; a token is UPS key-value updates, a block B = UPS x C of them. Update j is token
// j / UPS's, its key j % UPS.
//
//   delta_product_blocks(...)   grid (H, blocks): T, what an update's error becomes behind the updates before it, and F, what
//                               the updates put on each token's query
//   delta_product_walk(...)     grid (4 H, runs): the blocks of each run through 16 value rows of a head's state
//
// `blocks`: u32 [blocks][4]: the first row, how many (1 to C), the request, the run; a run's follow each other. `runs`: u32
// [runs][4]: the first row, how many, the request, whether to write the state. `spans`: u32 [runs][2]: the first block of a run,
// how many. `mixed`, `g`: product.cl's, a row's q | keys | values and its decay and betas. `made`: fp32 [blocks][H][(B + C) x B]:
// T [B][B], then F [C][B]; every word that no update has is 0.
//
// With d a token's decay, over a block's tokens and updates, i and j:
//   P(i, j) = d_i P(i - 1, j), P(j, j) = 1                 products: a decay may be 0
//   A(i, j) = beta_i (k_i . k_j) P(t(i), t(j))             j < i
//   T = (I + A)^-1                                         forward substitution
//   F(t, j) = (q_t . k_j) KD^-1/2 P(t, t(j))               j up to token t's last update
//   b(j) = beta_j (v_j - D_t(j) (k_j . S))                 D: the decays up to a token, L: those behind it
//   e = T b;  out(t) = (q_t . S) KD^-1/2 D_t + F e;  S = S D_last + sum of k_j (L_t(j) e(j))
//
// Every sum is one chain in rising order. The products of 16 terms a step are the matrix engine's, whose operands are bf16:
// keys and queries are; an fp32 one goes in as three words of 8 bits each, a chain a word, c1 + (c2 + c3): no bit is lost.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF   // a sum of products is written as fma where it is one
#include "bf16.h"
#define SG 16
#define B (UPS * C)
#define ROW_N (KD + UPS * (KD + VD))
#define MADE ((B + C) * B)
#define M 8                          // the rows of a matrix product, and the tokens or updates a sub-group takes at once
#define STEPS (KD / 16)              // of a product over the keys
#define TO_Q 0.08838834764831845f    // 128^-0.5
#if KD != 128 || VD != 64 || UPS != 3 || C != 16
#error "delta/product_blocks.cl: keys of 128, values of 64, three updates, blocks of 16 tokens"
#endif

// Row `i` of a block's vectors of KD values: the keys of its B updates, then its C queries; `n` tokens are there, and one behind
// them reads the last one's.
inline __global const ushort* vector_at(__global const ushort* head, uint i, uint n) {
  const uint token = i < B ? i / UPS : i - B, u = i < B ? 1 + i % UPS : 0;
  return head + (size_t)min(token, n - 1) * H * ROW_N + u * KD;
}
// Rows [i, i + M) of them as the left side of STEPS steps: lane l holds column 16 step + l.
inline void left_rows(short8* a, __global const ushort* head, uint i, uint n) {
  ushort row[M][STEPS];
#pragma unroll
  for (uint r = 0; r < M; ++r) vstore8(intel_sub_group_block_read_us8(vector_at(head, i + r, n)), 0, row[r]);
#pragma unroll
  for (uint s = 0; s < STEPS; ++s)
    a[s] = as_short8((ushort8)(row[0][s], row[1][s], row[2][s], row[3][s], row[4][s], row[5][s], row[6][s], row[7][s]));
}
inline float8 step16(short8 a, int8 b, float8 acc) { return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc); }

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG * (B + C) / M, 1, 1)))
__kernel void delta_product_blocks(__global const uint* restrict blocks, __global const ushort* restrict mixed,
                                   __global const float* restrict g, __global float* restrict made) {
  __local float a[B * B];
  const uint h = get_group_id(0), at = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint row0 = blocks[at * 4], n = blocks[at * 4 + 1];
  __global const ushort* const head = mixed + ((size_t)row0 * H + h) * ROW_N;
  __global const float* const gate = g + ((size_t)row0 * H + h) * 4;
  __global float* const t_out = made + ((size_t)at * H + h) * MADE;
  __global float* const f_out = t_out + B * B;

  // a sub-group: M rows of A or of F, a lane a column
  const uint i0 = sg * M;
  short8 left[STEPS];
  left_rows(left, head, i0, n);
  for (uint j0 = 0; j0 < B; j0 += SG) {
    const uint j = j0 + lane, tj = j / UPS;
    __global const uint* const key = (__global const uint*)vector_at(head, j, n);
    float8 acc = 0.f;
#pragma unroll
    for (uint s = 0; s < STEPS; ++s) acc = step16(left[s], as_int8(vload8(s, key)), acc);
    float p[C];   // P(., t(j))
#pragma unroll
    for (uint t = 0; t < C; ++t) p[t] = t < tj || t >= n ? 0.f : t == tj ? 1.f : p[t - 1] * gate[(size_t)t * H * 4];
    float v[M];
    vstore8(acc, 0, v);
#pragma unroll
    for (uint r = 0; r < M; ++r) {
      const uint i = i0 + r;
      if (i < B)
        a[i * B + j] = j < i && i < UPS * n ? (gate[(size_t)(i / UPS) * H * 4 + 1 + i % UPS] * v[r]) * p[i / UPS] : 0.f;
      else
        f_out[(i - B) * B + j] = i - B < n && j < UPS * (i - B + 1) ? (v[r] * TO_Q) * p[i - B] : 0.f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // a lane: a column of T; the terms in front of its diagonal are 0
  if (sg < B / SG) {
    const uint c = sg * SG + lane;
    float t[B];
    for (uint r = 0; r < B; ++r) {
      float acc = 0.f;
      for (uint l = 0; l < r; ++l) acc = fma(-a[r * B + l], t[l], acc);
      t[r] = r >= UPS * n || r < c ? 0.f : r == c ? 1.f : acc;
      t_out[r * B + c] = t[r];
    }
  }
}

// ---- the state -----------------------------------------------------------------------------------------------------
#define VALUES 16   // the value rows of a work-group, a lane each
#define KEYS 8      // the keys of a sub-group

// `state`: fp32 [requests][H][VD][KD] of the layer. `out`: bf16 [rows][H][VD]; null: nobody reads the rows.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG * KD / KEYS, 1, 1)))
__kernel void delta_product_walk(__global const uint* restrict runs, __global const uint* restrict spans,
                                 __global const uint* restrict blocks, __global const ushort* restrict mixed,
                                 __global const float* restrict g, __global const float* restrict made,
                                 __global float* restrict state, __global ushort* restrict out) {
  // S and the errors as bf16 words, two that follow each other in one, as the matrix engine takes them
  __local uint words[3][KD / 2][VALUES], x[3][B / 2][VALUES];
  __local float b[B][VALUES], e[B][VALUES], asked[C][VALUES];
  const uint h = get_group_id(0) / (VD / VALUES), run = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (runs[run * 4 + 1] == 0) return;
  const uint value = get_group_id(0) % (VD / VALUES) * VALUES + lane;
  __global float* const from = state + (((size_t)runs[run * 4 + 2] * H + h) * VD + value) * KD + sg * KEYS;
  float8 s = vload8(0, from);   // this lane's value over the sub-group's keys

  const uint first = spans[run * 2], last = first + spans[run * 2 + 1];
  for (uint at = first; at < last; ++at) {
    const uint row0 = blocks[at * 4], n = blocks[at * 4 + 1];
    __global const ushort* const head = mixed + ((size_t)row0 * H + h) * ROW_N;
    __global const float* const gate = g + ((size_t)row0 * H + h) * 4;
    __global const float* const t_in = made + ((size_t)at * H + h) * MADE;
    __global const float* const f_in = t_in + B * B;
    float before[C], behind[C];   // D and L
#pragma unroll
    for (uint t = 0; t < C; ++t) before[t] = t >= n ? 0.f : t == 0 ? gate[0] : before[t - 1] * gate[(size_t)t * H * 4];
#pragma unroll
    for (uint t = C; t-- > 0;) behind[t] = t >= n ? 0.f : t == n - 1 ? 1.f : behind[t + 1] * gate[(size_t)(t + 1) * H * 4];

    {
      float v[KEYS];
      vstore8(s, 0, v);
#pragma unroll
      for (uint i = 0; i < KEYS; ++i) {
        const uint k = sg * KEYS + i;
        const ushort w1 = rne_bf16(v[i]);
        const float rest = v[i] - bf16f(w1);
        const ushort w2 = rne_bf16(rest);
        ((__local ushort*)&words[0][k / 2][lane])[k % 2] = w1;
        ((__local ushort*)&words[1][k / 2][lane])[k % 2] = w2;
        ((__local ushort*)&words[2][k / 2][lane])[k % 2] = rne_bf16(rest - bf16f(w2));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // what the state in front of the block answers to its keys and queries, M of them a sub-group
    if (sg < (B + C) / M) {
      const uint i0 = sg * M;
      short8 left[STEPS];
      left_rows(left, head, i0, n);
      float8 sum[3];
#pragma unroll
      for (uint w = 0; w < 3; ++w) {
        sum[w] = 0.f;
#pragma unroll
        for (uint step = 0; step < STEPS; ++step) {
          uint right[8];
#pragma unroll
          for (uint p = 0; p < 8; ++p) right[p] = words[w][step * 8 + p][lane];
          sum[w] = step16(left[step], as_int8(vload8(0, right)), sum[w]);
        }
      }
      float v[M];
      vstore8(sum[0] + (sum[1] + sum[2]), 0, v);
#pragma unroll
      for (uint r = 0; r < M; ++r) {
        const uint i = i0 + r;
        if (i >= B) {
          asked[i - B][lane] = v[r];
        } else {
          const uint t = min(i / UPS, n - 1), u = i % UPS;
          const float to = bf16f(head[(size_t)t * H * ROW_N + (1 + UPS) * KD + u * VD + value]);
          b[i][lane] = gate[(size_t)t * H * 4 + 1 + u] * (to - before[t] * v[r]);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // the updates' errors, each behind the ones before it
    for (uint j = sg; j < B; j += KD / KEYS) {
      float acc = 0.f;
      if (j < UPS * n)
        for (uint l = 0; l <= j; ++l) acc = fma(t_in[j * B + l], b[l][lane], acc);
      e[j][lane] = acc;
      const float v = behind[j / UPS] * acc;
      const ushort w1 = rne_bf16(v);
      const float rest = v - bf16f(w1);
      const ushort w2 = rne_bf16(rest);
      ((__local ushort*)&x[0][j / 2][lane])[j % 2] = w1;
      ((__local ushort*)&x[1][j / 2][lane])[j % 2] = w2;
      ((__local ushort*)&x[2][j / 2][lane])[j % 2] = rne_bf16(rest - bf16f(w2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (out != 0 && sg < n) {   // a token a sub-group
      float acc = (asked[sg][lane] * TO_Q) * before[sg];
      for (uint j = 0; j < UPS * (sg + 1); ++j) acc = fma(f_in[sg * B + j], e[j][lane], acc);
      out[((size_t)(row0 + sg) * H + h) * VD + value] = rne_bf16(acc);
    }
    float8 sum[3] = {s * before[n - 1], 0.f, 0.f};
#pragma unroll
    for (uint step = 0; step < B / 16; ++step) {
      const uint j = step * 16 + lane;
      const short8 left = j < UPS * n ? as_short8(vload8(0, vector_at(head, j, n) + sg * KEYS)) : (short8)0;
#pragma unroll
      for (uint w = 0; w < 3; ++w) {
        uint right[8];
#pragma unroll
        for (uint p = 0; p < 8; ++p) right[p] = x[w][step * 8 + p][lane];
        sum[w] = step16(left, as_int8(vload8(0, right)), sum[w]);
      }
    }
    s = sum[0] + (sum[1] + sum[2]);
  }
  if (runs[run * 4 + 3] != 0) vstore8(s, 0, from);
}
