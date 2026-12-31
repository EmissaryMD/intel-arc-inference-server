// drafter/attn_context.cl - the block drafter's attention over a context of any length, for blocks of up to BR rows, and
// the store of a layer's context rows by position. Several requests' rows are blocks of the row table `seqs`, uint
// [M + 8 blocks]: a row's block (0xFFFFFFFF: none), then a block's first row, rows, position, K (drafter/prep.cl SEQS).
//
// The context lies in one of two ways, both bf16:
//   a ring    ring_k / ring_v [RING][NKV][HD]: position p in slot p % RING
//   by page   rows [pages x KV_PAGE][K, V][NKV][HD]: position p in row pages[p / KV_PAGE] x KV_PAGE + p % KV_PAGE,
//             `pages` the request's table (null: the layer has a ring)
//
//   drafter_attn_context     grid (NKV, TGT), one launch a block: what drafter/attn_rows.cl's drafter_attn_part leaves for its
//                 drafter_attn_reduce, part[q head][t][row] = (m, l, acc[HD]). Row r of a block at position p sees the context
//                 positions [max(0, p + r - (win - 1)), p), every one below p where `win` is 0. The positions are cut into
//                 tiles of PB, a multiple of PB each; group t of TGT takes its share of the tiles the block reads and walks
//                 them in turn: a tile's scores s = (q . k over ascending d) x scale, m' = max(m, max s), l and acc x
//                 exp(m - m'), then + exp(s - m') and + exp(s - m') v over ascending positions
//   drafter_context_store    grid (2 NKV, rows of the list), one launch a block: the block's kept rows, K under k_norm without RoPE
//                 and V, from the projection's row r (`kv`, fp32 [rows][2 KVN]) to position pos + (r - row0), by page
//   drafter_context_store_prompt  grid (2 NKV, rows): the same for row r of a prompt's at position pos0 + r
//
// A row's bits follow from its own query, its block's position and the context alone: neither its place in the list nor
// the rows beside it.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef BR
#define BR 16
#endif
#ifndef EPS
#define EPS 1e-06f
#endif
#define SG 16
#define G (NH / NKV)
#define P (G * BR)          // the pairs of a kv head: pair j is query head j / BR, the block's row j % BR
#define PART (HD + 2)
#define KVN (NKV * HD)
#define NONE 0xFFFFFFFFu
#define SQ(z, f) seqs[M + 8 * (z) + (f)]
#if HD != 128 || PB != HD || (KV_PAGE % PB) != 0 || (RING % PB) != 0 || P > HD || (P % 4) != 0
#error "attn_context: a lane a key and a channel, at most a lane a pair, and tiles that lie in one page"
#endif

inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }
inline ushort f2bf(float f) {
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;   // NaN
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
// drafter/attn_rows.cl's: the twin's attn_exp, bitwise
inline float df_exp(float x) {
  if (x != x) return x;
  if (x < -86.0f) return 0.0f;
  if (x > 88.0f) return INFINITY;
  const float n = rint(x * 1.44269504088896341f);
  const float r = (x - n * 0.693359375f) - n * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const float y = p * (r * r) + r + 1.0f;
  return y * as_float((uint)((int)n + 127) << 23);
}

__attribute__((reqd_work_group_size(HD, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void drafter_attn_context(__global const uint* restrict seqs, const uint z, __global const float* restrict q,
                                   __global const ushort* restrict ring_k, __global const ushort* restrict ring_v,
                                   __global const ushort* restrict rows, __global const uint* restrict pages,
                                   const uint win, const float scale, __global float* restrict part) {
  __local float qs[P * HD];
  __local float es[PB * P];
  __local float mx[(HD / SG) * P];
  __local float ms[P], fs[P];   // each pair's maximum so far, and what the sums before a tile are multiplied by
  const uint kvh = get_group_id(0), t = get_group_id(1), lid = get_local_id(0);
  const uint row0 = SQ(z, 0), live = min(SQ(z, 1), (uint)BR), p = SQ(z, 2);
  if (live == 0) return;   // no block of this pass
  const uint from = win != 0 && p + 1 > win ? p + 1 - win : 0;
  const uint first = from / PB, tiles = p == 0 ? 0 : (p - 1) / PB + 1 - first;
  const uint b0 = first + (uint)((ulong)tiles * t / TGT), b1 = first + (uint)((ulong)tiles * (t + 1) / TGT);

  for (uint e = lid; e < P * HD; e += HD) {
    const uint j = e / HD;
    qs[e] = q[((size_t)(row0 + min(j % BR, live - 1)) * NH + kvh * G + j / BR) * HD + lid];
  }
  if (lid < P) ms[lid] = -INFINITY;
  float l = 0.0f;       // lane j < P: pair j's
  float acc[P];         // channel `lid` of every pair's
#pragma unroll
  for (uint j = 0; j < P; ++j) acc[j] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint b = b0; b < b1; ++b) {
    // the tile's rows lie one behind the other; a position this block does not read is one that it does, weighed 0
    const uint pos = b * PB + lid, seen = clamp(pos, from, p - 1);
    const size_t base = pages != 0 ? (size_t)pages[b * PB / KV_PAGE] * KV_PAGE + b * PB % KV_PAGE : (size_t)(b * PB % RING);
    const size_t stride = pages != 0 ? 2 * KVN : KVN;
    __global const ushort* const keys = (pages != 0 ? rows : ring_k) + base * stride + kvh * HD;
    __global const ushort* const values = (pages != 0 ? rows + KVN : ring_v) + base * stride + kvh * HD + lid;
    __global const ushort* const k = keys + (size_t)(seen - b * PB) * stride;
    float a[P];
#pragma unroll
    for (uint j = 0; j < P; ++j) a[j] = 0.0f;
    for (uint d0 = 0; d0 < HD; d0 += 8) {
      const ushort8 kv = vload8(0, k + d0);
      const float k0 = bf16f(kv.s0), k1 = bf16f(kv.s1), k2 = bf16f(kv.s2), k3 = bf16f(kv.s3), k4 = bf16f(kv.s4),
                  k5 = bf16f(kv.s5), k6 = bf16f(kv.s6), k7 = bf16f(kv.s7);
      for (uint j = 0; j < P; ++j) {
        const float8 qv = vload8(0, qs + j * HD + d0);
        float x = a[j];
        x = x + qv.s0 * k0;
        x = x + qv.s1 * k1;
        x = x + qv.s2 * k2;
        x = x + qv.s3 * k3;
        x = x + qv.s4 * k4;
        x = x + qv.s5 * k5;
        x = x + qv.s6 * k6;
        x = x + qv.s7 * k7;
        a[j] = x;
      }
    }
    for (uint j = 0; j < P; ++j) {
      const uint r = j % BR;
      const bool sees = pos == seen && r < live && (win == 0 || (ulong)pos + win > (ulong)p + r);
      a[j] = sees ? a[j] * scale : -INFINITY;
      const float m = sub_group_reduce_max(a[j]);
      if (lid % SG == 0) mx[(lid / SG) * P + j] = m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < P) {
      const float was = ms[lid];
      float m = was;
      for (uint w = 0; w < HD / SG; ++w) m = fmax(m, mx[w * P + lid]);
      fs[lid] = was == -INFINITY ? 0.0f : df_exp(was - m);
      ms[lid] = m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j = 0; j < P; ++j) es[lid * P + j] = a[j] == -INFINITY ? 0.0f : df_exp(a[j] - ms[j]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < P) {
      l = l * fs[lid];
      for (uint u = 0; u < PB; ++u) l = l + es[u * P + lid];
    }
    for (uint j = 0; j < P; ++j) acc[j] = acc[j] * fs[j];
    for (uint u = 0; u < PB; ++u) {
      const uint at = clamp(b * PB + u, from, p - 1) - b * PB;
      const float v = bf16f(values[(size_t)at * stride]);
      for (uint j = 0; j < P; j += 4) {
        const float4 e = vload4(0, es + u * P + j);
        acc[j] = e.s0 != 0.0f ? acc[j] + e.s0 * v : acc[j];
        acc[j + 1] = e.s1 != 0.0f ? acc[j + 1] + e.s1 * v : acc[j + 1];
        acc[j + 2] = e.s2 != 0.0f ? acc[j + 2] + e.s2 * v : acc[j + 2];
        acc[j + 3] = e.s3 != 0.0f ? acc[j + 3] + e.s3 * v : acc[j + 3];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // the next tile writes mx, ms and es
  }

  for (uint j = 0; j < P; ++j) {
    const uint r = j % BR;
    if (r >= live) continue;   // another block's row, or none
    __global float* const o = part + (((size_t)(kvh * G + j / BR) * TGT + t) * M + row0 + r) * PART;
    o[2 + lid] = acc[j];
    if (lid == j) {
      o[0] = ms[j];
      o[1] = l;
    }
  }
}

// drafter/prep.cl's sum of HD lanes' values
inline float tree_sum(float v, __local float* red) {
  const uint lane = get_sub_group_local_id();
  red[get_local_id(0)] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float a[HD / SG];
  for (uint g = 0; g < HD / SG; ++g) a[g] = red[g * SG + lane];
  for (uint s = HD / SG / 2; s > 0; s >>= 1)
    for (uint g = 0; g < s; ++g) a[g] = a[g] + a[g + s];
  float t = a[0];
  for (uint s = SG / 2; s > 0; s >>= 1) t = t + intel_sub_group_shuffle_xor(t, s);
  return t;
}
inline void store_row(__global const float* x, __global const float* k_norm, __global ushort* rows,
                      __global const uint* pages, uint pos, __local float* red) {
  const uint head = get_group_id(0), i = get_local_id(0);
  const float v = x[(size_t)head * HD + i];
  __global ushort* const to = rows + ((size_t)pages[pos / KV_PAGE] * KV_PAGE + pos % KV_PAGE) * 2 * KVN + head * HD + i;
  if (head >= NKV) {
    *to = f2bf(v);
  } else {
    const float rstd = 1.0f / sqrt(tree_sum(v * v, red) / (float)HD + EPS);
    *to = f2bf((v * rstd) * k_norm[i]);
  }
}

__attribute__((reqd_work_group_size(HD, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void drafter_context_store(__global const uint* restrict seqs, const uint z, __global const float* restrict kv,
                                    __global const float* restrict k_norm, __global ushort* restrict rows,
                                    __global const uint* restrict pages) {
  __local float red[HD];
  const uint r = get_group_id(1);
  if (seqs[r] != z || r - SQ(z, 0) >= SQ(z, 1)) return;   // the whole group
  store_row(kv + (size_t)r * 2 * KVN, k_norm, rows, pages, SQ(z, 2) + (r - SQ(z, 0)), red);
}

__attribute__((reqd_work_group_size(HD, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void drafter_context_store_prompt(__global const float* restrict kv, __global const float* restrict k_norm,
                                           __global ushort* restrict rows, __global const uint* restrict pages,
                                           const uint pos0) {
  __local float red[HD];
  const uint r = get_group_id(1);
  store_row(kv + (size_t)r * 2 * KVN, k_norm, rows, pages, pos0 + r, red);
}
