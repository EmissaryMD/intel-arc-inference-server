// linear/rows_int8_int4_offset.cl - up to 16 rows of int8 codes times a packed 4-bit weight with a scale and an offset for
// 256 inputs, as it lies: Muse Glimmer 1.5's decode and verify linears over the activations she is trained with.
//
//   linear_rows_int8_int4_offset(XQ, XS, XSUM, QW, SC, OF, C, M, K, N, n_off, ld_n, ld_m)
//     XQ    int8 [M][K]            a row's codes q = clamp(rint(x / xs), -127, 127)
//     XS    fp32 [ld_m]            a row's scale
//     XSUM  fp32 [K / 256][ld_m]   the sum of a row's codes over each 256 inputs
//     QW    u32  [K / 8][ld_n]     the 4-bit codes, each flipped (^ 8) at the load: read as a signed number it is code - 8
//     SC    f16  [K / 256][ld_n]
//     OF    f16  [K / 256][ld_n]
//     C     fp32 [M][N]            columns [n_off, n_off + N) of the weight
//   M in 1..16, K a multiple of 256, N of 16. Grid (N / 16, 1, 1): a work-group is 16 columns, a sub-group 8 rows of them.
//
// A row's value in column n, over its G = K / 256 groups:
//   part j of 4 holds the groups [G j / 4, G (j + 1) / 4) and folds them in order, from p = 0, by two fused steps each:
//     p = fma(XSUM[g], (OF[g][n] + 8) x SC[g][n], p)
//     p = fma(sum over the group of q x (code - 8), SC[g][n], p)
//   C = (((p_0 + p_1) + p_2) + p_3) x XS
// The group's sum is an int32 (at most 256 x 127 x 8) and exact as fp32, so a row's bits depend on neither the rows beside
// it nor their number.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#include "linear/i8_i4.h"

__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void linear_rows_int8_int4_offset(__global const char* restrict XQ, __global const float* restrict XS,
                                           __global const float* restrict XSUM, __global const uint* restrict QW,
                                           __global const half* restrict SC, __global const half* restrict OF,
                                           __global float* restrict C, uint M, uint K, uint N, uint n_off, uint ld_n,
                                           uint ld_m) {
  const uint row0 = 8u * get_sub_group_id();
  if (row0 >= M) return;
  const uint n0 = (uint)get_group_id(0) * 16u, col = n_off + n0, G = K / 256u;

  float8 sum = (float8)(0.0f);
  for (uint j = 0; j < 4u; ++j) {
    float8 p = (float8)(0.0f);
    for (uint g = (G * j) / 4u; g < (G * (j + 1u)) / 4u; ++g) {
      const size_t at = (size_t)g * ld_n + col;
      const float sc = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)SC + at));
      const float of = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)OF + at));
      int8 acc = (int8)(0);
      for (uint h = 0; h < 2u; ++h) {   // 128 inputs: 16 words of a column
        uint w[16];
        intel_sub_group_2d_block_read_32b_16r16x1c((__global void*)QW, (int)(ld_n * 4u), (int)(K / 8u), (int)(ld_n * 4u),
                                                   (int2)((int)col, (int)(g * 32u + h * 16u)), w);
        for (uint s = 0; s < 2u; ++s) {   // 64 of them: 8 rows' codes, two products of 32
          const uint k0 = g * 256u + h * 128u + s * 64u;
          ushort a[16];
          intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(XQ + k0), (int)(K - k0), (int)M, (int)K,
                                                    (int2)(0, (int)row0), a);
          acc = i8_i4_mad(as_short8(vload8(0, a)), w4k32(as_int4(vload4(0, w + 8u * s))), acc);
          acc = i8_i4_mad(as_short8(vload8(1, a)), w4k32(as_int4(vload4(0, w + 8u * s + 4u))), acc);
        }
      }
      const float8 xg = vload8(0, XSUM + (size_t)g * ld_m + row0);
      const float ob = (of + 8.0f) * sc;
      p = fma(xg, (float8)(ob), p);
      p = fma(convert_float8(acc), (float8)(sc), p);
    }
    sum = j == 0u ? p : sum + p;
  }

  const float s[8] = {sum.s0, sum.s1, sum.s2, sum.s3, sum.s4, sum.s5, sum.s6, sum.s7};
  for (uint r = 0; r < 8u && row0 + r < M; ++r)
    C[(size_t)(row0 + r) * N + n0 + get_sub_group_local_id()] = s[r] * XS[row0 + r];
}
