// kernels/halves_steps.cl - what inkling2_halves_test takes from the card: one step of the matrix unit and exp, whose rounding
// no host reproduces. All else of its reference is computed on the host.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

// acc [groups][16] += the 16 products of `a` [groups][16] with `b` [groups][16][16], a lane an item, as one row of a step.
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void matrix_step(__global float* restrict acc, __global const ushort* restrict a, __global const ushort* restrict b) {
  const size_t g = get_group_id(0), lane = get_local_id(0);
  __global const ushort* mine = b + (g * 16 + lane) * 16;
  int8 words;
  words.s0 = as_int(vload2(0, mine)), words.s1 = as_int(vload2(1, mine)), words.s2 = as_int(vload2(2, mine));
  words.s3 = as_int(vload2(3, mine)), words.s4 = as_int(vload2(4, mine)), words.s5 = as_int(vload2(5, mine));
  words.s6 = as_int(vload2(6, mine)), words.s7 = as_int(vload2(7, mine));
  short8 row = (short8)(0);
  float8 sum = (float8)(0.0f);
  row.s0 = as_short(a[g * 16 + lane]), sum.s0 = acc[g * 16 + lane];
  acc[g * 16 + lane] = intel_sub_group_bf16_bf16_matrix_mad_k16(row, words, sum).s0;
}

__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void exp_of(__global float* restrict x) { x[get_global_id(0)] = exp(x[get_global_id(0)]); }
