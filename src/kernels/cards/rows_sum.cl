// cards/rows_sum.cl - the cards' parts of a linear cut by its inputs, for any number of rows of any width: rows[m][n] becomes
// this card's part plus the other's, fp32, the same bits on both cards.
//
//   cards_rows_sum(rows, box_out, box_in, state, spins, N)   grid (N / 256, rows)
//
// A value crosses as the word that is its own flag (cards/mail.h): a work-group puts its words into the other card's box,
// `box_out`, then takes the same places of its own, `box_in`. A list takes two boxes in turn.
#pragma OPENCL FP_CONTRACT OFF
#include "cards/crossing.h"

#define WG 256

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void cards_rows_sum(__global float* restrict rows, __global uint* restrict box_out, __global uint* restrict box_in,
                             __global uint* restrict state, const uint spins, const uint N) {
  const size_t at = (size_t)get_group_id(1) * N + get_group_id(0) * WG + get_local_id(0);
  const float own = rows[at];
  mail_put(box_out + at, own);
  rows[at] = own + mail_take(box_in, at, state, spins, get_group_id(1));
}
