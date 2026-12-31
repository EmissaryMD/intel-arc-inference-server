// head/gate.h - a word on the card, the extra last argument `gate`, that says whether a head's kernels run. GATE 2: the
// 2-bit candidate pass and the exact rescore of its candidates, where the word is not 0. Every lane reads the same
// word, so the early return is uniform and comes before any barrier. Without GATE the kernel is unchanged.
#ifndef B70_HEAD_GATE_H
#define B70_HEAD_GATE_H
#ifdef GATE
#define GATE_ARG , __global const uint* restrict gate
#define GATE_RETURN                              \
  if ((gate[0] != 0u) != (GATE == 2)) return;
#else
#define GATE_ARG
#define GATE_RETURN
#endif
#endif
