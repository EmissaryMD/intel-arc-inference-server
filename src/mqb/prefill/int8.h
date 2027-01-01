#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/weights.h"
#include "mqb/prefill/int8_sizes.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/fp32_operands.h"
#include "mqb/prefill/kernels.h"

// int8 prefill linears, the h8 path (stages T1-T2): x' = x R_K per token in int8,
// W' = per-channel int8 of (W R_K) built per 1024-column slab, i8 x i8 GEMM,
// y = acc * xs[m] * ws[n]. The kernels are src/kernels/linear/prompt_int8.cl.
namespace mqb::prefill {

// Everything the int8 path owns beyond a model's prompt scratch: per-K signs, per-linear
// column scales (built on first use of a weight, one GPU pass), int8 scratch.
class Int8State {
 public:
  // `max_k`: the largest int4 linear K the scratch must hold - the model's MLP
  // intermediate (down's K), rounded to 1024: 17408 on one card, 9216 under TP.
  // `chunk_cap`: the rows of xq / xs - the session's prefill chunk cap, 2048 or 4096 (the host-expert MoE: up to 16384).
  // `f32_rows`: also the fp32 SwiGLU rows down's quantiser reads (int8_f32_rows_bytes; the dense hybrid under
  // fp32_down()).
  Int8State(l0::Context& ctx, uint32_t max_k, uint32_t chunk_cap, bool f32_rows = false);
  // ws/inv for this weight, computed on first call (linear_prompt_int8_colmax + host
  // finish), cached by the weight's device address. The first call waits on
  // cx, so it must run outside any recorded chunk (every
  // linear is asked for before the first one).
  const std::pair<l0::Mem, l0::Mem>& scales(Context& cx, KernelCache& kc,
                                            const mqb::blocks::Matrix& w);
  const std::pair<l0::Mem, l0::Mem>& scales(const mqb::blocks::Matrix& w) const;   // those computed before
  const l0::Mem& signs_f32(uint32_t K);    // [K] +-1
  const l0::Mem& sign_bits(uint32_t K);    // [K/32]
  l0::Mem& xq();                           // int8 [chunk_cap][max_k]
  l0::Mem& xs();                           // fp32 [chunk_cap]
  l0::Mem& w8_slab();                      // u32 [max_k/4][1024]
  float* f32_rows();                       // fp32 [chunk_cap][max_k], null without them
  size_t bytes() const;
  uint32_t max_k() const { return max_k_; }
  // The columns of a K x N weight's slab: the whole 1,024s w8_slab holds at this K, at most N.
  uint32_t slab_columns(uint32_t K, uint32_t N) const;
  uint32_t chunk_cap() const { return chunk_cap_; }

 private:
  l0::Context& ctx_;
  uint32_t max_k_;
  uint32_t chunk_cap_;
  l0::CmdList imm_;
  l0::Mem xq_, xs_, w8_;
  std::unique_ptr<l0::Mem> f32_;
  std::map<uint32_t, l0::Mem> signs_, bits_;
  std::map<const void*, std::pair<l0::Mem, l0::Mem>> scales_;
};

}  // namespace mqb::prefill
