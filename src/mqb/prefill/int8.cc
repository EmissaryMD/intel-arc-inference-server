#include "mqb/prefill/int8.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/linear/kernels.h"
#include "l0/written_once.h"
#include "mqb/blocks/linear.h"
#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/int8_signs.h"
#include "mqb/prefill/profile.h"

namespace mqb::prefill {
namespace {
constexpr uint32_t kNs = kernels::linear::kPfSlabWidth;
constexpr uint32_t kRotBlock = 1024;
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("mqb::prefill::Int8State: " + what);
}

// What linear_prompt_int8_colmax / linear_prompt_int8_requant need of the weight: int4, either layout (or the W8A16 export's int8 layout 4),
// zero-extended 1024-k rotation blocks up to the largest K the scratch holds.
void check_weight(const mqb::blocks::Matrix& w, uint32_t max_k) {
  require(w.form == mqb::blocks::Matrix::Form::Int4, "the h8 path's linears are all int4; this one is not");
  require(w.K % 64 == 0, "K is not a whole number of int4 scale groups");
  require(int8_padded_k(w.K) <= max_k, "rotated K = " + std::to_string(int8_padded_k(w.K)) + " exceeds the int8 scratch's " +
                             std::to_string(max_k));
  require(w.layout == 0 || w.layout == 1 || w.layout == 4, "layout " + std::to_string(w.layout) + " is not 0, 1 or 4");
  require(w.layout == 1 || w.scales != nullptr, "layout 0 / 4 weight has no independent scales allocation");
}

}  // namespace

Int8State::Int8State(l0::Context& ctx, uint32_t max_k, uint32_t chunk_cap, bool f32_rows)
    : ctx_(ctx),
      max_k_(max_k),
      chunk_cap_(chunk_cap),
      imm_(l0::CmdList::immediate(ctx)),
      // mqb/prefill/int8_sizes.h: int8 [chunk_cap][max_k], fp32
      // [chunk_cap], u32 [max_k / 4][kNs] - the sizes the memory planner adds up.
      xq_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).xq),
      xs_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).xs),
      w8_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).w8) {
  if (f32_rows && fp32_down())
    f32_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, int8_f32_rows_bytes(max_k, chunk_cap));
}

uint32_t Int8State::slab_columns(uint32_t K, uint32_t N) const { return std::min(N, max_k_ / int8_padded_k(K) * kNs); }
float* Int8State::f32_rows() { return f32_ ? f32_->as<float>() : nullptr; }

const l0::Mem& Int8State::signs_f32(uint32_t K) {
  auto it = signs_.find(K);
  if (it == signs_.end()) {
    const std::vector<float> d = int8_signs(K);
    it = signs_.emplace(K, l0::Mem(ctx_, l0::MemKind::Device, d.size() * 4)).first;
    imm_.copy(it->second.ptr(), d.data(), d.size() * 4);
    l0::written_once::landed(ctx_, "the int8 prompt pass's signs", it->second.ptr(), it->second.size());
  }
  return it->second;
}

const l0::Mem& Int8State::sign_bits(uint32_t K) {
  auto it = bits_.find(K);
  if (it == bits_.end()) {
    const std::vector<uint32_t> b = int8_sign_bits(K);
    it = bits_.emplace(K, l0::Mem(ctx_, l0::MemKind::Device, b.size() * 4)).first;
    imm_.copy(it->second.ptr(), b.data(), b.size() * 4);
    l0::written_once::landed(ctx_, "the int8 prompt pass's signs", it->second.ptr(), it->second.size());
  }
  return it->second;
}

const std::pair<l0::Mem, l0::Mem>& Int8State::scales(const mqb::blocks::Matrix& w) const {
  const auto it = scales_.find(w.data);
  require(it != scales_.end(), "a linear whose column scales were not computed before the first chunk");
  return it->second;
}
const std::pair<l0::Mem, l0::Mem>& Int8State::scales(Context& cx, KernelCache& kc,
                                                     const mqb::blocks::Matrix& w) {
  auto it = scales_.find(w.data);
  if (it != scales_.end()) return it->second;
  check_weight(w, max_k_);
  require(w.N % 16 == 0, "N = " + std::to_string(w.N) + " is not a whole number of 16-column tiles");
  // colmax[n] = float bits of max_k |(W R_K)[k, n]|, by atomic_max over blocks
  // from zero, then ws = max / 127 (1 for an all-zero column), inv = 1 / ws.
  const std::vector<uint32_t> zero(w.N, 0u);
  l0::Mem colmax(ctx_, l0::MemKind::Device, size_t{w.N} * 4);
  imm_.copy(colmax.ptr(), zero.data(), zero.size() * 4);
  const l0::Mem& bits = sign_bits(int8_padded_k(w.K));
  cx.launch(kc(kernels::linear::pf_requant_rot_variant(w.layout, w.K != int8_padded_k(w.K)),
      "linear_prompt_int8_colmax"), w.N / 16,
            int8_padded_k(w.K) / kRotBlock, 1,
            {PtrArg(w.data), PtrArg(w.layout != 1 ? w.scales : nullptr), PtrArg(bits.ptr()), PtrArg(colmax.ptr()),
             arg_val(0u), arg_val(w.N), arg_val(w.K)});
  // Profiled, its own bucket: a bare wait would leave these launches to the walk's first phase
  // wait (the "norm" row). Unprofiled, cx.wait().
  timed_wait(cx, Phase::kSetup);
  std::vector<uint32_t> mx(w.N);
  imm_.copy(mx.data(), colmax.ptr(), mx.size() * 4);
  std::vector<float> ws(w.N), inv(w.N);
  for (uint32_t n = 0; n < w.N; ++n) {
    float m;
    std::memcpy(&m, &mx[n], 4);
    ws[n] = m > 0.0f ? m / 127.0f : 1.0f;
    inv[n] = 1.0f / ws[n];
  }
  l0::Mem dws(ctx_, l0::MemKind::Device, ws.size() * 4);
  l0::Mem dinv(ctx_, l0::MemKind::Device, inv.size() * 4);
  imm_.copy(dws.ptr(), ws.data(), ws.size() * 4);
  imm_.copy(dinv.ptr(), inv.data(), inv.size() * 4);
  const std::pair<l0::Mem, l0::Mem>& kept =
      scales_.emplace(w.data, std::pair<l0::Mem, l0::Mem>(std::move(dws), std::move(dinv))).first->second;
  for (const l0::Mem* m : {&kept.first, &kept.second})
    l0::written_once::landed(ctx_, "a linear's column scales of the int8 prompt pass", m->ptr(), m->size());
  return kept;
}

l0::Mem& Int8State::xq() { return xq_; }
l0::Mem& Int8State::xs() { return xs_; }
l0::Mem& Int8State::w8_slab() { return w8_; }

size_t Int8State::bytes() const {
  size_t b = xq_.size() + xs_.size() + w8_.size() + (f32_ ? f32_->size() : 0);
  for (const auto& [ptr, p] : scales_) b += p.first.size() + p.second.size();
  return b;
}

}  // namespace mqb::prefill
