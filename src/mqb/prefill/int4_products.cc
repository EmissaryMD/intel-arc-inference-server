#include "mqb/prefill/int4_products.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/profile.h"

namespace mqb::prefill {
namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("mqb::prefill::Int4Products: " + what);
}
// Whose time a launch of a product is.
Phase phase_of(const std::string& entry) {
  return entry == "linear_prompt_int8_quant"          ? Phase::kI8Quant
         : entry == "linear_prompt_int8_requant"      ? Phase::kI8Requant
         : entry == "linear_prompt_int8"              ? Phase::kI8Gemm
         : entry.starts_with("linear_unpack_int4") ? Phase::kSlabDequant
                                                      : Phase::kSlabGemm;
}
}  // namespace

blocks::PromptProduct Int4Products::of(std::optional<model::ProductKind> kind, const blocks::Matrix& w, uint32_t rows, void* bf16,
                                       blocks::ProductFacts facts) const {
  require(w.form == blocks::Matrix::Form::Int4 || facts.any_form, "a weight that is not int4");
  require(rows > 0 && rows <= c_.rows, std::to_string(rows) + " rows are outside (0, " + std::to_string(c_.rows) + "], the scratch's");
  if (blocks::round_up(rows, 256) > c_.plain_rows) facts.dense.order = blocks::DenseProduct::Order::Columns;
  blocks::Operand::Places at{.bf16 = bf16};
  const uint32_t Kq = blocks::rotated(w.K);
  const bool int8 = kind && c_.forms.int8(*kind, rows);
  if (int8) {
    require(c_.int8 != nullptr, "a kind multiplied in int8 without the state it reads");
    at.values = c_.int8->xq().ptr(), at.scales = c_.int8->xs().ptr(), at.signs = c_.int8->signs_f32(Kq).ptr();
  }
  blocks::PromptProduct p = blocks::PromptProduct::of(c_.forms, kind, w, rows, at, facts);
  if (const auto kept = kept_.find(w.data); kept != kept_.end() && kept->second.int8 == int8) p.slabs.made = kept->second.slabs.ptr();
  else if (c_.made) p.slabs.made = c_.made(w.data, int8);
  if (!int8) return p;
  require(Kq <= c_.int8->max_k() && blocks::round_up(rows, 256) <= c_.int8->chunk_cap(),
          std::to_string(Kq) + " turned inputs of " + std::to_string(rows) + " rows do not fit the int8 rows");
  const auto& [scales, inverse] = c_.int8->scales(w);
  p.slabs.slab = c_.int8->w8_slab().ptr();
  p.slabs.scales = scales.ptr(), p.slabs.inverse = inverse.ptr(), p.slabs.sign_bits = c_.int8->sign_bits(Kq).ptr();
  p.slabs.columns = turned_columns(w);
  return p;
}

void Int4Products::silu(Context& cx, KernelCache& kc, blocks::PromptProduct& p, uint32_t rows) const {
  p.gate = silu_gate(cx, kc, rows, p.without_table());
}

void Int4Products::record(Context& cx, KernelCache& kc, blocks::PromptProduct p, uint32_t rows, void* out) const {
  if (p.unpacks_slabs(rows)) p.slabs.slab = c_.slab(size_t(p.w.K) * p.slabs.columns * 2);
  p.record(block_kernels(kc), [&](l0::Kernel& k, uint32_t x, uint32_t y) { block_launches(cx, phase_of(k.name()))(k, x, y); }, rows, c_.rows, out);
}

void Int4Products::keep(l0::Context& ctx, Context& cx, KernelCache& kc, model::ProductKind kind, const blocks::Matrix& w) {
  const bool int8 = c_.forms.int8(kind);
  const Kept& k = kept_.try_emplace(w.data, int8, l0::Mem(ctx, l0::MemKind::Device, slabs_bytes(kind, w))).first->second;
  if (int8) make_slabs(cx, kc, w, c_.int8, k.slabs.ptr(), turned_columns(w));
  else make_slabs(cx, kc, w, nullptr, k.slabs.ptr());
}
size_t Int4Products::kept_bytes() const {
  size_t b = 0;
  for (const auto& [w, k] : kept_) b += k.slabs.size();
  return b;
}

std::unique_ptr<Int8State> int8_state(l0::Context& ctx, Context& cx, KernelCache& kc, const blocks::PromptForms& forms, model::ProductKind kind,
                                      std::span<const blocks::Matrix> weights, uint32_t rows, bool f32_rows) {
  if (!forms.int8(kind) || weights.empty()) return nullptr;
  uint32_t max_k = 0;
  for (const blocks::Matrix& w : weights) max_k = std::max(max_k, blocks::rotated(w.K));
  auto state = std::make_unique<Int8State>(ctx, max_k, int8_chunk_cap(rows), f32_rows);
  for (const blocks::Matrix& w : weights) state->scales(cx, kc, w);
  return state;
}

void make_slabs(Context& cx, KernelCache& kc, const blocks::Matrix& w, Int8State* int8, void* to, uint32_t columns) {
  std::optional<blocks::RotatedColumns> turned;
  if (int8) turned = {w, int8->sign_bits(blocks::rotated(w.K)).ptr(), int8->scales(cx, kc, w).second.ptr()};
  const size_t column = int8 ? blocks::rotated(w.K) : size_t(w.K) * 2;
  for (uint32_t n0 = 0; n0 < w.N; n0 += columns) {
    const uint32_t n = std::min(blocks::round_up(w.N - n0, blocks::DenseProduct::kTile), columns);
    void* const at = static_cast<std::byte*>(to) + column * n0;
    if (turned) turned->record(block_kernels(kc), block_launches(cx), at, n0, n);
    else blocks::unpack_int4(block_kernels(kc), block_launches(cx), w, at, n0, n, false);
  }
}

}  // namespace mqb::prefill
