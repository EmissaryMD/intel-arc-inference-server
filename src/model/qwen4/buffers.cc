#include "model/qwen4/buffers.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "model/qwen4/tensors.h"

namespace model::qwen4 {
namespace gs = mqb::blocks::gpu_state;
namespace {
// Layer `layer`'s index among the layers of its kind.
uint32_t kind_index(const model::Qwen4ExpDesc& d, uint32_t layer) {
  return d.is_qsa(layer) ? d.qsa_before(layer) : d.gdn_before(layer);
}

l0::MemKind device_memory(std::string_view) { return l0::MemKind::Device; }
}  // namespace

Qwen4ExpBuffers::Qwen4ExpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                 uint32_t dev, uint32_t len, bool mtp, const model::Qwen4ExpDesc* scratch,
                                 uint32_t mtp_rows, l0::MemKind control_kind)
    : desc(d), placement(p), device(dev), max_len(len), rows(mtp ? mtp_rows : kM) {
  gs::allocate<l0::Mem>(ctx, *this, persistent_sizes(d, p, len),
           [&](std::string_view name) { return name == "control" ? control_kind : l0::MemKind::Device; });
  gs::allocate<l0::Mem>(ctx, *this, scratch_sizes(scratch ? *scratch : d, len, rows), device_memory);
  model::validate(p, d);
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpBuffers: max_len " + std::to_string(len) + " is not whole indexer blocks");
  if (mtp) gs::allocate<l0::Mem>(ctx, *this, verify_sizes(d, p, mtp_rows), device_memory);
}

const void* Qwen4ExpBuffers::rope(const mqb::loader::Slot& of_card) const {
  if (desc.pool_long) return pool->rope.ptr();
  if (of_card.bytes() < desc.rope_table_bytes(max_len))
    throw std::logic_error("Qwen4ExpBuffers::rope: the RoPE table is shorter than max_len");
  return of_card.ptr();
}

static void require_kind(const Qwen4ExpBuffers& b, uint32_t layer, bool qsa, const char* what) {
  if (!b.holds(layer))
    throw std::logic_error(std::string("Qwen4ExpBuffers::") + what + ": layer " + std::to_string(layer) +
                           " is not on device " + std::to_string(b.device));
  if (b.desc.is_qsa(layer) != qsa)
    throw std::logic_error(std::string("Qwen4ExpBuffers::") + what + ": layer " + std::to_string(layer) + " is a " +
                           (qsa ? "GDN" : "QSA") + " layer");
}

void* Qwen4ExpBuffers::tail_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "tail_layer");
  const uint32_t i = kind_index(desc, layer);
  return static_cast<uint8_t*>(idx_tail.ptr()) + size_t(i) * kIdxTail * desc.idx_dim * 2;
}
void* Qwen4ExpBuffers::gdn_state_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "gdn_state_layer");
  const uint32_t i = kind_index(desc, layer);
  return static_cast<uint8_t*>(gdn_state.ptr()) + size_t(i) * gdn_state_bytes_per_layer(desc);
}
void* Qwen4ExpBuffers::conv_ring_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "conv_ring_layer");
  const uint32_t i = kind_index(desc, layer);
  return static_cast<uint8_t*>(conv_ring.ptr()) + size_t(i) * conv_ring_bytes_per_layer(desc);
}

void* Qwen4ExpBuffers::gdn_pend_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "gdn_pend_layer");
  if (!gdn_pend)
    throw std::logic_error("Qwen4ExpBuffers::gdn_pend_layer: no pending rows (the MTP head is not loaded)");
  const uint32_t i = kind_index(desc, layer);
  return static_cast<uint8_t*>(gdn_pend->ptr()) + size_t(i) * 2 * gdn_pend_layer_bytes(desc);
}
void* Qwen4ExpBuffers::wide_idx_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "wide_idx_layer");
  if (!wide_idx) throw std::logic_error("Qwen4ExpBuffers::wide_idx_layer: no 16-row list rows");
  const uint32_t i = kind_index(desc, layer);
  return static_cast<uint8_t*>(wide_idx->ptr()) + size_t(i) * rows * desc.idx_n() * 4;
}

size_t Qwen4ExpBuffers::bytes(mqb::blocks::gpu_state::Group g) const {
  return mqb::blocks::gpu_state::buffer_bytes<l0::Mem, PersistentSizes, ScratchSizes, VerifySizes>(*this, g);
}

void Qwen4ExpBuffers::zero(l0::CmdList& imm) {
  mqb::blocks::gpu_state::zero<l0::Mem, PersistentSizes, ScratchSizes, VerifySizes>(*this, [&](l0::Mem& m) { imm.fill(m.ptr(), 0u, m.size()); });
}

const l0::Mem* snap_mem(const Qwen4ExpBuffers& b, const Qwen4ExpMtpBuffers* mtp, SnapTensor t) {
  if (const l0::Mem* m = mqb::blocks::gpu_state::snapshot_buffer<l0::Mem, SnapTensor, PersistentSizes, ScratchSizes, VerifySizes>(b, t))
    return m;
  return mtp ? mqb::blocks::gpu_state::snapshot_buffer<l0::Mem, SnapTensor, MtpSizes>(*mtp, t) : nullptr;
}

// --- the MTP head's buffers ------------------------------------------------------------------------------
Qwen4ExpMtpBuffers::Qwen4ExpMtpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t len, uint32_t rows,
                                       l0::MemKind control_kind)
    : desc(d), max_len(len) {
  gs::allocate<l0::Mem>(ctx, *this, mtp_sizes(d, len, rows),
           [&](std::string_view name) { return name == "hctl" ? control_kind : l0::MemKind::Device; });
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpMtpBuffers: max_len " + std::to_string(len) + " is not whole indexer blocks");
}

size_t Qwen4ExpMtpBuffers::bytes(mqb::blocks::gpu_state::Group g) const { return mqb::blocks::gpu_state::buffer_bytes<l0::Mem, MtpSizes>(*this, g); }

void Qwen4ExpMtpBuffers::zero(l0::CmdList& imm) {
  mqb::blocks::gpu_state::zero<l0::Mem, MtpSizes>(*this, [&](l0::Mem& m) { imm.fill(m.ptr(), 0u, m.size()); });
}

// --- the KV page pool ----------------------------------------------------------------------------------------
Qwen4ExpPool::Qwen4ExpPool(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev,
                           uint32_t len, const model::Qwen4ExpDesc* hd)
    : desc(d), head(hd), placement(p), device(dev), rows(pool_rows(d, len)), cap_pages(mqb::mnemosyne::kv_pages(len)),
      lay(pool_layout(d, p, rows, hd)) {
  const bool grows = d.pool_borrow != 0;
  // growing: the K / V, scales and keys reserved at the ceiling (a tensor no page fills - the scales of bf16 rows, the
  // head's off its device - stays its one line of device memory)
  gs::allocate<l0::Mem>(ctx, *this, pool_sizes(d, p, len, hd, pool_ceiling(d, len)), [&](std::string_view name) {
    if (!grows || name == "page_table" || name == "scores") return l0::MemKind::Device;
    const bool scale = name == "kv_scale" || name == "mtp_kv_scale", mtp = name.starts_with("mtp_");
    return (scale && kv_scale_row_bytes(d) == 0) || (mtp && !hd) ? l0::MemKind::Device : l0::MemKind::Reserved;
  });
  model::validate(p, d);
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpPool: max_len " + std::to_string(len) + " is not whole indexer blocks");
  // every page as zero as a fresh request's contiguous KV; an entry no page backs reads page 0 (never read or written)
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  if (grows) {
    std::vector<mqb::mnemosyne::KvSlice> slices = lay.page(at());
    if (d.pool_long) slices.push_back({rope.as<uint8_t>(), d.rope_table_bytes(mqb::mnemosyne::kKvPage)});
    vm = std::make_unique<l0::ZeVm>(ctx);
    elastic = std::make_unique<mqb::mnemosyne::ElasticKv>(*vm, std::move(slices), pool_pages(d, len), d.pool_seg, d.pool_borrow);
    for (const auto& [ptr, bytes] : elastic->runs(0, elastic->base())) imm.fill(ptr, 0u, bytes);
    if (const size_t bytes = tree_keys_bytes(d, p))
      tree_keys = std::make_unique<TreeKeys>(*vm, tree_keys_layer(uint32_t(std::ranges::find(d.qsa_layer, true) - d.qsa_layer.begin())), bytes);
    for (const l0::Mem* m : {&kv, &kv_scale, &idx_keys, &mtp_kv, &mtp_kv_scale, &mtp_idx_keys, &page_table})
      if (m->kind() == l0::MemKind::Device) imm.fill(m->ptr(), 0u, m->size());
    write_rope(imm, 0, elastic->base());
    return;
  }
  for (const l0::Mem* m : {&kv, &kv_scale, &idx_keys, &mtp_kv, &mtp_kv_scale, &mtp_idx_keys, &page_table})
    imm.fill(m->ptr(), 0u, m->size());
  write_rope(imm, 0, pool_pages(d, len));
}

void Qwen4ExpPool::write_rope(l0::CmdList& imm, uint32_t first, uint32_t pages) {
  if (!desc.pool_long) return;
  const std::vector<float> rows = q4_rope_table(desc, pages * mqb::mnemosyne::kKvPage, first * mqb::mnemosyne::kKvPage);
  imm.copy(static_cast<uint8_t*>(rope.ptr()) + desc.rope_table_bytes(first * mqb::mnemosyne::kKvPage), rows.data(), rows.size() * 4);
}

Qwen4ExpPool::TreeKeys::TreeKeys(l0::ZeVm& m, void* at, size_t n) : vm(m), va(at), phys(m.create(n)), bytes(n) {
  try {
    vm.map(va, bytes, phys);
  } catch (...) {
    vm.destroy(phys);
    throw;
  }
}
Qwen4ExpPool::TreeKeys::~TreeKeys() {
  vm.unmap(va, bytes);
  vm.destroy(phys);
}

static uint32_t pool_index(const Qwen4ExpPool& p, uint32_t layer) {
  if (layer >= p.placement.layers || !p.desc.is_qsa(layer))
    throw std::logic_error("Qwen4ExpPool: layer " + std::to_string(layer) + " is not a QSA layer of device " + std::to_string(p.device));
  return p.desc.qsa_before(layer);
}
mqb::mnemosyne::PoolRows::Layer Qwen4ExpPool::layer(uint32_t layer) const { return lay.layer(at(), 0, pool_index(*this, layer)); }
void* Qwen4ExpPool::tree_keys_layer(uint32_t layer) const {
  const size_t slot = idx_key_slot_bytes(desc);
  return static_cast<uint8_t*>(idx_keys.ptr()) + lay.bytes(2) + size_t(pool_index(*this, layer)) * kTreeKeys * slot;
}
size_t Qwen4ExpPool::bytes(mqb::blocks::gpu_state::Group g) const {
  size_t n = mqb::blocks::gpu_state::buffer_bytes<l0::Mem, PoolSizes>(*this, g);
  if (!elastic || g != mqb::blocks::gpu_state::Group::Kv) return n;
  for (const l0::Mem* m : {&kv, &kv_scale, &idx_keys, &mtp_kv, &mtp_kv_scale, &mtp_idx_keys, &rope})
    if (m->kind() == l0::MemKind::Reserved) n -= m->size();
  return n + elastic->kv_bytes() / elastic->pages() * elastic->ceiling() + (tree_keys ? tree_keys->bytes : 0);
}

std::vector<std::pair<void*, size_t>> Qwen4ExpBuffers::lend_regions() const {
  std::vector<std::pair<void*, size_t>> r;
  for (const l0::Mem* m : {&gdn_state, &conv_ring, &H, &xn, &x, &partials, &down_f32, &inj, &ab, &gdn_o, &idx_f32, &idx_q,
                           &scores, &attn_q, &attn_gate, &attn_part, &attn_out, &moe_h, &y, &ple_e, &ple_kv})
    r.push_back({m->ptr(), m->size()});
  for (const std::unique_ptr<l0::Mem>& m : {std::cref(gdn_pend), std::cref(wide_idx), std::cref(ple_gated), std::cref(ple_gn)})
    if (m) r.push_back({m->ptr(), m->size()});
  std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  return r;
}

}  // namespace model::qwen4
