#pragma once
// A card's buffers, named once: a struct template whose every member is a T, taken as the buffers' bytes (T: size_t), as
// their allocations (T: Buffer) and as where they lie (T: void*). A model states the bytes; what its plan names before
// anything is loaded, what a start allocates and what a card says it holds come from that one statement. A buffer of 0 bytes
// is not allocated: its Buffer and its place are null. A sum is gpu_state::bytes of the bytes.
#include <cstddef>
#include <memory>
#include <meta>
#include <string_view>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/gpu_state.h"

namespace mqb::blocks {

using Buffer = std::unique_ptr<l0::Mem>;

// In the card's memory.
template <template <class> class S>
S<Buffer> allocate(l0::Context& ctx, const S<size_t>& bytes) {
  S<Buffer> out;
  gpu_state::allocate<l0::Mem>(ctx, out, bytes, [](std::string_view) { return l0::MemKind::Device; });
  return out;
}

template <template <class> class S>
S<void*> places(const S<Buffer>& buffers) {
  S<void*> out{};
  template for (constexpr std::meta::info m : gpu_state::fields<S<Buffer>>()) {
    constexpr std::meta::info to = gpu_state::field_named<S<void*>>(std::meta::identifier_of(m));
    out.[:to:] = buffers.[:m:] ? buffers.[:m:]->ptr() : nullptr;
  }
  return out;
}

// Zeros over all of them, or over one.
inline void zero(l0::CmdList& list, const Buffer& b) {
  if (b) list.fill(b->ptr(), 0u, b->size());
}
template <template <class> class S>
void zero(l0::CmdList& list, const S<Buffer>& buffers) {
  template for (constexpr std::meta::info m : gpu_state::fields<S<Buffer>>()) zero(list, buffers.[:m:]);
}

}  // namespace mqb::blocks
