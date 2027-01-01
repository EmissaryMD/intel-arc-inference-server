#pragma once
#include <cstddef>
#include <cstdint>

#include "mqb/blocks/linear.h"
#include "model/qwen38/qwen35.h"
#include "model/qwen38/weights.h"
#include "model/qwen38/buffers.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"

namespace model::q38 {

// the a||b B slabs of the GDN layers in [first, last) (tiled_slab), made on cx's list before the first chunk, so no
// chunk makes one. `m` is the walk's model (a stage's on two cards). Nothing where ab_on_gemm is false.
void make_route_slabs(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                      uint32_t first, uint32_t last);

}  // namespace model::q38
