#include "model/qwen38/linear_l0.h"

#include "mqb/blocks/linear.h"
#include "model/qwen38/gdn.h"
#include "mqb/prefill/gdn.h"

namespace model::q38 {

void make_route_slabs(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                      uint32_t first, uint32_t last) {
  const model::ModelDesc& d = *m.desc;
  if (!model::q38::ab_on_gemm(d)) return;
  for (const mqb::blocks::LayerDesc& L : d.layer_descs()) {
    if (L.index < first || L.index >= last || L.kind != mqb::blocks::LayerKind::GDN) continue;
    const mqb::blocks::Matrix ab = m.prompt_ab(L.index);
    model::q38::tiled_slab(cx, kc, s, ab.data, ab.N, d.hidden);
  }
}

}  // namespace model::q38
