#pragma once
// A model's block drafters (model::BlockDrafter) against the kernels compiled for them: constant expressions, for the
// build's own check of a settings file (model/limits.h).
#include <string_view>

#include "kernels/drafter/kernels.h"
#include "model/settings.h"

namespace mqb::speculation::dflash {

// The first field of `a` that is not what its kernels are compiled for, or "": the kernels are those of the kind at the
// drafter's hidden size.
constexpr std::string_view not_built(const model::BlockDrafter& a) {
  const bool spine = a.kind == model::DrafterKind::DSpine;
  const auto differs = [&](const kernels::drafter::Shape& s, unsigned layers, double eps, unsigned cap, unsigned whole_layers = 0,
                           unsigned picks = kernels::drafter::kTopK) -> std::string_view {
    if (a.heads[0] != s.NH || a.heads[1] != s.NKV || a.heads[2] != s.HD) return "heads";
    if (a.inter != s.I) return "inter";
    if (a.layers != layers) return "layers";
    if (a.taps.size() != s.ntaps) return "taps";
    if (a.block != s.M) return "block";
    if (a.window != s.win) return "window";
    if (a.whole_layers != whole_layers) return "whole_layers";
    if (!spine && a.conv != s.ctaps) return "conv";
    if (a.picks != picks) return "picks";
    if (a.causal != s.causal) return "causal";
    if (a.vocab != s.vocab) return "vocab";
    if (a.rank != s.rank) return "rank";
    if (a.code != (spine ? 1024u : 0u)) return "code";
    if (a.softcap != double(cap)) return "softcap";
    if (float(a.eps) != float(eps)) return "eps";
    return "";
  };
  for (const kernels::drafter::TiledBuild& b : kernels::drafter::kTiledBuilds)
    if (b.whole->H == a.hidden && (b.whole->ctaps == 0) == spine) return differs(*b.whole, 5, 1e-6, b.cap);
  for (const kernels::drafter::PackedBuild& b : kernels::drafter::kPackedBuilds)
    if (b.shape.H == a.hidden && !spine) return differs(b.shape, b.layers, b.eps, 0);
  for (const kernels::drafter::RowsBuild& b : kernels::drafter::kRowsBuilds)
    if (b.whole.H == a.hidden && !spine) return differs(b.whole, b.layers, b.eps, 0, b.whole_layers, b.picks);
  return "hidden";
}

}  // namespace mqb::speculation::dflash
