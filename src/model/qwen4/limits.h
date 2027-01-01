#pragma once
// What the plug-in of Qwen4-35B-A3B and Qwen3.8-Flash-Next takes of their settings (model/limits.h).
#include <array>

#include "kernels/sparse_attention/kernels.h"
#include "model/qwen_vision/tower.h"
#include "model/flash_next/cpu_expert.h"
#include "model/limits.h"
#include "mqb/mnemosyne/kv_form.h"
#include "model/qwen4/sizes.h"
#include "mqb/speculation/speculation_engine.h"
#include "mqb/prefill/gemm_l0.h"

namespace model::qwen4 {

inline constexpr std::array kDrafters{mqb::speculation::kDFlash2, mqb::speculation::kMtp};

inline constexpr Limits kLimits = limits_of({
    .rows = kPfCMax,
    .lanes = kTpPfChunks,   // the chunks a card's prompt buffers are sized for
    .joined = true,         // a chunk has ids, words and images of its own (Units::begin)
    .tails = true,
    .trees = true,          // beside a block drafter, where the build holds their kernels (lists_of)
    .activation = Forms<Ending>(Ending::Within),   // the experts' kernels and gate || up's hold it
    // the four mixer linears, the residuals' up linear, the routed experts
    .int8 = Forms<ProductKind>(ProductKind::Mixers, ProductKind::Residuals, ProductKind::Experts),
    .slice_rows = kernels::sparse_attention::kPfSelDeepRows,
    .reads = Forms<Read>(Read::ChoiceSlices),
    .sums_l0 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .sums_l0_int8 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .splits = true,
    .tile = mqb::prefill::kPfGemmTile,   // the up-mix pads a card's rows to whole tiles
    .back = kTpPleHalo,                 // the n-gram block's convolution
    .drafters = kDrafters,
    .towers = {.image = qwen_vision::kBuilt},
    .experts = {.ahead = mqb::experts::kAheadBuffers},
});
// The CPU computes the experts of Qwen3.8-Flash-Next.
inline constexpr Limits kFlashNextLimits = [] {
  Limits l = kLimits;
  l.experts.cpu = !flash_next::kCpuForms.empty();
  return l;
}();

}  // namespace model::qwen4
