#pragma once
// What Inkling 2 Mini's plug-in takes of its settings (model/limits.h).
#include <algorithm>
#include <array>

#include "kernels/attention/kernels.h"
#include "model/inkling2/tower.h"
#include "model/inkling2/share.h"
#include "model/limits.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::inkling2 {

inline constexpr std::array kDrafters{mqb::speculation::kDFlash2, mqb::speculation::kDSpark};

inline constexpr Limits kLimits = limits_of({
    .rows = kPromptRowsMost,
    .joined = true,
    .trees = true,   // where the build holds their kernels (trees_built)
    .activation = Forms<Ending>(Ending::Behind),
    .int8 = Forms<ProductKind>(ProductKind::Attention, ProductKind::Scores),
    .int8_several = Forms<ProductKind>(ProductKind::Experts),   // of the layers in NVFP4, their first product (Share::rotate_experts)
    .read_groups = kernels::attention::kTpAttnRowSplit,   // the builds that part a block's rows in two
    .reads = Forms<Read>(Read::FarSteps, Read::ShortHead, Read::ReadGroups),
    .sums_l0 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .sums_l0_int8 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .splits = true,
    .back = kHistory,   // the convolutions' reach
    .last = kHistory,   // the rows the next call starts from
    .drafters = kDrafters,
    .towers = {.image = kBuilt},
});
static_assert(std::ranges::all_of(model::kInkling2.read_groups->v, [](const auto& g) {
                return !g || (g->at(1) == 1 && g->at(2) <= 2);
              }) && model::kInkling2.read_groups->at(1).at(kernels::attention::kOneCardAttnRowSplitFrom - 1) == 1,
              "a block's rows are parted in two from 2 rows on, on one card from 4: no kernel is built for fewer");

}  // namespace model::inkling2
