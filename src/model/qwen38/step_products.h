#pragma once
// The products of Qwen3.8's decode lists (mqb/blocks/step_product.h): what is true of its weights in them.
#include "mqb/blocks/step_product.h"

namespace model::q38 {

// A draft of one row takes the one-row kernel. A bf16 weight's rows run in groups of 8 side by side from 16 rows on.
inline constexpr mqb::blocks::StepFacts kStepFacts{.one_row = {.alone = 1}, .groups = {16, 8, "_RG"}};

inline mqb::blocks::StepProduct step_product(const mqb::blocks::Matrix& w, mqb::blocks::StepRows rows) {
  return {.w = w, .facts = kStepFacts, .list = rows};
}

}  // namespace model::q38
