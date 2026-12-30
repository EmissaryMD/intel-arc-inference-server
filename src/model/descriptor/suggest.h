#pragma once
// Descriptor draft inference from a checkpoint's config.json and tensor headers (item 2.4 of the more-models
// plan). The draft covers the common HF naming/layer conventions; every inferred choice that may need review is
// listed in `warnings`. Host only: no card and no weight payload.
#include <string>
#include <string_view>
#include <vector>

#include "model/descriptor/schema.h"

namespace model::descriptor {

struct DescriptorDraft {
  Descriptor descriptor;
  std::vector<std::string> warnings;
  std::string jsonc;   // rendered descriptor file (comments + JSONC)
};

// `model_arg` is a snapshot directory or an <org>/<name> id in the local HF cache.
DescriptorDraft suggest_descriptor(std::string_view model_arg);

}  // namespace model::descriptor
