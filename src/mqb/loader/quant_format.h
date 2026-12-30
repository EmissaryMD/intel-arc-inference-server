#pragma once
// Checkpoint quantization contract (item 4 of the more-models plan): parse `quantization_config` and say whether
// the source format has an exact route into the engine's current or planned layouts. No weights are read here.
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/json.h"

namespace mqb::loader {

enum class QuantMethod : uint8_t { None, Gptq, AutoRound, Awq, CompressedTensors, Fp8, Unknown };

std::string_view quant_method_name(QuantMethod m);

struct QuantConfig {
  QuantMethod method = QuantMethod::None;
  std::string raw_method;                  // quant_method as written, if any
  std::optional<uint32_t> bits;
  std::optional<uint32_t> group_size;
  std::optional<bool> sym;
  std::optional<bool> desc_act;
  std::string packing_format;
  bool recognized = true;                  // false: unknown quant_method
  bool exact_route = true;                 // true only when no lossy conversion is needed
  std::vector<std::string> notes;          // informational / warning details
  std::vector<std::string> errors;         // malformed or unsupported contract

  std::string summary() const;
};

// Reads `quantization_config` from a checkpoint's config object (root or `text_config`). A missing config is
// `QuantMethod::None` with an exact route. Never throws for bad types; problems go to `errors`.
QuantConfig parse_quant_config(const common::json::Value& config);

}  // namespace mqb::loader
