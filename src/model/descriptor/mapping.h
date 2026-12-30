#pragma once
// Tensor-role mapping for a model descriptor (item 2 of the more-models plan).
//
// The mapping is deliberately independent of a particular model plug-in: roles are named by the descriptor,
// resolved against a checkpoint's tensor headers, and grouped with their quantization companions. The result is
// the coverage report a bring-up uses before any weight is read or any card is opened.
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/descriptor/schema.h"

namespace model::descriptor {

// How one role's checkpoint tensors are encoded. `Plain` covers BF16/F16/F32 tensors (weights and small
// parameters); `Gptq` is the qweight/scales/qzeros/g_idx family; `FractionalInt4` is weight_packed plus
// weight_scale/weight_offset; `GgufBlock` is a GGUF quantized tensor type. Others are recorded as
// `Unsupported` with a name so inspection can say what it saw.
enum class SourceEncoding : uint8_t { Plain, Gptq, FractionalInt4, GgufBlock, Unsupported };
enum class TensorOrigin : uint8_t { Safetensors, Gguf };

struct TensorHeader {
  std::string name;
  std::string dtype;      // safetensors dtype, or GGUF type name (F32, Q4_K, ...)
  std::vector<uint64_t> shape;
  TensorOrigin origin = TensorOrigin::Safetensors;
};

std::string_view encoding_name(SourceEncoding e);

struct RoleBinding {
  std::string role;                 // expanded role, e.g. layer.3.self_attn.q_proj
  std::string pattern;              // expanded checkpoint pattern
  std::optional<uint32_t> layer;    // set when role/pattern carried {layer}
  SourceEncoding encoding = SourceEncoding::Plain;
  std::string encoding_detail;      // "BF16", "GPTQ", "weight_packed", unsupported dtype/name, ...
  std::string dtype;                // main tensor dtype (for plain / qweight)
  uint32_t source_bits = 0;         // quantized source bits (4 default for GPTQ/fractional; refined by contract)
  std::vector<uint64_t> shape;      // main tensor shape
  std::map<std::string, std::string> tensors;   // matched suffix ("" or ".weight", ...) -> full tensor name
  bool exact_route = true;          // false: format recognized but no exact route in the current engine
};

struct UnknownTensor {
  std::string name;
  std::string dtype;
};

struct SkippedTensor {
  std::string name;
  std::string pattern;
  std::string reason;
};

struct MappingResult {
  std::vector<RoleBinding> roles;
  std::vector<std::string> missing;     // required expanded roles with no tensor
  std::vector<UnknownTensor> unknown;   // tensors neither mapped nor skipped
  std::vector<SkippedTensor> skipped;
  std::vector<std::string> errors;      // encoding, shape, ambiguity and companion errors
  std::vector<std::string> warnings;

  bool ok() const { return missing.empty() && unknown.empty() && errors.empty(); }
};

// Maps all checkpoint tensor headers to the descriptor's roles. `tensors` may be in any order; output is
// deterministic (descriptor role order for bindings, name order for unknown/skipped).
MappingResult map_tensors(const Descriptor& d, const std::vector<TensorHeader>& tensors);

// The tensor-name suffixes recognized after a role's base pattern. Exposed for tests and docs.
const std::vector<std::string>& known_suffixes();

}  // namespace model::descriptor
