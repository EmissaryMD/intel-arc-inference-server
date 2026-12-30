#pragma once
// Inspection of a snapshot against a model descriptor: header-only, no card, no weight payload read.
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/loader/gguf.h"
#include "mqb/loader/quant_format.h"
#include "model/descriptor/mapping.h"
#include "model/descriptor/schema.h"

namespace model::descriptor {

struct InspectionReport {
  Descriptor descriptor;
  std::string snapshot;                 // resolved directory, with trailing '/'
  size_t tensor_count = 0;
  std::vector<std::string> config_errors;
  std::vector<std::string> config_warnings;
  MappingResult mapping;
  mqb::loader::QuantConfig quantization;

  bool ok() const { return config_errors.empty() && mapping.ok(); }
  std::string render_text() const;
  std::string render_json() const;
};

// `model_arg` is a snapshot directory or an <org>/<name> id in the local HF cache.
InspectionReport inspect_snapshot(const Descriptor& d, std::string_view model_arg);

struct GgufInspectionReport {
  Descriptor descriptor;
  std::string path;
  size_t tensor_count = 0;
  MappingResult mapping;
  bool ok() const { return mapping.ok(); }
  std::string render_text() const;
  std::string render_json() const;
};

// Injects GGUF tensor headers (names, GGML type names, dims) into the same descriptor role mapping.
GgufInspectionReport inspect_gguf_with_descriptor(const Descriptor& d, const std::string& gguf_path);

// Validates a checkpoint's config.json against the descriptor's identity/dimensions. Exposed for tests;
// `config` should be the parsed root object. Adds errors/warnings to the report.
void check_config(const Descriptor& d, const common::json::Value& config, std::vector<std::string>& errors,
                  std::vector<std::string>& warnings);

}  // namespace model::descriptor
