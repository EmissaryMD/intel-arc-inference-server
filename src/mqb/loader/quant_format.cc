#include "mqb/loader/quant_format.h"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace mqb::loader {
namespace {

std::optional<uint32_t> opt_u32(const common::json::Value::Object& o, const char* key, std::vector<std::string>& errors) {
  const auto it = o.find(key);
  if (it == o.end() || it->second.is_null()) return std::nullopt;
  if (!it->second.is_number() || it->second.num() < 0 || it->second.num() > 1e9 ||
      double(uint32_t(it->second.num())) != it->second.num()) {
    errors.push_back(std::string("quantization_config.") + key + " is not a non-negative integer");
    return std::nullopt;
  }
  return uint32_t(it->second.num());
}

std::optional<bool> opt_bool(const common::json::Value::Object& o, const char* key, std::vector<std::string>& errors) {
  const auto it = o.find(key);
  if (it == o.end() || it->second.is_null()) return std::nullopt;
  if (!it->second.is_bool()) {
    errors.push_back(std::string("quantization_config.") + key + " is not a boolean");
    return std::nullopt;
  }
  return it->second.boolean();
}

std::optional<std::string> opt_string(const common::json::Value::Object& o, const char* key,
                                      std::vector<std::string>& errors) {
  const auto it = o.find(key);
  if (it == o.end() || it->second.is_null()) return std::nullopt;
  if (!it->second.is_string()) {
    errors.push_back(std::string("quantization_config.") + key + " is not a string");
    return std::nullopt;
  }
  return it->second.str();
}

std::string lower(std::string s) {
  std::ranges::transform(s, s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

}  // namespace

std::string_view quant_method_name(QuantMethod m) {
  switch (m) {
    case QuantMethod::None: return "none";
    case QuantMethod::Gptq: return "gptq";
    case QuantMethod::AutoRound: return "auto-round";
    case QuantMethod::Awq: return "awq";
    case QuantMethod::CompressedTensors: return "compressed-tensors";
    case QuantMethod::Fp8: return "fp8";
    case QuantMethod::Unknown: return "unknown";
  }
  return "unknown";
}

std::string QuantConfig::summary() const {
  if (method == QuantMethod::None && raw_method.empty()) return "none (no quantization_config)";
  std::string out = raw_method.empty() ? std::string(quant_method_name(method)) : raw_method;
  std::vector<std::string> parts;
  if (bits) parts.push_back("bits=" + std::to_string(*bits));
  if (group_size) parts.push_back("group_size=" + std::to_string(*group_size));
  if (sym) parts.push_back(std::string("sym=") + (*sym ? "true" : "false"));
  if (desc_act) parts.push_back(std::string("desc_act=") + (*desc_act ? "true" : "false"));
  if (!packing_format.empty()) parts.push_back("packing=" + packing_format);
  parts.push_back(std::string("exact_route=") + (exact_route ? "yes" : "no"));
  out += " (";
  for (size_t i = 0; i < parts.size(); ++i) out += (i ? ", " : "") + parts[i];
  out += ")";
  return out;
}

QuantConfig parse_quant_config(const common::json::Value& config) {
  QuantConfig out;
  if (!config.is_object()) return out;
  const common::json::Value* qc = nullptr;
  if (const auto it = config.find("quantization_config"); it && !it->is_null()) qc = it;
  if (!qc) {
    if (const auto text = config.find("text_config"); text && text->is_object()) {
      if (const auto it = text->find("quantization_config"); it && !it->is_null()) qc = it;
    }
  }
  if (!qc) return out;
  if (!qc->is_object()) {
    out.errors.push_back("quantization_config is not an object");
    out.recognized = false;
    out.exact_route = false;
    return out;
  }
  const auto& o = qc->obj();
  const auto raw = opt_string(o, "quant_method", out.errors);
  if (!raw) {
    if (out.errors.empty()) out.errors.push_back("quantization_config has no quant_method");
    out.method = QuantMethod::Unknown;
    out.recognized = false;
    out.exact_route = false;
    return out;
  }
  out.raw_method = *raw;
  const std::string method = lower(*raw);
  out.bits = opt_u32(o, "bits", out.errors);
  out.group_size = opt_u32(o, "group_size", out.errors);
  out.sym = opt_bool(o, "sym", out.errors);
  out.desc_act = opt_bool(o, "desc_act", out.errors);
  out.packing_format = opt_string(o, "packing_format", out.errors).value_or("");

  if (method == "gptq") {
    out.method = QuantMethod::Gptq;
  } else if (method == "auto-round" || method == "autoround") {
    out.method = QuantMethod::AutoRound;
  } else if (method == "awq") {
    out.method = QuantMethod::Awq;
  } else if (method == "compressed-tensors") {
    out.method = QuantMethod::CompressedTensors;
  } else if (method == "fp8" || method == "float8") {
    out.method = QuantMethod::Fp8;
  } else {
    out.method = QuantMethod::Unknown;
    out.recognized = false;
    out.exact_route = false;
    out.errors.push_back("unsupported quant_method '" + *raw + "'");
    return out;
  }

  if (out.bits && *out.bits != 3 && *out.bits != 4 && *out.bits != 8) {
    out.exact_route = false;
    out.notes.push_back("bits=" + std::to_string(*out.bits) + " has no exact route in the current engine");
  }
  if (out.method == QuantMethod::Gptq || out.method == QuantMethod::AutoRound) {
    if (out.method == QuantMethod::Gptq) {
      if (!out.packing_format.empty() && out.packing_format != "gptq" && out.packing_format != "auto_gptq") {
        out.exact_route = false;
        out.notes.push_back("gptq packing_format '" + out.packing_format + "' has no exact route");
      }
    } else {
      if (!out.packing_format.empty() && out.packing_format != "auto_round:auto_gptq") {
        out.exact_route = false;
        out.notes.push_back("auto-round packing_format '" + out.packing_format + "' has no exact route");
      }
    }
    if (out.group_size && *out.group_size != 64 && *out.group_size != 128) {
      out.exact_route = false;
      out.notes.push_back("group_size=" + std::to_string(*out.group_size) + " has no exact route (64 or 128 only)");
    }
    if (out.sym && !*out.sym) {
      out.exact_route = false;
      out.notes.push_back("asymmetric quantisation (sym=false) needs zero-point support");
    }
    if (out.desc_act && *out.desc_act) {
      out.exact_route = false;
      out.notes.push_back("desc_act/g_idx activation ordering needs graph-level channel handling (planned)");
    }
  } else if (out.method == QuantMethod::Awq) {
    out.exact_route = false;
    out.notes.push_back("AWQ packing/zero-point layout has no exact route yet (format adapter planned)");
  } else if (out.method == QuantMethod::CompressedTensors) {
    out.exact_route = false;
    out.notes.push_back("compressed-tensors has no exact route yet (format adapter planned)");
  } else if (out.method == QuantMethod::Fp8) {
    out.exact_route = false;
    out.notes.push_back("FP8 has no exact compute path on this build yet");
  }
  if (!out.errors.empty()) out.exact_route = false;
  return out;
}

}  // namespace mqb::loader
