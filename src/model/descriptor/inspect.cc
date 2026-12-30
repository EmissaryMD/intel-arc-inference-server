#include "model/descriptor/inspect.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <optional>
#include <sstream>

#include "mqb/loader/checkpoint.h"
#include "mqb/loader/snapshot.h"

namespace model::descriptor {
namespace {

std::optional<uint64_t> number_from(const common::json::Value& config, std::initializer_list<const char*> keys) {
  const common::json::Value* place = &config;
  if (const auto* text = config.find("text_config"); text && text->is_object()) {
    for (const char* key : keys) {
      if (const auto* v = text->find(key); v && v->is_number()) {
        const double d = v->num();
        if (std::isfinite(d) && d >= 0 && std::floor(d) == d) return uint64_t(d);
      }
    }
  }
  for (const char* key : keys) {
    if (const auto* v = place->find(key); v && v->is_number()) {
      const double d = v->num();
      if (std::isfinite(d) && d >= 0 && std::floor(d) == d) return uint64_t(d);
    }
  }
  return std::nullopt;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (const unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) out += std::format("\\u{:04x}", unsigned(c));
        else out += char(c);
    }
  }
  return out;
}

std::string q(std::string_view s) { return "\"" + json_escape(s) + "\""; }

std::string arr(const std::vector<std::string>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + q(v[i]);
  return out + "]";
}

std::string arr_u64(const std::vector<uint64_t>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
  return out + "]";
}

}  // namespace

void check_config(const Descriptor& d, const common::json::Value& config, std::vector<std::string>& errors,
                  std::vector<std::string>& warnings) {
  if (!config.is_object()) {
    errors.push_back("checkpoint has no config object to validate against");
    return;
  }
  const auto get_string = [&](const char* key) -> std::optional<std::string> {
    if (const auto* v = config.find(key); v && v->is_string()) return v->str();
    if (const auto* text = config.find("text_config"); text && text->is_object()) {
      if (const auto* v = text->find(key); v && v->is_string()) return v->str();
    }
    return std::nullopt;
  };
  const auto check_dim = [&](const char* label, uint64_t want, std::initializer_list<const char*> keys,
                             bool required) {
    const auto have = number_from(config, keys);
    if (!have) {
      if (required) errors.push_back(std::string("config.json has no ") + label + " to check against");
      else warnings.push_back(std::string("config.json has no ") + label + "; descriptor value not checked");
      return;
    }
    if (*have != want)
      errors.push_back(std::string(label) + " mismatch: descriptor " + std::to_string(want) + ", config.json " +
                        std::to_string(*have));
  };

  if (const auto type = get_string("model_type"); !type) {
    errors.push_back("config.json has no model_type");
  } else if (*type != d.identity.model_type) {
    errors.push_back("model_type mismatch: descriptor '" + d.identity.model_type + "', config.json '" + *type + "'");
  }

  const auto* arch = config.find("architectures");
  if (!arch || !arch->is_array() || arch->arr().empty() || !arch->arr()[0].is_string()) {
    errors.push_back("config.json has no architectures[0]");
  } else {
    const std::string got = arch->arr()[0].str();
    if (std::ranges::find(d.identity.architectures, got) == d.identity.architectures.end())
      errors.push_back("architecture '" + got + "' is not one of the descriptor's architectures");
  }

  check_dim("hidden_size", d.dims.hidden_size, {"hidden_size", "dim"}, true);
  check_dim("num_hidden_layers", d.dims.num_hidden_layers, {"num_hidden_layers", "n_layers"}, true);
  check_dim("vocab_size", d.dims.vocab_size, {"vocab_size"}, true);
  if (d.dims.num_attention_heads)
    check_dim("num_attention_heads", *d.dims.num_attention_heads, {"num_attention_heads", "n_heads"}, false);
  if (d.dims.num_key_value_heads)
    check_dim("num_key_value_heads", *d.dims.num_key_value_heads, {"num_key_value_heads", "n_kv_heads"}, false);
  if (d.dims.head_dim) check_dim("head_dim", *d.dims.head_dim, {"head_dim"}, false);
  if (d.dims.intermediate_size)
    check_dim("intermediate_size", *d.dims.intermediate_size, {"intermediate_size"}, false);
  if (d.dims.num_experts)
    check_dim("num_experts", *d.dims.num_experts, {"num_experts", "num_local_experts", "n_routed_experts"}, false);
  if (d.dims.experts_per_token)
    check_dim("experts_per_token", *d.dims.experts_per_token,
              {"num_experts_per_tok", "experts_per_token", "top_k"}, false);
  if (d.dims.shared_experts)
    check_dim("shared_experts", *d.dims.shared_experts, {"shared_experts", "n_shared_experts"}, false);
  if (d.identity.context_length) {
    const auto max_pos = number_from(config, {"max_position_embeddings", "n_ctx", "seq_length"});
    if (!max_pos) {
      warnings.push_back("config.json has no max_position_embeddings; descriptor context_length not checked");
    } else if (*max_pos != *d.identity.context_length) {
      warnings.push_back("context_length mismatch: descriptor " + std::to_string(*d.identity.context_length) +
                         ", config.json " + std::to_string(*max_pos));
    }
  }
}

InspectionReport inspect_snapshot(const Descriptor& d, std::string_view model_arg) {
  InspectionReport report;
  report.descriptor = d;
  report.snapshot = mqb::loader::resolve_snapshot(std::string(model_arg));
  const auto checkpoint = mqb::loader::Checkpoint::open(report.snapshot);
  check_config(d, checkpoint->config(), report.config_errors, report.config_warnings);

  std::vector<TensorHeader> headers;
  headers.reserve(checkpoint->files().tensors().size());
  for (const auto& [name, info] : checkpoint->files().tensors())
    headers.push_back({name, info.dtype, info.shape});
  report.tensor_count = headers.size();
  report.mapping = map_tensors(d, headers);
  report.quantization = mqb::loader::parse_quant_config(checkpoint->config());
  for (const auto& e : report.quantization.errors)
    report.mapping.errors.push_back("quantization_config: " + e);
  for (const auto& n : report.quantization.notes)
    report.mapping.warnings.push_back("quantization_config: " + n);
  size_t quantized_roles = 0;
  for (RoleBinding& b : report.mapping.roles) {
    if (b.encoding != SourceEncoding::Gptq && b.encoding != SourceEncoding::FractionalInt4) continue;
    ++quantized_roles;
    if (b.encoding == SourceEncoding::Gptq && report.quantization.bits)
      b.source_bits = *report.quantization.bits;
    if (!report.quantization.exact_route) {
      b.exact_route = false;
      b.encoding_detail += " (quantization_config: " + report.quantization.summary() + ")";
    }
  }
  if (!report.quantization.exact_route && quantized_roles != 0)
    report.mapping.errors.push_back("quantization_config: " + report.quantization.summary() + " has no exact route for " +
                                    std::to_string(quantized_roles) + " quantized role(s)");
  if (report.quantization.method == mqb::loader::QuantMethod::None && quantized_roles != 0)
    report.mapping.warnings.push_back("quantization_config absent; quantized layout inferred from tensor suffixes");
  return report;
}

GgufInspectionReport inspect_gguf_with_descriptor(const Descriptor& d, const std::string& gguf_path) {
  GgufInspectionReport report;
  report.descriptor = d;
  report.path = gguf_path;
  const mqb::loader::GgufHeader header = mqb::loader::read_gguf_header(gguf_path);
  std::vector<TensorHeader> headers;
  headers.reserve(header.tensors.size());
  for (const mqb::loader::GgufTensor& t : header.tensors)
    headers.push_back({t.name, t.type_name, t.dims, TensorOrigin::Gguf});
  report.tensor_count = headers.size();
  report.mapping = map_tensors(d, headers);
  return report;
}

std::string GgufInspectionReport::render_text() const {
  std::string out;
  out += "gguf: " + path + "\n";
  out += "model: " + descriptor.identity.name + " (" + descriptor.identity.model_type + ")\n";
  size_t mapped = 0, non_exact = 0;
  std::map<std::string, size_t> encodings;
  for (const RoleBinding& b : mapping.roles) {
    mapped += b.tensors.size();
    encodings[std::string(encoding_name(b.encoding))]++;
    if (!b.exact_route) ++non_exact;
  }
  out += std::format("tensors: {} total, {} mapped, {} skipped, {} unknown\n", tensor_count, mapped,
                     mapping.skipped.size(), mapping.unknown.size());
  out += "roles:";
  for (const auto& [name, count] : encodings) out += std::format(" {}={}", name, count);
  out += "\n\nrole bindings:\n";
  for (const RoleBinding& b : mapping.roles) {
    out += std::format("  {:<34} <- {:<48} {} {}{}\n", b.role, b.pattern,
                       b.encoding_detail.empty() ? std::string(encoding_name(b.encoding)) : b.encoding_detail,
                       b.dtype, b.exact_route ? "" : " [NO EXACT ROUTE]");
    std::string files;
    for (const auto& [suffix, name] : b.tensors)
      files += std::format("{}{}={}", files.empty() ? "" : ", ", suffix.empty() ? "<exact>" : suffix, name);
    out += "      " + files + "\n";
  }
  if (!mapping.missing.empty()) {
    out += "\nmissing required roles:\n";
    for (const auto& m : mapping.missing) out += "  - " + m + "\n";
  }
  if (!mapping.unknown.empty()) {
    out += "\nunknown tensors:\n";
    for (const auto& u : mapping.unknown) out += "  - " + u.name + " (" + u.dtype + ")\n";
  }
  if (!mapping.skipped.empty()) {
    out += "\nskipped tensors:\n";
    for (const auto& s : mapping.skipped)
      out += "  - " + s.name + " (pattern " + s.pattern + ": " + s.reason + ")\n";
  }
  if (!mapping.errors.empty()) {
    out += "\nerrors:\n";
    for (const auto& e : mapping.errors) out += "  - " + e + "\n";
  }
  if (!mapping.warnings.empty()) {
    out += "\nwarnings:\n";
    for (const auto& w : mapping.warnings) out += "  - " + w + "\n";
  }
  out += std::format("\nresult: {} ({} non-exact role{})\n", ok() ? "OK" : "FAILED", non_exact,
                     non_exact == 1 ? "" : "s");
  return out;
}

std::string GgufInspectionReport::render_json() const {
  std::string out = "{\"gguf\":" + q(path) + ",\"model\":" + q(descriptor.identity.name) + ",\"ok\":" +
                    std::string(ok() ? "true" : "false") + ",\"tensors\":{\"total\":" +
                    std::to_string(tensor_count) + ",\"skipped\":" + std::to_string(mapping.skipped.size()) +
                    ",\"unknown\":" + std::to_string(mapping.unknown.size()) + "},\"missing\":" +
                    arr(mapping.missing) + ",\"errors\":" + arr(mapping.errors) + ",\"warnings\":" +
                    arr(mapping.warnings) + ",\"roles\":[";
  for (size_t i = 0; i < mapping.roles.size(); ++i) {
    const RoleBinding& b = mapping.roles[i];
    out += i ? "," : "";
    out += "{\"role\":" + q(b.role) + ",\"pattern\":" + q(b.pattern) + ",\"encoding\":" +
           q(encoding_name(b.encoding)) + ",\"detail\":" + q(b.encoding_detail) + ",\"dtype\":" + q(b.dtype) +
           ",\"exact_route\":" + std::string(b.exact_route ? "true" : "false") + ",\"tensors\":{";
    size_t k = 0;
    for (const auto& [suffix, name] : b.tensors) {
      out += k++ ? "," : "";
      out += q(suffix) + ":" + q(name);
    }
    out += "}}";
  }
  out += "],\"unknown\":[";
  for (size_t i = 0; i < mapping.unknown.size(); ++i) {
    const auto& u = mapping.unknown[i];
    out += i ? "," : "";
    out += "{\"name\":" + q(u.name) + ",\"dtype\":" + q(u.dtype) + "}";
  }
  out += "],\"skipped\":[";
  for (size_t i = 0; i < mapping.skipped.size(); ++i) {
    const auto& s = mapping.skipped[i];
    out += i ? "," : "";
    out += "{\"name\":" + q(s.name) + ",\"pattern\":" + q(s.pattern) + ",\"reason\":" + q(s.reason) + "}";
  }
  out += "]}\n";
  return out;
}

std::string InspectionReport::render_text() const {
  std::string out;
  out += "model: " + descriptor.identity.name + " (" + descriptor.identity.model_type + ")\n";
  out += "snapshot: " + snapshot + "\n";
  out += "schema: " + descriptor.schema + "\n";
  std::string pattern;
  for (const auto& seg : descriptor.layer_stack) {
    if (!pattern.empty()) pattern += " + ";
    pattern += seg.kind;
    if (seg.block) pattern += "[" + *seg.block + "]";
    pattern += " x" + std::to_string(seg.count);
  }
  out += std::format("layers: {} ({})\n", descriptor.dims.num_hidden_layers, pattern);
  std::string dims = std::format("hidden={} vocab={}", descriptor.dims.hidden_size, descriptor.dims.vocab_size);
  for (const auto& [name, value] : std::vector<std::pair<std::string, std::optional<uint32_t>>>{
           {"heads", descriptor.dims.num_attention_heads},
           {"kv_heads", descriptor.dims.num_key_value_heads},
           {"head_dim", descriptor.dims.head_dim},
           {"intermediate", descriptor.dims.intermediate_size},
           {"experts", descriptor.dims.num_experts},
           {"experts_per_token", descriptor.dims.experts_per_token},
           {"shared_experts", descriptor.dims.shared_experts}})
    if (value) dims += std::format(" {}={}", name, *value);
  out += "dimensions: " + dims + "\n";
  out += "quantization: " + quantization.summary() + "\n";

  std::map<std::string, size_t> encodings;
  size_t mapped = 0, non_exact = 0;
  for (const RoleBinding& b : mapping.roles) {
    mapped += b.tensors.size();
    encodings[std::string(encoding_name(b.encoding))]++;
    if (!b.exact_route) ++non_exact;
  }
  out += std::format("tensors: {} total, {} mapped, {} skipped, {} unknown\n", tensor_count, mapped,
                     mapping.skipped.size(), mapping.unknown.size());
  out += "roles:";
  for (const auto& [name, count] : encodings) out += std::format(" {}={}", name, count);
  out += "\n";

  out += "\nrole bindings:\n";
  for (const RoleBinding& b : mapping.roles) {
    out += std::format("  {:<34} <- {:<48} {} {}{}\n", b.role, b.pattern,
                       b.encoding_detail.empty() ? std::string(encoding_name(b.encoding)) : b.encoding_detail,
                       b.dtype,
                       b.exact_route ? "" : " [NO EXACT ROUTE]");
    std::string files;
    for (const auto& [suffix, name] : b.tensors)
      files += std::format("{}{}={}", files.empty() ? "" : ", ", suffix.empty() ? "<exact>" : suffix, name);
    out += "      " + files + "\n";
  }
  if (!mapping.missing.empty()) {
    out += "\nmissing required roles:\n";
    for (const auto& s : mapping.missing) out += "  - " + s + "\n";
  }
  if (!mapping.unknown.empty()) {
    out += "\nunknown tensors:\n";
    for (const auto& u : mapping.unknown) out += "  - " + u.name + " (" + u.dtype + ")\n";
  }
  if (!mapping.skipped.empty()) {
    out += "\nskipped tensors:\n";
    for (const auto& s : mapping.skipped)
      out += "  - " + s.name + " (pattern " + s.pattern + ": " + s.reason + ")\n";
  }
  if (!config_errors.empty()) {
    out += "\nconfig errors:\n";
    for (const auto& e : config_errors) out += "  - " + e + "\n";
  }
  if (!mapping.errors.empty()) {
    out += "\nerrors:\n";
    for (const auto& e : mapping.errors) out += "  - " + e + "\n";
  }
  if (!config_warnings.empty() || !mapping.warnings.empty()) {
    out += "\nwarnings:\n";
    for (const auto& w : config_warnings) out += "  - " + w + "\n";
    for (const auto& w : mapping.warnings) out += "  - " + w + "\n";
  }
  out += std::format("\nresult: {} ({} non-exact role{})\n", ok() ? "OK" : "FAILED", non_exact,
                     non_exact == 1 ? "" : "s");
  return out;
}

std::string InspectionReport::render_json() const {
  std::string out = "{";
  out += "\"schema\":" + q(descriptor.schema);
  out += ",\"model\":" + q(descriptor.identity.name);
  out += ",\"snapshot\":" + q(snapshot);
  out += ",\"ok\":" + std::string(ok() ? "true" : "false");
  out += ",\"tensors\":{\"total\":" + std::to_string(tensor_count) + ",\"skipped\":" +
         std::to_string(mapping.skipped.size()) + ",\"unknown\":" + std::to_string(mapping.unknown.size()) + "}";
  out += ",\"quantization\":{\"method\":" + q(mqb::loader::quant_method_name(quantization.method)) +
         ",\"raw_method\":" + q(quantization.raw_method) + ",\"exact_route\":" +
         std::string(quantization.exact_route ? "true" : "false") + ",\"summary\":" + q(quantization.summary()) + "}";
  out += ",\"config_errors\":" + arr(config_errors);
  out += ",\"config_warnings\":" + arr(config_warnings);
  out += ",\"missing\":" + arr(mapping.missing);
  out += ",\"errors\":" + arr(mapping.errors);
  out += ",\"warnings\":" + arr(mapping.warnings);
  out += ",\"roles\":[";
  for (size_t i = 0; i < mapping.roles.size(); ++i) {
    const RoleBinding& b = mapping.roles[i];
    out += i ? "," : "";
    out += "{\"role\":" + q(b.role) + ",\"pattern\":" + q(b.pattern);
    if (b.layer) out += ",\"layer\":" + std::to_string(*b.layer);
    out += ",\"encoding\":" + q(encoding_name(b.encoding));
    out += ",\"detail\":" + q(b.encoding_detail);
    out += ",\"dtype\":" + q(b.dtype);
    out += ",\"exact_route\":" + std::string(b.exact_route ? "true" : "false");
    out += ",\"shape\":" + arr_u64(b.shape);
    out += ",\"tensors\":{";
    size_t k = 0;
    for (const auto& [suffix, name] : b.tensors) {
      out += k++ ? "," : "";
      out += q(suffix) + ":" + q(name);
    }
    out += "}}";
  }
  out += "],\"unknown\":[";
  for (size_t i = 0; i < mapping.unknown.size(); ++i) {
    const auto& u = mapping.unknown[i];
    out += i ? "," : "";
    out += "{\"name\":" + q(u.name) + ",\"dtype\":" + q(u.dtype) + "}";
  }
  out += "],\"skipped\":[";
  for (size_t i = 0; i < mapping.skipped.size(); ++i) {
    const auto& s = mapping.skipped[i];
    out += i ? "," : "";
    out += "{\"name\":" + q(s.name) + ",\"pattern\":" + q(s.pattern) + ",\"reason\":" + q(s.reason) + "}";
  }
  out += "]}\n";
  return out;
}

}  // namespace model::descriptor
