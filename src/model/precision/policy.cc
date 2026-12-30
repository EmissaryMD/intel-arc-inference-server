#include "model/precision/policy.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <format>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "model/descriptor/schema.h"

namespace model::precision {
namespace {

std::string lower(std::string s) {
  std::ranges::transform(s, s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

bool has(std::string_view s, std::string_view needle) { return s.find(needle) != std::string_view::npos; }

[[noreturn]] void fail(std::string_view source, std::string_view path, const std::string& why) {
  throw std::runtime_error(std::string(source) + ": " + std::string(path) + ": " + why);
}

const common::json::Value& expect_object(const common::json::Value& v, std::string_view source, std::string_view path) {
  if (!v.is_object()) fail(source, path, "expected an object");
  return v;
}

void only_keys(const common::json::Value::Object& o, std::initializer_list<std::string_view> allowed,
               std::string_view source, std::string_view path) {
  for (const auto& [key, value] : o) {
    (void)value;
    bool ok = false;
    for (const std::string_view a : allowed)
      if (key == a) { ok = true; break; }
    if (!ok) fail(source, path.empty() ? key : std::string(path) + "." + key, "unknown key");
  }
}

std::optional<std::string> opt_string(const common::json::Value::Object& o, const char* key, std::string_view source,
                                      std::string_view path) {
  const auto it = o.find(key);
  if (it == o.end() || it->second.is_null()) return std::nullopt;
  if (!it->second.is_string() || it->second.str().empty())
    fail(source, std::string(path) + "." + key, "expected a non-empty string");
  return it->second.str();
}

std::optional<RoleKind> parse_role_kind(std::string_view s) {
  static constexpr std::pair<std::string_view, RoleKind> kKinds[] = {
      {"embedding", RoleKind::Embedding},     {"output_head", RoleKind::OutputHead},
      {"norm", RoleKind::Norm},               {"router", RoleKind::Router},
      {"state", RoleKind::State},             {"hyper_connection", RoleKind::HyperConnection},
      {"shared_expert", RoleKind::SharedExpert}, {"routed_expert", RoleKind::RoutedExpert},
      {"attention", RoleKind::Attention},     {"linear_attention", RoleKind::LinearAttention},
      {"mlp", RoleKind::Mlp},                 {"ple_ngram", RoleKind::PleNgram},
      {"vision", RoleKind::Vision},           {"audio", RoleKind::Audio},
      {"drafter", RoleKind::Drafter},         {"unknown", RoleKind::Unknown},
  };
  for (const auto& [name, kind] : kKinds)
    if (name == s) return kind;
  return std::nullopt;
}

bool glob_match(std::string_view pattern, std::string_view text) {
  size_t p = 0, t = 0, star = std::string_view::npos, match = 0;
  while (t < text.size()) {
    if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
      ++p, ++t;
    } else if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      match = t;
    } else if (star != std::string_view::npos) {
      p = star + 1;
      t = ++match;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') ++p;
  return p == pattern.size();
}

Precision source_precision_of(const model::descriptor::RoleBinding& b) {
  if (b.encoding == model::descriptor::SourceEncoding::Plain) {
    if (b.dtype == "BF16") return Precision::Bf16;
    if (b.dtype == "F16") return Precision::Fp16;
    if (b.dtype == "F32") return Precision::Fp32;
    return Precision::Unknown;
  }
  if (b.encoding == model::descriptor::SourceEncoding::Gptq ||
      b.encoding == model::descriptor::SourceEncoding::FractionalInt4) {
    switch (b.source_bits) {
      case 3: return Precision::Int3;
      case 8: return Precision::Int8;
      default: return Precision::Int4;
    }
  }
  return Precision::Unknown;
}

std::string json_q(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c;
    }
  }
  return out + "\"";
}

std::string json_arr(const std::vector<std::string>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + json_q(v[i]);
  return out + "]";
}

}  // namespace

std::string_view mode_name(Mode m) {
  switch (m) {
    case Mode::Preserve: return "preserve";
    case Mode::Auto: return "auto";
    case Mode::Hybrid: return "hybrid";
    case Mode::Strict: return "strict";
    case Mode::W4A16: return "w4a16";
    case Mode::W8A8: return "w8a8";
  }
  return "auto";
}

std::optional<Mode> parse_mode(std::string_view s) {
  if (s == "preserve") return Mode::Preserve;
  if (s == "auto") return Mode::Auto;
  if (s == "hybrid") return Mode::Hybrid;
  if (s == "strict") return Mode::Strict;
  if (s == "w4a16") return Mode::W4A16;
  if (s == "w8a8") return Mode::W8A8;
  return std::nullopt;
}

std::string_view precision_name(Precision p) {
  switch (p) {
    case Precision::Source: return "source";
    case Precision::Unknown: return "unknown";
    case Precision::Fp32: return "fp32";
    case Precision::Bf16: return "bf16";
    case Precision::Fp16: return "fp16";
    case Precision::Fp8: return "fp8";
    case Precision::Int8: return "int8";
    case Precision::Int4: return "int4";
    case Precision::Int3: return "int3";
  }
  return "unknown";
}

std::optional<Precision> parse_precision(std::string_view s) {
  if (s == "source") return Precision::Source;
  if (s == "fp32") return Precision::Fp32;
  if (s == "bf16") return Precision::Bf16;
  if (s == "fp16") return Precision::Fp16;
  if (s == "fp8") return Precision::Fp8;
  if (s == "int8") return Precision::Int8;
  if (s == "int4") return Precision::Int4;
  if (s == "int3") return Precision::Int3;
  return std::nullopt;
}

int precision_rank(Precision p) {
  switch (p) {
    case Precision::Source:
    case Precision::Unknown: return -1;
    case Precision::Int3: return 3;
    case Precision::Int4: return 4;
    case Precision::Int8:
    case Precision::Fp8: return 8;
    case Precision::Bf16:
    case Precision::Fp16: return 16;
    case Precision::Fp32: return 32;
  }
  return -1;
}

bool is_quantized_precision(Precision p) {
  return p == Precision::Fp8 || p == Precision::Int8 || p == Precision::Int4 || p == Precision::Int3;
}

std::string_view kv_cache_name(KvCache k) {
  switch (k) {
    case KvCache::Source: return "source";
    case KvCache::Bf16: return "bf16";
    case KvCache::Int8: return "int8";
    case KvCache::Fp8: return "fp8";
  }
  return "bf16";
}

std::optional<KvCache> parse_kv_cache(std::string_view s) {
  if (s == "source") return KvCache::Source;
  if (s == "bf16") return KvCache::Bf16;
  if (s == "int8") return KvCache::Int8;
  if (s == "fp8") return KvCache::Fp8;
  return std::nullopt;
}

std::string_view role_kind_name(RoleKind k) {
  switch (k) {
    case RoleKind::Embedding: return "embedding";
    case RoleKind::OutputHead: return "output_head";
    case RoleKind::Norm: return "norm";
    case RoleKind::Router: return "router";
    case RoleKind::State: return "state";
    case RoleKind::HyperConnection: return "hyper_connection";
    case RoleKind::SharedExpert: return "shared_expert";
    case RoleKind::RoutedExpert: return "routed_expert";
    case RoleKind::Attention: return "attention";
    case RoleKind::LinearAttention: return "linear_attention";
    case RoleKind::Mlp: return "mlp";
    case RoleKind::PleNgram: return "ple_ngram";
    case RoleKind::Vision: return "vision";
    case RoleKind::Audio: return "audio";
    case RoleKind::Drafter: return "drafter";
    case RoleKind::Unknown: return "unknown";
  }
  return "unknown";
}

RoleKind classify_role(std::string_view role) {
  const std::string r = lower(std::string(role));
  if (has(r, "ple") || has(r, "ngram") || has(r, "n_gram")) return RoleKind::PleNgram;
  if (has(r, "lm_head") || has(r, "output_head") || has(r, "classifier")) return RoleKind::OutputHead;
  if (has(r, "embed")) return RoleKind::Embedding;
  if (has(r, "norm")) return RoleKind::Norm;
  if (has(r, "conv1d") || has(r, "a_log") || has(r, "dt_bias") || has(r, "state")) return RoleKind::State;
  if (has(r, "router") || has(r, "moe_gate") || has(r, "moe.gate")) return RoleKind::Router;
  if (has(r, "hyper") || has(r, "hc_") || has(r, "hc.")) return RoleKind::HyperConnection;
  if (has(r, "drafter") || has(r, "mtp") || has(r, "dspine") || has(r, "dflash") || has(r, "dspark"))
    return RoleKind::Drafter;
  if (has(r, "visual") || has(r, "vision") || has(r, "tower")) return RoleKind::Vision;
  if (has(r, "audio") || has(r, "sound")) return RoleKind::Audio;
  if (has(r, "shared_expert")) return RoleKind::SharedExpert;
  if (has(r, "expert")) return RoleKind::RoutedExpert;
  if (has(r, "linear_attn") || has(r, "linear_attention") || has(r, "gdn") || has(r, "delta"))
    return RoleKind::LinearAttention;
  if (has(r, "attn") || has(r, "attention") || has(r, "q_proj") || has(r, "k_proj") || has(r, "v_proj") ||
      has(r, "o_proj") || has(r, "qkv"))
    return RoleKind::Attention;
  if (has(r, "mlp") || has(r, "gate_proj") || has(r, "up_proj") || has(r, "down_proj")) return RoleKind::Mlp;
  return RoleKind::Unknown;
}

RoleProfile role_profile(RoleKind k) {
  switch (k) {
    case RoleKind::Embedding: return {Precision::Bf16, Precision::Bf16, Precision::Bf16, true};
    case RoleKind::OutputHead: return {Precision::Int8, Precision::Fp32, Precision::Fp32, true};
    case RoleKind::Norm: return {Precision::Fp32, Precision::Fp32, Precision::Fp32, true};
    case RoleKind::Router: return {Precision::Bf16, Precision::Fp32, Precision::Fp32, true};
    case RoleKind::State: return {Precision::Fp32, Precision::Fp32, Precision::Fp32, true};
    case RoleKind::HyperConnection: return {Precision::Int8, Precision::Bf16, Precision::Bf16, true};
    case RoleKind::PleNgram: return {Precision::Int8, Precision::Bf16, Precision::Bf16, true};
    case RoleKind::SharedExpert: return {Precision::Int4, Precision::Int8, Precision::Bf16, false};
    case RoleKind::RoutedExpert: return {Precision::Int3, Precision::Int8, Precision::Bf16, false};
    case RoleKind::Attention:
    case RoleKind::LinearAttention:
    case RoleKind::Mlp:
    case RoleKind::Vision:
    case RoleKind::Audio:
    case RoleKind::Drafter:
    case RoleKind::Unknown: return {Precision::Int4, Precision::Int8, Precision::Bf16, false};
  }
  return {Precision::Int4, Precision::Int8, Precision::Bf16, false};
}

PrecisionPolicy default_policy() { return {}; }

PrecisionPolicy parse_policy(std::string_view text, std::string_view source) {
  PrecisionPolicy p;
  p.source = std::string(source);
  const std::string json = model::descriptor::strip_comments(text, source);
  common::json::Value root;
  try {
    root = common::json::parse(json);
  } catch (const std::exception& e) {
    fail(source, "<file>", std::string("JSON parse failed: ") + e.what());
  }
  const auto& o = expect_object(root, source, "").obj();
  only_keys(o, {"schema", "mode", "kv_cache", "state", "overrides"}, source, "");
  const auto sit = o.find("schema");
  if (sit == o.end() || !sit->second.is_string()) fail(source, "schema", "missing required string");
  if (sit->second.str() != kPolicySchema)
    fail(source, "schema", "unsupported schema '" + sit->second.str() + "', expected '" + std::string(kPolicySchema) + "'");
  p.schema = sit->second.str();

  if (const auto mode = opt_string(o, "mode", source, "")) {
    const auto m = parse_mode(*mode);
    if (!m) fail(source, "mode", "unknown mode '" + *mode + "'");
    p.mode = *m;
  }
  if (const auto kv = opt_string(o, "kv_cache", source, "")) {
    const auto k = parse_kv_cache(*kv);
    if (!k) fail(source, "kv_cache", "unknown KV cache precision '" + *kv + "'");
    p.kv = *k;
  }
  if (const auto state = opt_string(o, "state", source, "")) {
    if (*state != "fp32") fail(source, "state", "state precision must be fp32");
    p.state = Precision::Fp32;
  }
  if (const auto it = o.find("overrides"); it != o.end() && !it->second.is_null()) {
    if (!it->second.is_array()) fail(source, "overrides", "expected an array");
    for (size_t i = 0; i < it->second.arr().size(); ++i) {
      const std::string path = "overrides[" + std::to_string(i) + "]";
      const auto& oo = expect_object(it->second.arr()[i], source, path).obj();
      only_keys(oo, {"role", "kind", "weight", "compute", "reason"}, source, path);
      Override ov;
      ov.role_pattern = opt_string(oo, "role", source, path);
      if (const auto kind = opt_string(oo, "kind", source, path)) {
        const auto k = parse_role_kind(*kind);
        if (!k) fail(source, path + ".kind", "unknown role kind '" + *kind + "'");
        ov.kind = *k;
      }
      if (!ov.role_pattern && !ov.kind) fail(source, path, "needs a role pattern, a kind, or both");
      if (const auto w = opt_string(oo, "weight", source, path)) {
        const auto pr = parse_precision(*w);
        if (!pr) fail(source, path + ".weight", "unknown precision '" + *w + "'");
        ov.weight = *pr;
      }
      if (const auto c = opt_string(oo, "compute", source, path)) {
        const auto pr = parse_precision(*c);
        if (!pr) fail(source, path + ".compute", "unknown precision '" + *c + "'");
        if (*pr == Precision::Source) fail(source, path + ".compute", "'source' is not a compute precision");
        ov.compute = *pr;
      }
      if (!ov.weight && !ov.compute) fail(source, path, "needs weight and/or compute");
      ov.reason = opt_string(oo, "reason", source, path).value_or("");
      p.overrides.push_back(std::move(ov));
    }
  }
  return p;
}

PrecisionPolicy read_policy_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open precision policy " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse_policy(ss.str(), path.string());
}

std::string_view selection_name(Selection s) {
  switch (s) {
    case Selection::Default: return "default";
    case Selection::Mode: return "mode";
    case Selection::Override: return "override";
  }
  return "default";
}

PrecisionResolution resolve_precision(const PrecisionPolicy& policy, const model::descriptor::MappingResult& mapping) {
  PrecisionResolution out;
  out.mode = policy.mode;
  out.kv = policy.kv;
  out.state = policy.state;
  std::vector<bool> override_matched(policy.overrides.size(), false);

  for (const model::descriptor::RoleBinding& b : mapping.roles) {
    RoleResolution r;
    r.role = b.role;
    r.kind = classify_role(b.role);
    r.source_precision = source_precision_of(b);
    r.profile = role_profile(r.kind);
    r.protected_role = r.profile.protected_role;

    const bool plain_float_source = r.source_precision == Precision::Bf16 || r.source_precision == Precision::Fp16 ||
                                    r.source_precision == Precision::Fp32;
    const bool work_role = !r.profile.protected_role;

    switch (policy.mode) {
      case Mode::Preserve:
      case Mode::Auto:
      case Mode::Hybrid:
        r.weight = (r.kind == RoleKind::Norm || r.kind == RoleKind::State) ? Precision::Fp32 : Precision::Source;
        r.weight_selected_by = Selection::Mode;
        r.compute = r.profile.default_compute;
        r.compute_selected_by = Selection::Default;
        break;
      case Mode::Strict:
        r.weight = (r.kind == RoleKind::Norm || r.kind == RoleKind::Router || r.kind == RoleKind::State ||
                    r.kind == RoleKind::OutputHead)
                       ? Precision::Fp32
                       : Precision::Bf16;
        r.compute = r.weight;
        r.weight_selected_by = Selection::Mode;
        r.compute_selected_by = Selection::Mode;
        break;
      case Mode::W4A16:
        r.weight = r.kind == RoleKind::Norm || r.kind == RoleKind::State ? Precision::Fp32 : Precision::Source;
        if (work_role && plain_float_source) r.weight = Precision::Int4;
        r.weight_selected_by = Selection::Mode;
        r.compute = (r.kind == RoleKind::Norm || r.kind == RoleKind::Router || r.kind == RoleKind::State ||
                     r.kind == RoleKind::OutputHead)
                        ? Precision::Fp32
                        : Precision::Bf16;
        r.compute_selected_by = Selection::Default;
        break;
      case Mode::W8A8:
        r.weight = r.kind == RoleKind::Norm || r.kind == RoleKind::State ? Precision::Fp32 : Precision::Source;
        if (work_role && plain_float_source) r.weight = Precision::Int8;
        r.weight_selected_by = Selection::Mode;
        if (!r.protected_role) {
          r.compute = Precision::Int8;
          r.compute_selected_by = Selection::Mode;
        } else {
          r.compute = r.profile.default_compute;
          r.compute_selected_by = Selection::Default;
        }
        break;
    }

    for (size_t i = 0; i < policy.overrides.size(); ++i) {
      const Override& ov = policy.overrides[i];
      if (ov.role_pattern && !glob_match(*ov.role_pattern, r.role)) continue;
      if (ov.kind && *ov.kind != r.kind) continue;
      override_matched[i] = true;
      if (ov.weight) {
        r.weight = *ov.weight;
        r.weight_selected_by = Selection::Override;
        if (!ov.reason.empty()) r.override_reason = ov.reason;
      }
      if (ov.compute) {
        r.compute = *ov.compute;
        r.compute_selected_by = Selection::Override;
        if (!ov.reason.empty()) r.override_reason = ov.reason;
      }
    }

    r.resolved_weight = r.weight == Precision::Source ? r.source_precision : r.weight;
    if (r.source_precision != Precision::Unknown && r.resolved_weight != Precision::Unknown) {
      r.source_changed = r.resolved_weight != r.source_precision;
      r.quantized_from_plain = plain_float_source && is_quantized_precision(r.resolved_weight);
      const bool source_quantized = is_quantized_precision(r.source_precision);
      r.lossy_transform = r.quantized_from_plain ||
                          (source_quantized && r.resolved_weight != r.source_precision);
    }

    // Floors: explicit/derived choices below the role floor are errors; Source below the floor is preserved but
    // recorded so a caller can see the checkpoint was already below the policy's floor.
    if (r.resolved_weight != Precision::Unknown &&
        precision_rank(r.resolved_weight) < precision_rank(r.profile.weight_floor)) {
      if (r.weight == Precision::Source) {
        r.source_below_floor = true;
        out.warnings.push_back("role '" + r.role + "': source precision " +
                               std::string(precision_name(r.source_precision)) + " is below the " +
                               std::string(role_kind_name(r.kind)) + " weight floor " +
                               std::string(precision_name(r.profile.weight_floor)) + " and is preserved");
      } else {
        out.errors.push_back("role '" + r.role + "': weight precision " +
                             std::string(precision_name(r.resolved_weight)) + " is below the " +
                             std::string(role_kind_name(r.kind)) + " weight floor " +
                             std::string(precision_name(r.profile.weight_floor)));
      }
    }
    if (precision_rank(r.compute) < precision_rank(r.profile.compute_floor))
      out.errors.push_back("role '" + r.role + "': compute precision " + std::string(precision_name(r.compute)) +
                           " is below the " + std::string(role_kind_name(r.kind)) + " compute floor " +
                           std::string(precision_name(r.profile.compute_floor)));
    if (r.lossy_transform)
      out.warnings.push_back("role '" + r.role + "': source " + std::string(precision_name(r.source_precision)) +
                             " -> " + std::string(precision_name(r.resolved_weight)) +
                             (r.quantized_from_plain ? " quantizes a plain source at load" : " transforms a quantized source"));
    out.roles.push_back(std::move(r));
  }

  for (size_t i = 0; i < policy.overrides.size(); ++i)
    if (!override_matched[i])
      out.warnings.push_back("overrides[" + std::to_string(i) + "] matched no role" +
                             (policy.overrides[i].role_pattern ? " (pattern '" + *policy.overrides[i].role_pattern + "')" : ""));
  return out;
}

std::string render_precision_text(const PrecisionResolution& r) {
  std::string out;
  out += "precision policy: mode=" + std::string(mode_name(r.mode)) + " kv_cache=" +
         std::string(kv_cache_name(r.kv)) + " state=" + std::string(precision_name(r.state)) + "\n";
  out += "precision roles:\n";
  for (const RoleResolution& x : r.roles) {
    std::string flags;
    if (x.protected_role) flags += "protected ";
    if (x.source_changed) flags += "changed ";
    if (x.quantized_from_plain) flags += "quantized-from-plain ";
    if (x.lossy_transform) flags += "lossy-transform ";
    if (x.source_below_floor) flags += "source-below-floor ";
    if (!x.override_reason.empty()) flags += "reason=\"" + x.override_reason + "\" ";
    out += std::format("  {:<42} {:<18} source={:<8} weight={:<8} ({:<8}) compute={:<6} ({:<8}) {}\n", x.role,
                       role_kind_name(x.kind), precision_name(x.source_precision),
                       precision_name(x.resolved_weight), selection_name(x.weight_selected_by),
                       precision_name(x.compute), selection_name(x.compute_selected_by), flags);
  }
  if (!r.errors.empty()) {
    out += "\nprecision errors:\n";
    for (const auto& e : r.errors) out += "  - " + e + "\n";
  }
  if (!r.warnings.empty()) {
    out += "\nprecision warnings:\n";
    for (const auto& w : r.warnings) out += "  - " + w + "\n";
  }
  out += std::format("\nprecision result: {}\n", r.ok() ? "OK" : "FAILED");
  return out;
}

std::string render_precision_json(const PrecisionResolution& r) {
  std::string out = "{\"mode\":" + json_q(mode_name(r.mode)) + ",\"kv_cache\":" + json_q(kv_cache_name(r.kv)) +
                    ",\"state\":" + json_q(precision_name(r.state)) + ",\"ok\":" +
                    std::string(r.ok() ? "true" : "false") + ",\"errors\":" + json_arr(r.errors) +
                    ",\"warnings\":" + json_arr(r.warnings) + ",\"roles\":[";
  for (size_t i = 0; i < r.roles.size(); ++i) {
    const RoleResolution& x = r.roles[i];
    out += i ? "," : "";
    out += "{\"role\":" + json_q(x.role) + ",\"kind\":" + json_q(role_kind_name(x.kind)) + ",\"source\":" +
           json_q(precision_name(x.source_precision)) + ",\"weight\":" + json_q(precision_name(x.resolved_weight)) +
           ",\"weight_choice\":" + json_q(precision_name(x.weight)) + ",\"compute\":" +
           json_q(precision_name(x.compute)) + ",\"weight_by\":" + json_q(selection_name(x.weight_selected_by)) +
           ",\"compute_by\":" + json_q(selection_name(x.compute_selected_by)) + ",\"protected\":" +
           std::string(x.protected_role ? "true" : "false") + ",\"source_changed\":" +
           std::string(x.source_changed ? "true" : "false") + ",\"quantized_from_plain\":" +
           std::string(x.quantized_from_plain ? "true" : "false") + ",\"lossy_transform\":" +
           std::string(x.lossy_transform ? "true" : "false") + ",\"source_below_floor\":" +
           std::string(x.source_below_floor ? "true" : "false") + "}";
  }
  out += "]}";
  return out;
}

}  // namespace model::precision
