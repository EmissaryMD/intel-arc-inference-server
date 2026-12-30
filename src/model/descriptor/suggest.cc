#include "model/descriptor/suggest.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>

#include "mqb/loader/checkpoint.h"
#include "mqb/loader/gguf.h"
#include "mqb/loader/snapshot.h"
#include "model/descriptor/mapping.h"

namespace model::descriptor {
namespace {

std::string base_name(std::string dir) {
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  const size_t slash = dir.rfind('/');
  return slash == std::string::npos ? dir : dir.substr(slash + 1);
}

std::optional<uint64_t> cfg_number(const common::json::Value& config, std::initializer_list<const char*> keys) {
  if (!config.is_object()) return std::nullopt;
  if (const auto* text = config.find("text_config"); text && text->is_object()) {
    for (const char* key : keys) {
      if (const auto* v = text->find(key); v && v->is_number()) {
        const double d = v->num();
        if (std::isfinite(d) && d >= 0 && std::floor(d) == d) return uint64_t(d);
      }
    }
  }
  for (const char* key : keys) {
    if (const auto* v = config.find(key); v && v->is_number()) {
      const double d = v->num();
      if (std::isfinite(d) && d >= 0 && std::floor(d) == d) return uint64_t(d);
    }
  }
  return std::nullopt;
}

std::string jq(std::string_view s) {
  std::string out = "\"";
  for (const unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) out += std::format("\\u{:04x}", unsigned(c));
        else out += char(c);
    }
  }
  return out + "\"";
}

std::vector<std::string> split_dots(const std::string& s) {
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= s.size()) {
    const size_t dot = s.find('.', start);
    if (dot == std::string::npos) {
      parts.push_back(s.substr(start));
      break;
    }
    parts.push_back(s.substr(start, dot - start));
    start = dot + 1;
  }
  return parts;
}

std::string join_dots(const std::vector<std::string>& parts, size_t from, size_t to) {
  std::string out;
  for (size_t i = from; i < to; ++i) out += (i == from ? "" : ".") + parts[i];
  return out;
}

bool all_digits(std::string_view s) {
  if (s.empty()) return false;
  for (const unsigned char c : s) if (!std::isdigit(c)) return false;
  return true;
}

bool has_suffix(const std::string& name, const std::string& suffix, std::string& base) {
  if (suffix.empty()) return false;
  if (name.size() > suffix.size() && name.ends_with(suffix)) {
    base = name.substr(0, name.size() - suffix.size());
    return true;
  }
  return false;
}

std::string strip_known_suffix(const std::string& name) {
  for (const std::string& suffix : known_suffixes()) {
    std::string base;
    if (has_suffix(name, suffix, base)) return base;
  }
  return name;
}

struct BaseInfo {
  std::optional<std::string> dtype;
  std::optional<std::vector<uint64_t>> shape;   // from plain .weight / exact tensor
};

bool is_skipped_prefix(const std::string& base, std::string& prefix) {
  static const std::vector<std::string> kPrefixes{
      "model.visual", "visual", "vision_tower", "model.vision_tower", "multi_modal_projector",
      "model.multi_modal_projector", "mtp", "drafter", "audio_tower", "model.audio_tower",
  };
  for (const std::string& p : kPrefixes) {
    if (base == p || (base.size() > p.size() && base.starts_with(p) && base[p.size()] == '.')) {
      prefix = p;
      return true;
    }
  }
  return false;
}

struct LayerGroup {
  std::string role_template;
  std::string pattern_template;
  std::string rest;
  std::vector<std::string> shape;
  std::set<uint32_t> layers;
};

}  // namespace

std::string render_jsonc(const Descriptor& d, const std::vector<std::string>& warnings,
                         std::string_view source) {
  std::string out = "{\n";
  out += "  // Generated descriptor draft by `b70-inspect --suggest`; review before use.\n";
  out += "  // Source: " + std::string(source) + "\n";
  for (const std::string& w : warnings) out += "  // warning: " + w + "\n";
  out += "  \"schema\": " + jq(d.schema) + ",\n";
  out += "  \"identity\": {\n";
  out += "    \"name\": " + jq(d.identity.name) + ",\n";
  out += "    \"model_type\": " + jq(d.identity.model_type) + ",\n";
  out += "    \"architectures\": [";
  for (size_t i = 0; i < d.identity.architectures.size(); ++i)
    out += (i ? ", " : "") + jq(d.identity.architectures[i]);
  out += "]";
  if (d.identity.context_length) out += ",\n    \"context_length\": " + std::to_string(*d.identity.context_length);
  out += "\n  },\n";
  out += "  \"dimensions\": {\n";
  out += "    \"hidden_size\": " + std::to_string(d.dims.hidden_size) + ",\n";
  out += "    \"num_hidden_layers\": " + std::to_string(d.dims.num_hidden_layers) + ",\n";
  out += "    \"vocab_size\": " + std::to_string(d.dims.vocab_size);
  const auto add_dim = [&](const char* name, const std::optional<uint32_t>& v) {
    if (v) out += std::string(",\n    \"") + name + "\": " + std::to_string(*v);
  };
  add_dim("num_attention_heads", d.dims.num_attention_heads);
  add_dim("num_key_value_heads", d.dims.num_key_value_heads);
  add_dim("head_dim", d.dims.head_dim);
  add_dim("intermediate_size", d.dims.intermediate_size);
  add_dim("num_experts", d.dims.num_experts);
  add_dim("experts_per_token", d.dims.experts_per_token);
  add_dim("shared_experts", d.dims.shared_experts);
  out += "\n  },\n";
  out += "  \"layer_stack\": [";
  for (size_t i = 0; i < d.layer_stack.size(); ++i) {
    const LayerSegment& s = d.layer_stack[i];
    out += i ? ",\n    " : "\n    ";
    out += "{\"kind\": " + jq(s.kind);
    if (s.block) out += ", \"block\": " + jq(*s.block);
    out += ", \"count\": " + std::to_string(s.count) + "}";
  }
  out += "\n  ],\n";
  out += "  \"roles\": [";
  for (size_t i = 0; i < d.roles.size(); ++i) {
    const RoleSpec& r = d.roles[i];
    out += i ? ",\n    " : "\n    ";
    out += "{\"role\": " + jq(r.role) + ", \"pattern\": " + jq(r.pattern);
    if (!r.required) out += ", \"required\": false";
    if (!r.shape.empty()) {
      out += ", \"shape\": [";
      for (size_t k = 0; k < r.shape.size(); ++k) out += (k ? ", " : "") + jq(r.shape[k]);
      out += "]";
    }
    out += "}";
  }
  out += "\n  ]";
  if (!d.skip.empty()) {
    out += ",\n  \"skip\": [";
    for (size_t i = 0; i < d.skip.size(); ++i) {
      const SkipSpec& s = d.skip[i];
      out += i ? ",\n    " : "\n    ";
      out += "{\"pattern\": " + jq(s.pattern) + ", \"reason\": " + jq(s.reason) + "}";
    }
    out += "\n  ]";
  }
  out += "\n}\n";
  return out;
}

DescriptorDraft suggest_descriptor(std::string_view model_arg) {
  DescriptorDraft draft;
  draft.descriptor.source = "descriptor draft";
  const std::string dir = mqb::loader::resolve_snapshot(std::string(model_arg));
  const auto checkpoint = mqb::loader::Checkpoint::open(dir);
  const common::json::Value& config = checkpoint->config();
  if (!config.is_object()) throw std::runtime_error(dir + " has no config.json object to infer a descriptor from");

  auto warn = [&](std::string w) { draft.warnings.push_back(std::move(w)); };
  auto dim = [&](std::initializer_list<const char*> keys) {
    const auto n = cfg_number(config, keys);
    return n ? uint32_t(*n) : 0u;
  };

  Descriptor& d = draft.descriptor;
  d.schema = std::string(kSchema);
  d.identity.name = base_name(dir);
  if (const auto* mt = config.find("model_type"); mt && mt->is_string() && !mt->str().empty()) {
    d.identity.model_type = mt->str();
  } else {
    d.identity.model_type = "unknown";
    warn("config.json has no model_type; descriptor identity.model_type is 'unknown'");
  }
  if (const auto* arch = config.find("architectures"); arch && arch->is_array()) {
    for (const auto& a : arch->arr())
      if (a.is_string() && !a.str().empty()) d.identity.architectures.push_back(a.str());
  }
  if (d.identity.architectures.empty()) {
    d.identity.architectures.push_back("UnknownForCausalLM");
    warn("config.json has no architectures; descriptor uses a placeholder architecture list");
  }
  const uint32_t hidden = dim({"hidden_size", "dim"});
  const uint32_t layers = dim({"num_hidden_layers", "n_layers"});
  const uint32_t vocab = dim({"vocab_size"});
  if (hidden == 0 || layers == 0 || vocab == 0)
    throw std::runtime_error("config.json lacks hidden_size/num_hidden_layers/vocab_size; cannot infer dimensions");
  d.dims.hidden_size = hidden;
  d.dims.num_hidden_layers = layers;
  d.dims.vocab_size = vocab;
  auto opt_dim = [&](std::initializer_list<const char*> keys) -> std::optional<uint32_t> {
    const auto n = cfg_number(config, keys);
    return n && *n > 0 ? std::optional<uint32_t>(uint32_t(*n)) : std::nullopt;
  };
  d.dims.num_attention_heads = opt_dim({"num_attention_heads", "n_heads"});
  d.dims.num_key_value_heads = opt_dim({"num_key_value_heads", "n_kv_heads"});
  d.dims.head_dim = opt_dim({"head_dim"});
  d.dims.intermediate_size = opt_dim({"intermediate_size"});
  d.dims.num_experts = opt_dim({"num_experts", "num_local_experts", "n_routed_experts"});
  d.dims.experts_per_token = opt_dim({"num_experts_per_tok", "experts_per_token", "top_k"});
  d.dims.shared_experts = opt_dim({"shared_experts", "n_shared_experts"});
  if (const auto ctx = cfg_number(config, {"max_position_embeddings", "n_ctx", "seq_length"})) d.identity.context_length = ctx;

  // Parse headers: collect bases and plain shapes.
  std::map<std::string, BaseInfo> bases;
  for (const auto& [name, info] : checkpoint->files().tensors()) {
    const std::string base = strip_known_suffix(name);
    BaseInfo& b = bases[base];
    if (name == base || name == base + ".weight") {
      b.dtype = info.dtype;
      b.shape = info.shape;
    }
  }

  std::map<std::string, std::string> skip_reasons;
  std::map<std::string, LayerGroup> groups;
  std::map<std::string, RoleSpec> fixed_roles;
  std::vector<std::optional<std::pair<std::string, std::optional<std::string>>>> layer_kinds(layers);
  std::set<uint32_t> layers_seen;

  for (const auto& [base, info] : bases) {
    std::string prefix;
    if (is_skipped_prefix(base, prefix)) {
      skip_reasons.try_emplace(prefix, "inferred tower/auxiliary subtree; review whether it is needed");
      continue;
    }
    // Fixed roles common to HF exports.
    const auto add_fixed = [&](const std::string& role, const std::string& pattern, std::vector<std::string> shape) {
      RoleSpec r;
      r.role = role;
      r.pattern = pattern;
      if (!shape.empty() && info.shape && info.shape->size() == shape.size()) {
        bool matches = true;
        for (size_t i = 0; i < shape.size(); ++i) {
          uint64_t want = 0;
          if (shape[i] == "vocab_size") want = vocab;
          else if (shape[i] == "hidden_size") want = hidden;
          else { matches = false; break; }
          if ((*info.shape)[i] != want) { matches = false; break; }
        }
        if (matches) r.shape = std::move(shape);
      }
      fixed_roles.try_emplace(role, std::move(r));
    };
    if (base == "model.embed_tokens" || base == "embed_tokens" || base == "model.embed_in" || base == "embed_in") {
      add_fixed("embedding", base, {"vocab_size", "hidden_size"});
      continue;
    }
    if (base == "lm_head") {
      add_fixed("lm_head", base, {"vocab_size", "hidden_size"});
      continue;
    }
    if (base == "model.norm" || base == "norm" || base == "model.final_layernorm" || base == "final_layernorm" ||
        base == "transformer.ln_f") {
      add_fixed("final_norm", base, {"hidden_size"});
      continue;
    }

    // A numeric segment below the layer count identifies a per-layer tensor.
    const auto parts = split_dots(base);
    std::optional<size_t> number_at;
    std::optional<uint32_t> layer_index;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (all_digits(parts[i])) {
        const uint64_t n = std::stoull(parts[i]);
        if (n < layers) {
          number_at = i;
          layer_index = uint32_t(n);
          break;
        }
      }
    }
    if (number_at && layer_index) {
      const std::string prefix_name = join_dots(parts, 0, *number_at);
      const std::string rest = join_dots(parts, *number_at + 1, parts.size());
      if (rest.empty()) continue;
      const std::string pattern = prefix_name + ".{layer}." + rest;
      const std::string role = "layer.{layer}." + rest;
      LayerGroup& g = groups[pattern];
      g.role_template = role;
      g.pattern_template = pattern;
      g.rest = rest;
      if (g.shape.empty() && info.shape && info.shape->size() == 1 && (*info.shape)[0] == hidden &&
          (rest.find("norm") != std::string::npos || rest.find("ln") != std::string::npos))
        g.shape = {"hidden_size"};
      g.layers.insert(*layer_index);
      layers_seen.insert(*layer_index);

      // Layer-kind hint from attention projection names. MLP-only tensors do not decide a layer kind.
      std::optional<std::pair<std::string, std::optional<std::string>>> kind;
      if (rest.find("linear_attn") != std::string::npos || rest.find("delta_attn") != std::string::npos ||
          rest.find("gdn") != std::string::npos) {
        kind = std::pair<std::string, std::optional<std::string>>{"linear_attention", "gdn"};
      } else if (rest.find("self_attn") != std::string::npos || rest.find("attn") != std::string::npos ||
                 rest.find("attention") != std::string::npos) {
        std::optional<std::string> block = "full";
        if (d.dims.num_attention_heads && d.dims.num_key_value_heads &&
            *d.dims.num_key_value_heads < *d.dims.num_attention_heads)
          block = "gqa";
        kind = std::pair<std::string, std::optional<std::string>>{"attention", block};
      }
      if (kind && !layer_kinds[*layer_index]) layer_kinds[*layer_index] = kind;
      continue;
    }

    // Everything else is a fixed role named after its base path.
    if (!fixed_roles.contains(base)) {
      RoleSpec r;
      r.role = base;
      r.pattern = base;
      if (info.shape && info.shape->size() == 1 && (*info.shape)[0] == hidden &&
          (base.find("norm") != std::string::npos || base.find("ln") != std::string::npos))
        r.shape = {"hidden_size"};
      fixed_roles.emplace(base, std::move(r));
    }
  }

  for (const auto& [pattern, g] : groups) {
    RoleSpec r;
    r.role = g.role_template;
    r.pattern = pattern;
    r.shape = g.shape;
    r.required = g.layers.size() == layers;
    if (!r.required)
      warn("role template '" + r.role + "' is present in " + std::to_string(g.layers.size()) + " of " +
           std::to_string(layers) + " layers; marked required=false");
    d.roles.push_back(std::move(r));
  }
  for (auto& [role, r] : fixed_roles) d.roles.push_back(std::move(r));
  std::ranges::sort(d.roles, {}, &RoleSpec::role);
  for (const auto& [pattern, reason] : skip_reasons) d.skip.push_back({pattern, reason});

  // Layer stack: consecutive runs of inferred kinds; unknown layers stay explicitly "unverified".
  bool any_unverified = false;
  for (uint32_t i = 0; i < layers; ++i) {
    std::string kind = "unverified";
    std::optional<std::string> block;
    if (layer_kinds[i]) {
      kind = layer_kinds[i]->first;
      block = layer_kinds[i]->second;
    } else {
      any_unverified = true;
    }
    if (!d.layer_stack.empty() && d.layer_stack.back().kind == kind && d.layer_stack.back().block == block)
      ++d.layer_stack.back().count;
    else
      d.layer_stack.push_back({kind, block, 1});
  }
  if (any_unverified) warn("some layers have no attention projection names; layer_stack uses kind 'unverified' for them");
  if (layers_seen.empty()) warn("no per-layer tensor names matched a layer index; review layer_stack and roles");
  else if (layers_seen.size() != layers)
    warn("tensors were found for " + std::to_string(layers_seen.size()) + " of " + std::to_string(layers) + " layers");

  draft.jsonc = render_jsonc(draft.descriptor, draft.warnings, dir);
  draft.descriptor = parse(draft.jsonc, "generated descriptor");
  return draft;
}

DescriptorDraft suggest_descriptor_from_gguf(const std::string& gguf_path) {
  DescriptorDraft draft;
  const mqb::loader::GgufHeader h = mqb::loader::read_gguf_header(gguf_path);
  auto warn = [&](std::string w) { draft.warnings.push_back(std::move(w)); };
  const auto meta_str = [&](std::string_view key) -> std::optional<std::string> {
    if (const mqb::loader::GgufValue* v = h.meta(key); v) {
      if (const auto s = v->as_string()) return std::string(*s);
    }
    return std::nullopt;
  };
  const auto meta_u32 = [&](std::string_view key) -> std::optional<uint32_t> {
    if (const mqb::loader::GgufValue* v = h.meta(key); v) {
      if (const auto n = v->as_u64(); n && *n <= UINT32_MAX) return uint32_t(*n);
    }
    return std::nullopt;
  };
  const auto meta_array_size = [&](std::string_view key) -> std::optional<uint32_t> {
    if (const mqb::loader::GgufValue* v = h.meta(key); v && v->type == mqb::loader::GgufValueType::ARRAY &&
                                                  v->a.size() <= UINT32_MAX)
      return uint32_t(v->a.size());
    return std::nullopt;
  };

  Descriptor& d = draft.descriptor;
  d.schema = std::string(kSchema);
  const std::string arch = meta_str("general.architecture").value_or("unknown");
  if (arch == "unknown") warn("GGUF metadata has no general.architecture");
  d.identity.name = meta_str("general.name").value_or(base_name(gguf_path));
  d.identity.model_type = arch;
  d.identity.architectures.push_back("GGUF:" + arch);
  warn("GGUF architecture descriptor draft; map it to an engine ModelFamily and review dims/layer_stack/roles");
  const auto block_count = meta_u32(arch + ".block_count");
  const auto embedding_length = meta_u32(arch + ".embedding_length");
  const auto vocab = meta_array_size("tokenizer.ggml.tokens");
  if (!block_count || *block_count == 0 || !embedding_length || *embedding_length == 0)
    throw std::runtime_error("GGUF metadata lacks " + arch + ".block_count or " + arch + ".embedding_length");
  if (!vocab || *vocab == 0) {
    warn("GGUF metadata lacks tokenizer.ggml.tokens; vocab_size placeholder is 1");
    d.dims.vocab_size = 1;
  } else {
    d.dims.vocab_size = *vocab;
  }
  const uint32_t layers = *block_count;
  const uint32_t hidden = *embedding_length;
  d.dims.hidden_size = hidden;
  d.dims.num_hidden_layers = layers;
  d.dims.num_attention_heads = meta_u32(arch + ".attention.head_count");
  d.dims.num_key_value_heads = meta_u32(arch + ".attention.head_count_kv");
  d.dims.head_dim = meta_u32(arch + ".attention.key_length");
  d.dims.intermediate_size = meta_u32(arch + ".feed_forward_length");
  d.dims.num_experts = meta_u32(arch + ".expert_count");
  d.dims.experts_per_token = meta_u32(arch + ".expert_used_count");
  d.identity.context_length = meta_u32(arch + ".context_length");

  std::map<std::string, std::set<uint32_t>> groups;
  std::map<std::string, std::string> group_rest;
  std::map<std::string, RoleSpec> fixed_roles;
  std::map<std::string, std::string> skip_reasons;
  std::vector<std::optional<std::pair<std::string, std::optional<std::string>>>> layer_kinds(layers);
  std::set<uint32_t> layers_seen;
  static const std::vector<std::string> kSkipPrefixes{"v", "visual", "vision", "mm", "mmproj", "audio", "mtp"};

  for (const mqb::loader::GgufTensor& t : h.tensors) {
    const std::string base = strip_known_suffix(t.name);
    bool skipped = false;
    for (const std::string& p : kSkipPrefixes) {
      if (base == p || (base.size() > p.size() && base.starts_with(p) && base[p.size()] == '.')) {
        skip_reasons.try_emplace(p, "inferred auxiliary GGUF subtree; review whether it is needed");
        skipped = true;
        break;
      }
    }
    if (skipped) continue;
    if (base == "token_embd") {
      RoleSpec r{"embedding", base, true, {}};
      fixed_roles.try_emplace("embedding", std::move(r));
      continue;
    }
    if (base == "output") {
      RoleSpec r{"lm_head", base, true, {}};
      fixed_roles.try_emplace("lm_head", std::move(r));
      continue;
    }
    if (base == "output_norm") {
      RoleSpec r{"final_norm", base, true, {}};
      fixed_roles.try_emplace("final_norm", std::move(r));
      continue;
    }
    const auto parts = split_dots(base);
    std::optional<size_t> number_at;
    std::optional<uint32_t> layer_index;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (all_digits(parts[i])) {
        const uint64_t n = std::stoull(parts[i]);
        if (n < layers) {
          number_at = i;
          layer_index = uint32_t(n);
          break;
        }
      }
    }
    if (number_at && layer_index) {
      const std::string prefix_name = join_dots(parts, 0, *number_at);
      const std::string rest = join_dots(parts, *number_at + 1, parts.size());
      if (rest.empty()) continue;
      const std::string pattern = prefix_name + ".{layer}." + rest;
      groups[pattern].insert(*layer_index);
      group_rest[pattern] = rest;
      layers_seen.insert(*layer_index);
      std::optional<std::pair<std::string, std::optional<std::string>>> kind;
      if (rest.find("linear_attn") != std::string::npos || rest.find("gdn") != std::string::npos ||
          rest.find("ssm") != std::string::npos || rest.find("delta") != std::string::npos)
        kind = std::pair<std::string, std::optional<std::string>>{"linear_attention", "gdn"};
      else if (rest.find("attn") != std::string::npos || rest.find("attention") != std::string::npos) {
        std::optional<std::string> block = "full";
        if (d.dims.num_attention_heads && d.dims.num_key_value_heads &&
            *d.dims.num_key_value_heads < *d.dims.num_attention_heads)
          block = "gqa";
        kind = std::pair<std::string, std::optional<std::string>>{"attention", block};
      }
      if (kind && !layer_kinds[*layer_index]) layer_kinds[*layer_index] = kind;
      continue;
    }
    if (!fixed_roles.contains(base)) fixed_roles.emplace(base, RoleSpec{base, base, true, {}});
  }
  for (const auto& [pattern, present] : groups) {
    RoleSpec r;
    r.pattern = pattern;
    r.role = "layer.{layer}." + group_rest[pattern];
    r.required = present.size() == layers;
    if (!r.required)
      warn("role template '" + r.role + "' is present in " + std::to_string(present.size()) + " of " +
           std::to_string(layers) + " blocks; marked required=false");
    d.roles.push_back(std::move(r));
  }
  for (auto& [role, r] : fixed_roles) d.roles.push_back(std::move(r));
  std::ranges::sort(d.roles, {}, &RoleSpec::role);
  for (const auto& [pattern, reason] : skip_reasons) d.skip.push_back({pattern, reason});
  bool unverified = false;
  for (uint32_t i = 0; i < layers; ++i) {
    std::string kind = "unverified";
    std::optional<std::string> block;
    if (layer_kinds[i]) {
      kind = layer_kinds[i]->first;
      block = layer_kinds[i]->second;
    } else {
      unverified = true;
    }
    if (!d.layer_stack.empty() && d.layer_stack.back().kind == kind && d.layer_stack.back().block == block)
      ++d.layer_stack.back().count;
    else
      d.layer_stack.push_back({kind, block, 1});
  }
  if (unverified) warn("some GGUF blocks have no attention projection names; layer_stack uses kind 'unverified'");
  if (layers_seen.empty()) warn("no GGUF tensor names matched a block index; review layer_stack and roles");
  else if (layers_seen.size() != layers)
    warn("GGUF tensors were found for " + std::to_string(layers_seen.size()) + " of " + std::to_string(layers) + " blocks");
  draft.jsonc = render_jsonc(d, draft.warnings, gguf_path);
  draft.descriptor = parse(draft.jsonc, "generated descriptor");
  return draft;
}

}  // namespace model::descriptor
