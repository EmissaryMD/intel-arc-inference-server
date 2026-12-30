#include "model/descriptor/mapping.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <sstream>

#include "mqb/loader/gguf.h"

namespace model::descriptor {
namespace {

std::string replace_layer(std::string s, uint32_t layer) {
  const std::string token = "{layer}";
  const std::string with = std::to_string(layer);
  for (size_t pos = 0; (pos = s.find(token, pos)) != std::string::npos; pos += with.size()) s.replace(pos, token.size(), with);
  return s;
}

bool has_layer_token(const std::string& s) { return s.find("{layer}") != std::string::npos; }

struct ExpandedRule {
  std::string role;
  std::string pattern;
  std::optional<uint32_t> layer;
  bool required = true;
  std::vector<std::string> shape;
};

struct ExpandedSkip {
  std::string pattern;
  std::string reason;
};

std::string join_suffixes(const std::vector<std::string>& v) {
  std::string out;
  for (const auto& s : v) out += (out.empty() ? "" : ", ") + (s.empty() ? "<exact>" : s);
  return out;
}

bool starts_with(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }

bool parse_u64(const std::string& s, uint64_t& out) {
  if (s.empty()) return false;
  for (const char c : s) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  try {
    size_t used = 0;
    out = std::stoull(s, &used);
    return used == s.size();
  } catch (...) {
    return false;
  }
}

void append_unique(std::vector<std::string>& v, const std::string& s) {
  if (std::ranges::find(v, s) == v.end()) v.push_back(s);
}

}  // namespace

std::string_view encoding_name(SourceEncoding e) {
  switch (e) {
    case SourceEncoding::Plain: return "plain";
    case SourceEncoding::Gptq: return "gptq";
    case SourceEncoding::FractionalInt4: return "fractional_int4";
    case SourceEncoding::GgufBlock: return "gguf_block";
    case SourceEncoding::Unsupported: return "unsupported";
  }
  return "unsupported";
}

const std::vector<std::string>& known_suffixes() {
  static const std::vector<std::string> kSuffixes{
      ".weight_packed", ".weight_scale", ".weight_offset", ".weight_scale_inv",
      ".input_scale",   ".output_scale",  ".qweight",       ".scales",
      ".qzeros",        ".g_idx",         ".k_scale",       ".v_scale",
      ".weight",        ".bias",
  };
  return kSuffixes;
}

MappingResult map_tensors(const Descriptor& d, const std::vector<TensorHeader>& tensors) {
  MappingResult out;

  // Expand role templates over the layer stack.
  std::vector<ExpandedRule> rules;
  std::set<std::string> seen_roles;
  for (const RoleSpec& r : d.roles) {
    if (has_layer_token(r.role)) {
      for (uint32_t layer = 0; layer < d.dims.num_hidden_layers; ++layer) {
        ExpandedRule e;
        e.role = replace_layer(r.role, layer);
        e.pattern = replace_layer(r.pattern, layer);
        e.layer = layer;
        e.required = r.required;
        e.shape = r.shape;
        if (!seen_roles.insert(e.role).second) {
          append_unique(out.errors, "duplicate expanded role '" + e.role + "' (pattern '" + e.pattern + "')");
          continue;
        }
        rules.push_back(std::move(e));
      }
    } else {
      ExpandedRule e;
      e.role = r.role;
      e.pattern = r.pattern;
      e.required = r.required;
      e.shape = r.shape;
      if (!seen_roles.insert(e.role).second) {
        append_unique(out.errors, "duplicate role '" + e.role + "' (pattern '" + e.pattern + "')");
        continue;
      }
      rules.push_back(std::move(e));
    }
  }
  std::set<std::string> seen_patterns;
  for (const ExpandedRule& r : rules)
    if (!seen_patterns.insert(r.pattern).second)
      append_unique(out.errors, "duplicate expanded pattern '" + r.pattern + "' for role '" + r.role + "'");

  std::vector<ExpandedSkip> skips;
  for (const SkipSpec& s : d.skip) {
    if (has_layer_token(s.pattern)) {
      for (uint32_t layer = 0; layer < d.dims.num_hidden_layers; ++layer)
        skips.push_back({replace_layer(s.pattern, layer), s.reason});
    } else {
      skips.push_back({s.pattern, s.reason});
    }
  }

  // Deterministic tensor order and duplicate detection.
  std::vector<TensorHeader> sorted = tensors;
  std::ranges::sort(sorted, {}, &TensorHeader::name);
  for (size_t i = 1; i < sorted.size(); ++i)
    if (sorted[i].name == sorted[i - 1].name)
      append_unique(out.errors, "duplicate tensor name '" + sorted[i].name + "' in checkpoint header");

  struct Group {
    size_t rule_index = 0;
    std::vector<std::pair<std::string, const TensorHeader*>> members;   // suffix, header
  };
  std::vector<Group> groups(rules.size());
  for (size_t i = 0; i < rules.size(); ++i) groups[i].rule_index = i;

  const auto match_suffix = [&](const std::string& name, const std::string& pattern, std::string& suffix) {
    if (name == pattern) {
      suffix.clear();
      return true;
    }
    if (!starts_with(name, pattern) || name.size() <= pattern.size() || name[pattern.size()] != '.') return false;
    const std::string rest = name.substr(pattern.size());
    if (std::ranges::find(known_suffixes(), rest) != known_suffixes().end()) {
      suffix = rest;
      return true;
    }
    return false;
  };

  for (const TensorHeader& t : sorted) {
    std::vector<std::pair<size_t, std::string>> hits;
    for (size_t i = 0; i < rules.size(); ++i) {
      std::string suffix;
      if (match_suffix(t.name, rules[i].pattern, suffix)) hits.push_back({i, suffix});
    }
    if (!hits.empty()) {
      if (hits.size() > 1) {
        std::string patterns;
        for (const auto& [i, suffix] : hits) patterns += (patterns.empty() ? "" : ", ") + rules[i].pattern;
        append_unique(out.errors, "tensor '" + t.name + "' matches more than one role pattern: " + patterns);
        continue;
      }
      auto& g = groups[hits[0].first];
      g.members.push_back({hits[0].second, &t});
      continue;
    }
    bool skipped = false;
    for (const ExpandedSkip& s : skips) {
      // Skip patterns cover a whole subtree (e.g. model.visual.*), not only one parameter suffix.
      const bool match = t.name == s.pattern || (starts_with(t.name, s.pattern) &&
                                                  t.name.size() > s.pattern.size() && t.name[s.pattern.size()] == '.');
      if (match) {
        out.skipped.push_back({t.name, s.pattern, s.reason});
        skipped = true;
        break;
      }
    }
    if (!skipped) out.unknown.push_back({t.name, t.dtype});
  }

  // Build role bindings in descriptor order.
  for (size_t i = 0; i < rules.size(); ++i) {
    const ExpandedRule& rule = rules[i];
    const Group& g = groups[i];
    if (g.members.empty()) {
      if (rule.required) out.missing.push_back(rule.role + " (" + rule.pattern + ")");
      continue;
    }
    RoleBinding b;
    b.role = rule.role;
    b.pattern = rule.pattern;
    b.layer = rule.layer;
    std::map<std::string, const TensorHeader*> by_suffix;
    for (const auto& [suffix, t] : g.members) {
      if (!by_suffix.emplace(suffix, t).second)
        append_unique(out.errors, "role '" + rule.role + "': tensor suffix '" + suffix + "' appears twice");
      b.tensors[suffix] = t->name;
    }
    const auto has = [&](std::string_view suffix) { return by_suffix.contains(std::string(suffix)); };
    const auto header = [&](std::string_view suffix) -> const TensorHeader* {
      const auto it = by_suffix.find(std::string(suffix));
      return it == by_suffix.end() ? nullptr : it->second;
    };
    const auto suffix_list = [&] {
      std::vector<std::string> v;
      for (const auto& [suffix, t] : by_suffix) v.push_back(suffix);
      return v;
    };

    // Implicit bases: a role may be written against the full tensor name (exact match, suffix "") or the
    // parameter base (`.weight`/`.bias`). Treat an exact match as the plain main tensor when it is the only
    // member, and as a companion when a `.weight`/quant main is also present.
    const TensorHeader* main_plain = header(".weight");
    const TensorHeader* main_qweight = header(".qweight");
    const TensorHeader* main_packed = header(".weight_packed");
    const TensorHeader* main_exact = header("");
    int mains = (main_plain ? 1 : 0) + (main_qweight ? 1 : 0) + (main_packed ? 1 : 0) + (main_exact ? 1 : 0);
    if (mains == 0) {
      if (has(".bias") && by_suffix.size() == 1) {
        b.encoding = SourceEncoding::Plain;
        b.encoding_detail = "bias-only";
        b.dtype = header(".bias")->dtype;
        b.shape = header(".bias")->shape;
        out.roles.push_back(std::move(b));
        continue;
      }
      b.encoding = SourceEncoding::Unsupported;
      b.encoding_detail = "no main tensor";
      b.exact_route = false;
      append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + ") has no main tensor; found " +
                                    join_suffixes(suffix_list()));
      out.roles.push_back(std::move(b));
      continue;
    }
    if (mains > 1) {
      b.encoding = SourceEncoding::Unsupported;
      b.encoding_detail = "multiple main tensors";
      b.exact_route = false;
      append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern +
                                    ") has multiple main tensors: " + join_suffixes(suffix_list()));
      out.roles.push_back(std::move(b));
      continue;
    }

    const TensorHeader* main = nullptr;
    if (main_qweight) {
      main = main_qweight;
      b.encoding = SourceEncoding::Gptq;
      b.source_bits = 4;
      b.encoding_detail = "gptq-packed (qweight+scales)";
      const TensorHeader* scales = header(".scales");
      if (!scales) {
        append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): .qweight without .scales");
        b.exact_route = false;
      } else if (scales->dtype != "F16" && scales->dtype != "F32") {
        append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): .scales is " + scales->dtype +
                                      ", expected F16 (or F32)");
        b.exact_route = false;
      } else if (scales->dtype == "F32") {
        append_unique(out.warnings, "role '" + rule.role + "' (" + rule.pattern +
                                        "): .scales is F32; current GPTQ lines expect F16");
      }
      if (main_qweight->dtype != "I32") {
        append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): .qweight is " +
                                      main_qweight->dtype + ", expected I32");
        b.exact_route = false;
      }
      if (const TensorHeader* qz = header(".qzeros"); qz && qz->dtype != "I32")
        append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): .qzeros is " + qz->dtype +
                                      ", expected I32");
      if (const TensorHeader* gi = header(".g_idx"); gi && gi->dtype != "I32")
        append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): .g_idx is " + gi->dtype +
                                      ", expected I32");
      for (const auto& [suffix, t] : by_suffix)
        if (suffix != ".qweight" && suffix != ".scales" && suffix != ".qzeros" && suffix != ".g_idx" &&
            suffix != ".bias")
          append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern +
                                        "): companion '" + suffix + "' is not part of the GPTQ encoding");
    } else if (main_packed) {
      main = main_packed;
      b.encoding = SourceEncoding::FractionalInt4;
      b.source_bits = 4;
      b.encoding_detail = "fractional-int4 (weight_packed+scale+offset)";
      const TensorHeader* scale = header(".weight_scale");
      const TensorHeader* offset = header(".weight_offset");
      if (!scale || !offset) {
        append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern +
                                      "): .weight_packed without both .weight_scale and .weight_offset");
        b.exact_route = false;
      } else {
        for (const auto& [suffix, t] : by_suffix)
          if (suffix != ".weight_packed" && suffix != ".weight_scale" && suffix != ".weight_offset" &&
              suffix != ".bias")
            append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern +
                                          "): companion '" + suffix + "' is not part of the fractional int4 encoding");
      }
    } else if (main_plain || main_exact) {
      main = main_plain ? main_plain : main_exact;
      const std::string dtype = main->dtype;
      if (main->origin == TensorOrigin::Gguf) {
        if (const mqb::loader::GgufTypeInfo* gt = mqb::loader::gguf_type_by_name(dtype)) {
          const mqb::loader::GgufExactRoute route = mqb::loader::gguf_exact_route(gt->id);
          if (route == mqb::loader::GgufExactRoute::PlainExact) {
            b.encoding = SourceEncoding::Plain;
            b.encoding_detail = dtype;
          } else {
            b.encoding = SourceEncoding::GgufBlock;
            b.source_bits = uint32_t((uint64_t(gt->type_size) * 8 + gt->block_size / 2) / gt->block_size);
            b.encoding_detail = dtype + " (" + std::string(mqb::loader::gguf_route_name(route)) + ")";
            b.exact_route = false;
            append_unique(out.warnings, "role '" + rule.role + "' (" + rule.pattern + "): GGUF type " + dtype +
                                            " has no exact device/kernel route yet (reference decoder only)");
          }
        } else {
          b.encoding = SourceEncoding::Unsupported;
          b.encoding_detail = "unknown GGUF type " + dtype;
          b.exact_route = false;
          append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): unsupported GGUF tensor type " +
                                        dtype);
        }
      } else {
        b.encoding = SourceEncoding::Plain;
        // Plain covers floating weights plus integer/aux tables (indices, offsets, scales stored as integers):
        // exact bytes can be read without changing arithmetic; the descriptor role says what the buffer means.
        if (dtype == "BF16" || dtype == "F16" || dtype == "F32" || dtype == "F64" || dtype == "I8" ||
            dtype == "I16" || dtype == "I32" || dtype == "I64" || dtype == "U8" || dtype == "U16" ||
            dtype == "U32" || dtype == "U64") {
          b.encoding_detail = dtype;
        } else {
          b.encoding = SourceEncoding::Unsupported;
          b.encoding_detail = "plain dtype " + dtype;
          b.exact_route = false;
          append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): unsupported plain dtype " + dtype);
        }
      }
      for (const auto& [suffix, t] : by_suffix)
        if (suffix != ".weight" && suffix != "" && suffix != ".bias")
          append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): companion '" + suffix +
                                        "' is not part of the plain encoding");
    }

    if (main) {
      b.dtype = main->dtype;
      b.shape = main->shape;
    }
    // Optional shape constraint (plain main tensors only).
    if (!rule.shape.empty()) {
      if (b.encoding != SourceEncoding::Plain) {
        append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern +
                                      "): shape constraints are only defined for plain weights, not " +
                                      std::string(encoding_name(b.encoding)));
      } else if (main && !main->shape.empty()) {
        // A quantized main is rejected above; compare the plain tensor's shape, with suffix != "" exact tensor.
        bool ok = rule.shape.size() == main->shape.size();
        if (ok) {
          for (size_t k = 0; k < rule.shape.size(); ++k) {
            uint64_t want = 0;
            if (!parse_u64(rule.shape[k], want)) {
              const auto dim = dimension(d, rule.shape[k]);
              if (!dim) {
                append_unique(out.errors, "role '" + rule.role + "': unknown dimension '" + rule.shape[k] + "'");
                ok = false;
                break;
              }
              want = *dim;
            }
            if (want != main->shape[k]) {
              append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): tensor '" + main->name +
                                            "' has shape[" + std::to_string(k) + "] = " +
                                            std::to_string(main->shape[k]) + ", descriptor expects " +
                                            std::to_string(want));
              ok = false;
              break;
            }
          }
        } else {
          append_unique(out.errors, "role '" + rule.role + "' (" + rule.pattern + "): tensor '" + main->name +
                                        "' has rank " + std::to_string(main->shape.size()) + ", descriptor expects " +
                                        std::to_string(rule.shape.size()));
        }
        (void)ok;
      }
    }
    out.roles.push_back(std::move(b));
  }

  // Keep missing/unknown/skipped deterministic.
  std::ranges::sort(out.missing);
  std::ranges::sort(out.unknown, {}, &UnknownTensor::name);
  std::ranges::sort(out.skipped, {}, &SkippedTensor::name);
  return out;
}

}  // namespace model::descriptor
