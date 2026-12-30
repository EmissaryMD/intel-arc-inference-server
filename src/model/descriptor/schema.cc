#include "model/descriptor/schema.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace model::descriptor {
namespace {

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
    bool ok = false;
    for (const std::string_view a : allowed)
      if (key == a) { ok = true; break; }
    if (!ok) fail(source, path.empty() ? key : std::string(path) + "." + key, "unknown key");
  }
}

std::string need_string(const common::json::Value::Object& o, const std::string& key, std::string_view source,
                        std::string_view path) {
  const auto it = o.find(key);
  if (it == o.end()) fail(source, std::string(path) + "." + key, "missing required string");
  if (!it->second.is_string() || it->second.str().empty())
    fail(source, std::string(path) + "." + key, "expected a non-empty string");
  return it->second.str();
}

std::optional<std::string> opt_string(const common::json::Value::Object& o, const std::string& key, std::string_view source,
                                      std::string_view path) {
  const auto it = o.find(key);
  if (it == o.end() || it->second.is_null()) return std::nullopt;
  if (!it->second.is_string() || it->second.str().empty())
    fail(source, std::string(path) + "." + key, "expected a non-empty string");
  return it->second.str();
}

uint32_t number_u32(const common::json::Value& v, std::string_view source, std::string_view path) {
  if (!v.is_number()) fail(source, path, "expected a number");
  const double d = v.num();
  if (!std::isfinite(d) || d < 0 || d > double(std::numeric_limits<uint32_t>::max()) || std::floor(d) != d)
    fail(source, path, "expected a non-negative integer fitting 32 bits");
  return uint32_t(d);
}

uint32_t need_u32(const common::json::Value::Object& o, const std::string& key, std::string_view source,
                  std::string_view path) {
  const auto it = o.find(key);
  if (it == o.end()) fail(source, std::string(path) + "." + key, "missing required integer");
  return number_u32(it->second, source, std::string(path) + "." + key);
}

std::optional<uint32_t> opt_u32(const common::json::Value::Object& o, const std::string& key, std::string_view source,
                                std::string_view path) {
  const auto it = o.find(key);
  if (it == o.end() || it->second.is_null()) return std::nullopt;
  return number_u32(it->second, source, std::string(path) + "." + key);
}

bool opt_bool(const common::json::Value::Object& o, const std::string& key, bool fallback, std::string_view source,
              std::string_view path) {
  const auto it = o.find(key);
  if (it == o.end() || it->second.is_null()) return fallback;
  if (!it->second.is_bool()) fail(source, std::string(path) + "." + key, "expected true or false");
  return it->second.boolean();
}

void check_numeric(const common::json::Value& v, std::string_view source, std::string_view path) {
  if (!v.is_number() || !std::isfinite(v.num())) fail(source, path, "expected a finite number");
}

Identity parse_identity(const common::json::Value& v, std::string_view source) {
  const auto& o = expect_object(v, source, "identity").obj();
  only_keys(o, {"name", "model_type", "architectures", "chat_format", "context_length"}, source, "identity");
  Identity out;
  out.name = need_string(o, "name", source, "identity");
  out.model_type = need_string(o, "model_type", source, "identity");
  const auto ait = o.find("architectures");
  if (ait == o.end() || !ait->second.is_array() || ait->second.arr().empty())
    fail(source, "identity.architectures", "expected a non-empty array of architecture names");
  for (const auto& a : ait->second.arr()) {
    if (!a.is_string() || a.str().empty()) fail(source, "identity.architectures", "expected non-empty strings");
    out.architectures.push_back(a.str());
  }
  out.chat_format = opt_string(o, "chat_format", source, "identity");
  const auto cit = o.find("context_length");
  if (cit != o.end() && !cit->second.is_null()) {
    if (!cit->second.is_number()) fail(source, "identity.context_length", "expected a positive integer");
    const double d = cit->second.num();
    if (!std::isfinite(d) || d <= 0 || std::floor(d) != d || d > double(std::numeric_limits<uint64_t>::max()))
      fail(source, "identity.context_length", "expected a positive integer");
    out.context_length = uint64_t(d);
  }
  return out;
}

Dimensions parse_dimensions(const common::json::Value& v, std::string_view source) {
  const auto& o = expect_object(v, source, "dimensions").obj();
  only_keys(o, {"hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads", "num_key_value_heads",
                "head_dim", "intermediate_size", "num_experts", "experts_per_token", "shared_experts"},
            source, "dimensions");
  Dimensions out;
  out.hidden_size = need_u32(o, "hidden_size", source, "dimensions");
  out.num_hidden_layers = need_u32(o, "num_hidden_layers", source, "dimensions");
  out.vocab_size = need_u32(o, "vocab_size", source, "dimensions");
  if (out.hidden_size == 0) fail(source, "dimensions.hidden_size", "must be positive");
  if (out.num_hidden_layers == 0) fail(source, "dimensions.num_hidden_layers", "must be positive");
  if (out.vocab_size == 0) fail(source, "dimensions.vocab_size", "must be positive");
  out.num_attention_heads = opt_u32(o, "num_attention_heads", source, "dimensions");
  out.num_key_value_heads = opt_u32(o, "num_key_value_heads", source, "dimensions");
  out.head_dim = opt_u32(o, "head_dim", source, "dimensions");
  out.intermediate_size = opt_u32(o, "intermediate_size", source, "dimensions");
  out.num_experts = opt_u32(o, "num_experts", source, "dimensions");
  out.experts_per_token = opt_u32(o, "experts_per_token", source, "dimensions");
  out.shared_experts = opt_u32(o, "shared_experts", source, "dimensions");
  auto positive = [&](const std::optional<uint32_t>& x, const char* key) {
    if (x && *x == 0) fail(source, std::string("dimensions.") + key, "must be positive when present");
  };
  positive(out.num_attention_heads, "num_attention_heads");
  positive(out.num_key_value_heads, "num_key_value_heads");
  positive(out.head_dim, "head_dim");
  positive(out.intermediate_size, "intermediate_size");
  positive(out.num_experts, "num_experts");
  positive(out.experts_per_token, "experts_per_token");
  if (out.num_attention_heads && out.num_key_value_heads && *out.num_key_value_heads > *out.num_attention_heads)
    fail(source, "dimensions.num_key_value_heads", "cannot exceed num_attention_heads");
  if (out.experts_per_token && out.num_experts && *out.experts_per_token > *out.num_experts)
    fail(source, "dimensions.experts_per_token", "cannot exceed num_experts");
  return out;
}

std::vector<LayerSegment> parse_stack(const common::json::Value& v, std::string_view source, uint32_t layers) {
  if (!v.is_array() || v.arr().empty()) fail(source, "layer_stack", "expected a non-empty array");
  std::vector<LayerSegment> out;
  uint64_t total = 0;
  for (size_t i = 0; i < v.arr().size(); ++i) {
    const std::string path = "layer_stack[" + std::to_string(i) + "]";
    const auto& o = expect_object(v.arr()[i], source, path).obj();
    only_keys(o, {"kind", "block", "count"}, source, path);
    LayerSegment seg;
    seg.kind = need_string(o, "kind", source, path);
    seg.block = opt_string(o, "block", source, path);
    seg.count = need_u32(o, "count", source, path);
    if (seg.count == 0) fail(source, path + ".count", "must be positive");
    total += seg.count;
    out.push_back(std::move(seg));
  }
  if (total != layers)
    fail(source, "layer_stack", "counts sum to " + std::to_string(total) + " but dimensions.num_hidden_layers is " +
                                  std::to_string(layers));
  return out;
}

RopeSpec parse_rope(const common::json::Value& v, std::string_view source) {
  const auto& o = expect_object(v, source, "attention.rope").obj();
  only_keys(o, {"kind", "dim", "theta", "sections"}, source, "attention.rope");
  RopeSpec out;
  out.kind = need_string(o, "kind", source, "attention.rope");
  out.dim = need_u32(o, "dim", source, "attention.rope");
  const auto tit = o.find("theta");
  if (tit == o.end()) fail(source, "attention.rope.theta", "missing required number");
  check_numeric(tit->second, source, "attention.rope.theta");
  out.theta = tit->second.num();
  if (out.dim == 0) fail(source, "attention.rope.dim", "must be positive");
  if (out.theta <= 0) fail(source, "attention.rope.theta", "must be positive");
  out.sections = opt_u32(o, "sections", source, "attention.rope");
  if (out.sections && *out.sections == 0) fail(source, "attention.rope.sections", "must be positive");
  return out;
}

std::optional<AttentionSpec> parse_attention(const common::json::Value& v, std::string_view source) {
  if (v.is_null()) return std::nullopt;
  const auto& o = expect_object(v, source, "attention").obj();
  only_keys(o, {"kind", "rope", "qk_norm", "sliding_window"}, source, "attention");
  AttentionSpec out;
  out.kind = need_string(o, "kind", source, "attention");
  const auto rit = o.find("rope");
  if (rit == o.end()) fail(source, "attention.rope", "missing required object");
  out.rope = parse_rope(rit->second, source);
  out.qk_norm = opt_bool(o, "qk_norm", false, source, "attention");
  out.sliding_window = opt_u32(o, "sliding_window", source, "attention").value_or(0);
  return out;
}

MlpSpec parse_mlp(const common::json::Value& v, std::string_view source) {
  if (v.is_null()) return {};
  const auto& o = expect_object(v, source, "mlp").obj();
  only_keys(o, {"kind", "bias"}, source, "mlp");
  MlpSpec out;
  out.kind = need_string(o, "kind", source, "mlp");
  out.bias = opt_bool(o, "bias", false, source, "mlp");
  return out;
}

MediaSpec parse_media(const common::json::Value& v, std::string_view source) {
  if (v.is_null()) return {};
  const auto& o = expect_object(v, source, "media").obj();
  only_keys(o, {"image", "audio"}, source, "media");
  MediaSpec out;
  out.image = opt_bool(o, "image", false, source, "media");
  out.audio = opt_bool(o, "audio", false, source, "media");
  return out;
}

void count_placeholder(const std::string& s, std::string_view source, std::string_view path, bool& has) {
  const std::string token = "{layer}";
  has = s.find(token) != std::string::npos;
  std::string probe = s;
  size_t pos = 0;
  while ((pos = probe.find(token, pos)) != std::string::npos) probe.replace(pos, token.size(), "");
  if (probe.find('{') != std::string::npos || probe.find('}') != std::string::npos)
    fail(source, path, "only the '{layer}' placeholder is supported");
}

std::vector<RoleSpec> parse_roles(const common::json::Value& v, std::string_view source, const Descriptor& d) {
  if (!v.is_array() || v.arr().empty()) fail(source, "roles", "expected a non-empty array");
  std::vector<RoleSpec> out;
  std::set<std::string> seen;
  for (size_t i = 0; i < v.arr().size(); ++i) {
    const std::string path = "roles[" + std::to_string(i) + "]";
    RoleSpec r;
    if (v.arr()[i].is_string()) {
      // Shorthand: "role": "pattern" is accepted only as an object member, not in an array. Keep arrays explicit.
      fail(source, path, "expected an object with role, pattern and optional required/shape");
    }
    const auto& o = expect_object(v.arr()[i], source, path).obj();
    only_keys(o, {"role", "pattern", "required", "shape"}, source, path);
    r.role = need_string(o, "role", source, path);
    r.pattern = need_string(o, "pattern", source, path);
    r.required = opt_bool(o, "required", true, source, path);
    bool rh = false, ph = false;
    count_placeholder(r.role, source, path + ".role", rh);
    count_placeholder(r.pattern, source, path + ".pattern", ph);
    if (rh != ph) fail(source, path, "role and pattern must both contain '{layer}' or neither");
    if (const auto sit = o.find("shape"); sit != o.end() && !sit->second.is_null()) {
      if (!sit->second.is_array() || sit->second.arr().empty())
        fail(source, path + ".shape", "expected a non-empty array of dimension names or integers");
      for (size_t k = 0; k < sit->second.arr().size(); ++k) {
        const auto& e = sit->second.arr()[k];
        if (e.is_string() && !e.str().empty()) {
          if (!dimension(d, e.str()))
            fail(source, path + ".shape[" + std::to_string(k) + "]", "unknown dimension '" + e.str() + "'");
          r.shape.push_back(e.str());
        } else if (e.is_number()) {
          const uint32_t n = number_u32(e, source, path + ".shape[" + std::to_string(k) + "]");
          if (n == 0) fail(source, path + ".shape[" + std::to_string(k) + "]", "must be positive");
          r.shape.push_back(std::to_string(n));
        } else {
          fail(source, path + ".shape[" + std::to_string(k) + "]", "expected a dimension name or positive integer");
        }
      }
    }
    if (!seen.insert(r.role).second)
      fail(source, path, "duplicate role '" + r.role + "'");
    out.push_back(std::move(r));
  }
  return out;
}

std::vector<SkipSpec> parse_skip(const common::json::Value& v, std::string_view source) {
  if (v.is_null()) return {};
  if (!v.is_array()) fail(source, "skip", "expected an array");
  std::vector<SkipSpec> out;
  for (size_t i = 0; i < v.arr().size(); ++i) {
    const std::string path = "skip[" + std::to_string(i) + "]";
    const auto& o = expect_object(v.arr()[i], source, path).obj();
    only_keys(o, {"pattern", "reason"}, source, path);
    SkipSpec s;
    s.pattern = need_string(o, "pattern", source, path);
    s.reason = need_string(o, "reason", source, path);
    bool has = false;
    count_placeholder(s.pattern, source, path + ".pattern", has);
    out.push_back(std::move(s));
  }
  return out;
}

}  // namespace

std::string strip_comments(std::string_view text, std::string_view source) {
  std::string out(text);
  enum class State { Code, String, LineComment, BlockComment } state = State::Code;
  bool escaped = false;
  for (size_t i = 0; i < out.size(); ++i) {
    char& c = out[i];
    switch (state) {
      case State::Code:
        if (c == '"') { state = State::String; escaped = false; break; }
        if (c == '/' && i + 1 < out.size() && out[i + 1] == '/') {
          c = ' '; out[++i] = ' ';
          state = State::LineComment;
          break;
        }
        if (c == '/' && i + 1 < out.size() && out[i + 1] == '*') {
          c = ' '; out[++i] = ' ';
          state = State::BlockComment;
          break;
        }
        break;
      case State::String:
        if (escaped) { escaped = false; break; }
        if (c == '\\') { escaped = true; break; }
        if (c == '"') state = State::Code;
        break;
      case State::LineComment:
        if (c == '\n') { state = State::Code; break; }
        c = ' ';
        break;
      case State::BlockComment:
        if (c == '*' && i + 1 < out.size() && out[i + 1] == '/') {
          c = ' '; out[++i] = ' ';
          state = State::Code;
          break;
        }
        if (c != '\n') c = ' ';
        break;
    }
  }
  if (state == State::BlockComment) fail(source, "<file>", "unterminated block comment");
  return out;
}

Descriptor parse(std::string_view text, std::string_view source) {
  Descriptor d;
  d.source = std::string(source);
  const std::string json = strip_comments(text, source);
  common::json::Value root;
  try {
    root = common::json::parse(json);
  } catch (const std::exception& e) {
    fail(source, "<file>", std::string("JSON parse failed: ") + e.what());
  }
  const auto& o = expect_object(root, source, "").obj();
  only_keys(o, {"schema", "identity", "dimensions", "layer_stack", "attention", "mlp", "media", "roles", "skip"},
            source, "");
  const auto sit = o.find("schema");
  if (sit == o.end() || !sit->second.is_string()) fail(source, "schema", "missing required string");
  if (sit->second.str() != kSchema)
    fail(source, "schema", "unsupported schema '" + sit->second.str() + "', expected '" + std::string(kSchema) + "'");
  d.schema = sit->second.str();

  for (const auto& key : {"identity", "dimensions", "layer_stack", "roles"}) {
    const auto it = o.find(key);
    if (it == o.end()) fail(source, key, "missing required member");
  }
  d.identity = parse_identity(o.at("identity"), source);
  d.dims = parse_dimensions(o.at("dimensions"), source);
  d.layer_stack = parse_stack(o.at("layer_stack"), source, d.dims.num_hidden_layers);
  if (const auto it = o.find("attention"); it != o.end()) d.attention = parse_attention(it->second, source);
  if (const auto it = o.find("mlp"); it != o.end()) d.mlp = parse_mlp(it->second, source);
  if (const auto it = o.find("media"); it != o.end()) d.media = parse_media(it->second, source);
  d.roles = parse_roles(o.at("roles"), source, d);
  if (const auto it = o.find("skip"); it != o.end()) d.skip = parse_skip(it->second, source);
  return d;
}

Descriptor read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open descriptor " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse(ss.str(), path.string());
}

std::optional<uint64_t> dimension(const Descriptor& d, std::string_view name) {
  const Dimensions& x = d.dims;
  if (name == "hidden_size") return x.hidden_size;
  if (name == "num_hidden_layers") return x.num_hidden_layers;
  if (name == "vocab_size") return x.vocab_size;
  if (name == "num_attention_heads" && x.num_attention_heads) return *x.num_attention_heads;
  if (name == "num_key_value_heads" && x.num_key_value_heads) return *x.num_key_value_heads;
  if (name == "head_dim" && x.head_dim) return *x.head_dim;
  if (name == "intermediate_size" && x.intermediate_size) return *x.intermediate_size;
  if (name == "num_experts" && x.num_experts) return *x.num_experts;
  if (name == "experts_per_token" && x.experts_per_token) return *x.experts_per_token;
  if (name == "shared_experts" && x.shared_experts) return *x.shared_experts;
  return std::nullopt;
}

}  // namespace model::descriptor
