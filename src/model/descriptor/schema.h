#pragma once
// Declarative model descriptors (item 2 of the more-models plan, docs/22-model-descriptors.md).
//
// A descriptor says what the engine needs to know about a model before a plug-in exists: identity and the
// checkpoint fields it is held against, its dimensions and layer stack, the optional architecture summary, and
// the tensor-role rules that map checkpoint tensor names to engine roles. It is data, not a plug-in: the
// inspection path reads it without a card or a checkpoint weight loaded.
//
// The file is JSON with `//` and `/* ... */` comments. Unknown keys are errors, as in a model's config.jsonc.
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/json.h"

namespace model::descriptor {

inline constexpr std::string_view kSchema = "b70.model-descriptor.v1";

struct Identity {
  std::string name;
  std::string model_type;
  std::vector<std::string> architectures;
  std::optional<std::string> chat_format;
  std::optional<uint64_t> context_length;
};

struct Dimensions {
  uint32_t hidden_size = 0;
  uint32_t num_hidden_layers = 0;
  uint32_t vocab_size = 0;
  std::optional<uint32_t> num_attention_heads;
  std::optional<uint32_t> num_key_value_heads;
  std::optional<uint32_t> head_dim;
  std::optional<uint32_t> intermediate_size;
  std::optional<uint32_t> num_experts;
  std::optional<uint32_t> experts_per_token;
  std::optional<uint32_t> shared_experts;
};

// One run of layers in the model's layer stack, in order. `kind` is the engine layer family (`attention`,
// `linear_attention`, `moe`, `dense`, ...); `block` optionally names the kernel/shared block variant
// (`gqa`, `gdn`, `qsa`, `swiglu`, ...).
struct LayerSegment {
  std::string kind;
  std::optional<std::string> block;
  uint32_t count = 0;
};

struct RopeSpec {
  std::string kind;
  uint32_t dim = 0;
  double theta = 0.0;
  std::optional<uint32_t> sections;   // mRoPE sections count, when the kind needs it
};

struct AttentionSpec {
  std::string kind;
  RopeSpec rope;
  bool qk_norm = false;
  uint32_t sliding_window = 0;
};

struct MlpSpec {
  std::string kind = "swiglu";
  bool bias = false;
};

struct MediaSpec {
  bool image = false;
  bool audio = false;
};

// A role says which checkpoint tensors fill it. `pattern` is a template with an optional `{layer}` placeholder;
// it matches a tensor whose name equals the expanded pattern or is the expanded pattern plus a known tensor
// suffix such as `.weight`, `.qweight`, `.scales`, `.bias`. `role` may also contain `{layer}` and is expanded
// with the same number. `shape` is an optional list of dimension names or numbers for plain tensors.
struct RoleSpec {
  std::string role;
  std::string pattern;
  bool required = true;
  std::vector<std::string> shape;
};

struct SkipSpec {
  std::string pattern;
  std::string reason;
};

struct Descriptor {
  std::string source;   // file the descriptor was read from (diagnostics only)
  std::string schema = std::string(kSchema);
  Identity identity;
  Dimensions dims;
  std::vector<LayerSegment> layer_stack;
  std::optional<AttentionSpec> attention;
  MlpSpec mlp;
  MediaSpec media;
  std::vector<RoleSpec> roles;
  std::vector<SkipSpec> skip;
};

// Reads and validates a descriptor file. Throws std::runtime_error with the file and field path on any error.
Descriptor read_file(const std::filesystem::path& path);

// Parses and validates a descriptor from JSON text. `source` only labels messages.
Descriptor parse(std::string_view text, std::string_view source = "<descriptor>");

// Drops `//` and `/* ... */` comments outside strings, keeping line breaks and byte positions so JSON errors still
// point at the right place. Throws on an unterminated block comment or string.
std::string strip_comments(std::string_view text, std::string_view source = "<descriptor>");

// Dimension lookup by the names accepted in RoleSpec::shape.
std::optional<uint64_t> dimension(const Descriptor& d, std::string_view name);

}  // namespace model::descriptor
