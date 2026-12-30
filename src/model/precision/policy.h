#pragma once
// Mixed-precision policy by tensor role (item 5 of the more-models plan).
//
// A policy assigns weight and compute precision from semantic roles, with protected floors for sensitive roles and
// explicit opt-in modes for load-time quantisation. It resolves against a descriptor's tensor-role mapping and
// reports every change from the source precision (never silently). Host only: no card or weight payload.
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/json.h"
#include "model/descriptor/mapping.h"

namespace model::precision {

inline constexpr std::string_view kPolicySchema = "b70.precision-policy.v1";

enum class Mode : uint8_t { Preserve, Auto, Hybrid, Strict, W4A16, W8A8 };
std::string_view mode_name(Mode m);
std::optional<Mode> parse_mode(std::string_view s);

enum class Precision : uint8_t { Source, Unknown, Fp32, Bf16, Fp16, Fp8, Int8, Int4, Int3 };
std::string_view precision_name(Precision p);
std::optional<Precision> parse_precision(std::string_view s);
int precision_rank(Precision p);   // rough bits/precision order; Unknown/Source = -1
bool is_quantized_precision(Precision p);

enum class KvCache : uint8_t { Source, Bf16, Int8, Fp8 };
std::string_view kv_cache_name(KvCache k);
std::optional<KvCache> parse_kv_cache(std::string_view s);

enum class RoleKind : uint8_t {
  Embedding,
  OutputHead,
  Norm,
  Router,
  State,
  HyperConnection,
  SharedExpert,
  RoutedExpert,
  Attention,
  LinearAttention,
  Mlp,
  PleNgram,
  Vision,
  Audio,
  Drafter,
  Unknown,
};
std::string_view role_kind_name(RoleKind k);
RoleKind classify_role(std::string_view role);

struct RoleProfile {
  Precision weight_floor = Precision::Int4;
  Precision compute_floor = Precision::Int8;
  Precision default_compute = Precision::Bf16;
  bool protected_role = false;
};
RoleProfile role_profile(RoleKind k);

struct Override {
  std::optional<std::string> role_pattern;   // glob with '*' and '?', matched against the expanded role
  std::optional<RoleKind> kind;
  std::optional<Precision> weight;
  std::optional<Precision> compute;
  std::string reason;
};

struct PrecisionPolicy {
  std::string source;
  std::string schema = std::string(kPolicySchema);
  Mode mode = Mode::Auto;
  KvCache kv = KvCache::Bf16;
  Precision state = Precision::Fp32;
  std::vector<Override> overrides;
};

PrecisionPolicy default_policy();
PrecisionPolicy parse_policy(std::string_view text, std::string_view source = "<precision-policy>");
PrecisionPolicy read_policy_file(const std::filesystem::path& path);

enum class Selection : uint8_t { Default, Mode, Override };
std::string_view selection_name(Selection s);

struct RoleResolution {
  std::string role;
  RoleKind kind = RoleKind::Unknown;
  Precision source_precision = Precision::Unknown;
  Precision weight = Precision::Source;       // Source, or an explicit/derived choice
  Precision compute = Precision::Bf16;
  Precision resolved_weight = Precision::Unknown;   // weight with Source resolved to source_precision
  Selection weight_selected_by = Selection::Default;
  Selection compute_selected_by = Selection::Default;
  RoleProfile profile;
  bool source_changed = false;
  bool quantized_from_plain = false;
  bool lossy_transform = false;
  bool source_below_floor = false;
  bool protected_role = false;
  std::string override_reason;
};

struct PrecisionResolution {
  Mode mode = Mode::Auto;
  KvCache kv = KvCache::Bf16;
  Precision state = Precision::Fp32;
  std::vector<RoleResolution> roles;
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
  bool ok() const { return errors.empty(); }
};

// `mapping` comes from a descriptor inspection (or any RoleBinding list). Roles are resolved in input order.
PrecisionResolution resolve_precision(const PrecisionPolicy& policy, const model::descriptor::MappingResult& mapping);

std::string render_precision_text(const PrecisionResolution& r);
std::string render_precision_json(const PrecisionResolution& r);

}  // namespace model::precision
