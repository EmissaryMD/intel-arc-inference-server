// Host tests for mixed-precision role policy parsing and resolution (item 5 foundation).
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

#include "check.h"
#include "model/precision/policy.h"

namespace {

using namespace model::precision;
using model::descriptor::MappingResult;
using model::descriptor::RoleBinding;
using model::descriptor::SourceEncoding;

void expect_throw(const std::string& what, const std::function<void()>& fn) {
  bool thrown = false;
  try {
    fn();
  } catch (const std::exception& e) {
    thrown = true;
    const std::string msg = e.what();
    if (msg.find(what) == std::string::npos) {
      std::fprintf(stderr, "message '%s' does not contain '%s'\n", msg.c_str(), what.c_str());
      std::exit(1);
    }
  }
  CHECK(thrown);
}

RoleBinding role(std::string name, SourceEncoding enc, std::string dtype) {
  RoleBinding b;
  b.role = std::move(name);
  b.pattern = "x";
  b.encoding = enc;
  b.dtype = std::move(dtype);
  b.tensors[""] = "x";
  b.exact_route = true;
  return b;
}

MappingResult sample_mapping() {
  MappingResult m;
  m.roles = {
      role("embedding", SourceEncoding::Plain, "BF16"),
      role("lm_head", SourceEncoding::Plain, "BF16"),
      role("layer.0.input_layernorm", SourceEncoding::Plain, "BF16"),
      role("layer.0.self_attn.q_proj", SourceEncoding::Gptq, "I32"),
      role("layer.0.mlp.gate_proj", SourceEncoding::Plain, "BF16"),
      role("layer.0.moe.router", SourceEncoding::Plain, "F32"),
      role("layer.0.linear_attn.conv1d", SourceEncoding::Plain, "BF16"),
      role("layer.0.self_attn.shared_expert.down_proj", SourceEncoding::Plain, "BF16"),
      role("layer.0.moe.experts.gate_up_proj", SourceEncoding::Gptq, "I32"),
      role("model.visual.proj", SourceEncoding::Plain, "BF16"),
  };
  return m;
}

const RoleResolution* find_role(const PrecisionResolution& r, std::string_view role) {
  for (const auto& x : r.roles)
    if (x.role == role) return &x;
  return nullptr;
}

void test_parse() {
  const PrecisionPolicy p = parse_policy(R"JSONC(
{
  // policy with comments
  "schema": "b70.precision-policy.v1",
  "mode": "hybrid",
  "kv_cache": "int8",
  "state": "fp32",
  "overrides": [
    {"role": "layer.*.self_attn.q_proj", "weight": "bf16", "compute": "bf16", "reason": "keep attention high precision"},
    {"kind": "mlp", "weight": "int8"}
  ]
}
)JSONC",
                                           "policy.jsonc");
  CHECK(p.mode == Mode::Hybrid);
  CHECK(p.kv == KvCache::Int8);
  CHECK(p.state == Precision::Fp32);
  CHECK_EQ(p.overrides.size(), size_t(2));
  CHECK(p.overrides[0].role_pattern.has_value());
  CHECK_EQ(*p.overrides[0].role_pattern, std::string("layer.*.self_attn.q_proj"));
  CHECK(p.overrides[0].weight.value() == Precision::Bf16);
  CHECK(p.overrides[0].compute.value() == Precision::Bf16);
  CHECK_EQ(p.overrides[0].reason, std::string("keep attention high precision"));
  CHECK(p.overrides[1].kind.value() == RoleKind::Mlp);
  CHECK(p.overrides[1].weight.value() == Precision::Int8);

  const PrecisionPolicy d = default_policy();
  CHECK(d.mode == Mode::Auto && d.kv == KvCache::Bf16 && d.state == Precision::Fp32);

  expect_throw("missing required string", [] { (void)parse_policy("{}"); });
  expect_throw("unsupported schema", [] { (void)parse_policy(R"({"schema":"x"})"); });
  expect_throw("unknown key", [] {
    (void)parse_policy(R"({"schema":"b70.precision-policy.v1","nope":1})");
  });
  expect_throw("unknown mode", [] {
    (void)parse_policy(R"({"schema":"b70.precision-policy.v1","mode":"fast"})");
  });
  expect_throw("unknown KV cache", [] {
    (void)parse_policy(R"({"schema":"b70.precision-policy.v1","kv_cache":"int4"})");
  });
  expect_throw("state precision must be fp32", [] {
    (void)parse_policy(R"({"schema":"b70.precision-policy.v1","state":"bf16"})");
  });
  expect_throw("needs a role pattern, a kind, or both", [] {
    (void)parse_policy(R"({"schema":"b70.precision-policy.v1","overrides":[{"weight":"bf16"}]})");
  });
  expect_throw("needs weight and/or compute", [] {
    (void)parse_policy(
        R"({"schema":"b70.precision-policy.v1","overrides":[{"role":"x","reason":"no action"}]})");
  });
  expect_throw("unknown precision", [] {
    (void)parse_policy(
        R"({"schema":"b70.precision-policy.v1","overrides":[{"role":"x","weight":"fp4"}]})");
  });
  expect_throw("'source' is not a compute precision", [] {
    (void)parse_policy(
        R"({"schema":"b70.precision-policy.v1","overrides":[{"role":"x","compute":"source"}]})");
  });
  expect_throw("unknown role kind", [] {
    (void)parse_policy(
        R"({"schema":"b70.precision-policy.v1","overrides":[{"kind":"mystery","weight":"bf16"}]})");
  });
}

void test_classification() {
  CHECK(classify_role("embedding") == RoleKind::Embedding);
  CHECK(classify_role("model.embed_tokens.weight") == RoleKind::Embedding);
  CHECK(classify_role("lm_head.weight") == RoleKind::OutputHead);
  CHECK(classify_role("layer.3.input_layernorm.weight") == RoleKind::Norm);
  CHECK(classify_role("layer.0.linear_attn.norm.weight") == RoleKind::Norm);
  CHECK(classify_role("layer.0.moe.router") == RoleKind::Router);
  CHECK(classify_role("layer.0.linear_attn.conv1d") == RoleKind::State);
  CHECK(classify_role("layer.0.hc_mix") == RoleKind::HyperConnection);
  CHECK(classify_role("layer.0.self_attn.shared_expert.down_proj") == RoleKind::SharedExpert);
  CHECK(classify_role("layer.0.mlp.experts.gate_up_proj") == RoleKind::RoutedExpert);
  CHECK(classify_role("layer.0.self_attn.o_proj") == RoleKind::Attention);
  CHECK(classify_role("layer.0.linear_attn.in_proj_qkv") == RoleKind::LinearAttention);
  CHECK(classify_role("layer.0.mlp.gate_proj") == RoleKind::Mlp);
  CHECK(classify_role("layer.1.ple_embed") == RoleKind::PleNgram);
  CHECK(classify_role("model.visual.proj") == RoleKind::Vision);
  CHECK(classify_role("audio.encoder.0") == RoleKind::Audio);
  CHECK(classify_role("drafter.tap") == RoleKind::Drafter);
  CHECK(classify_role("mystery") == RoleKind::Unknown);

  CHECK(role_profile(RoleKind::Norm).weight_floor == Precision::Fp32);
  CHECK(role_profile(RoleKind::Norm).compute_floor == Precision::Fp32);
  CHECK(role_profile(RoleKind::Norm).protected_role);
  CHECK(role_profile(RoleKind::Router).compute_floor == Precision::Fp32);
  CHECK(role_profile(RoleKind::Mlp).weight_floor == Precision::Int4);
  CHECK(role_profile(RoleKind::Mlp).compute_floor == Precision::Int8);

  // Quantized source bits refine the source precision: an int8 GPTQ source is not assumed int4.
  RoleBinding int8 = role("layer.0.self_attn.o_proj", SourceEncoding::Gptq, "I32");
  int8.source_bits = 8;
  MappingResult one;
  one.roles.push_back(int8);
  const PrecisionResolution rr = resolve_precision(default_policy(), one);
  CHECK(rr.ok());
  CHECK(rr.roles[0].source_precision == Precision::Int8);
  CHECK(rr.roles[0].resolved_weight == Precision::Int8);
  RoleBinding int3 = role("layer.0.mlp.experts.down_proj", SourceEncoding::Gptq, "I32");
  int3.source_bits = 3;
  MappingResult two;
  two.roles.push_back(int3);
  const PrecisionResolution r3 = resolve_precision(default_policy(), two);
  CHECK(r3.ok());
  CHECK(r3.roles[0].source_precision == Precision::Int3);
  CHECK(r3.roles[0].kind == RoleKind::RoutedExpert);
}

void test_auto_preserve() {
  const MappingResult m = sample_mapping();
  for (const Mode mode : {Mode::Auto, Mode::Preserve, Mode::Hybrid}) {
    PrecisionPolicy p = default_policy();
    p.mode = mode;
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(r.ok());
    CHECK(r.errors.empty());
    const RoleResolution* emb = find_role(r, "embedding");
    CHECK(emb && emb->weight == Precision::Source && emb->resolved_weight == Precision::Bf16 && !emb->source_changed);
    const RoleResolution* norm = find_role(r, "layer.0.input_layernorm");
    CHECK(norm && norm->weight == Precision::Fp32 && norm->resolved_weight == Precision::Fp32);
    CHECK(norm->source_changed && !norm->lossy_transform && norm->protected_role);
    const RoleResolution* q = find_role(r, "layer.0.self_attn.q_proj");
    CHECK(q && q->source_precision == Precision::Int4 && q->weight == Precision::Source);
    CHECK(q->resolved_weight == Precision::Int4 && !q->source_changed);
    const RoleResolution* router = find_role(r, "layer.0.moe.router");
    CHECK(router && router->compute == Precision::Fp32 && router->resolved_weight == Precision::Fp32);
    const RoleResolution* conv = find_role(r, "layer.0.linear_attn.conv1d");
    CHECK(conv && conv->kind == RoleKind::State && conv->weight == Precision::Fp32 && conv->source_changed);
    const RoleResolution* head = find_role(r, "lm_head");
    CHECK(head && head->resolved_weight == Precision::Bf16 && head->compute == Precision::Fp32);
    CHECK(r.warnings.empty());
  }
  const std::string text = render_precision_text(resolve_precision(default_policy(), m));
  CHECK(text.find("precision policy: mode=auto kv_cache=bf16 state=fp32") != std::string::npos);
  CHECK(text.find("precision result: OK") != std::string::npos);
  const std::string json = render_precision_json(resolve_precision(default_policy(), m));
  CHECK(json.find("\"ok\":true") != std::string::npos);
  CHECK(json.find("\"role\":\"layer.0.self_attn.q_proj\"") != std::string::npos);
}

void test_strict_and_modes() {
  const MappingResult m = sample_mapping();
  {
    PrecisionPolicy p = default_policy();
    p.mode = Mode::Strict;
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(r.ok());
    const RoleResolution* q = find_role(r, "layer.0.self_attn.q_proj");
    CHECK(q && q->weight == Precision::Bf16 && q->resolved_weight == Precision::Bf16);
    CHECK(q->source_changed && q->lossy_transform);
    bool warned = false;
    for (const auto& w : r.warnings) warned = warned || w.find("self_attn.q_proj") != std::string::npos;
    CHECK(warned);
    const RoleResolution* norm = find_role(r, "layer.0.input_layernorm");
    CHECK(norm && norm->resolved_weight == Precision::Fp32 && !norm->lossy_transform);
    const RoleResolution* head = find_role(r, "lm_head");
    CHECK(head && head->resolved_weight == Precision::Fp32);
  }
  {
    PrecisionPolicy p = default_policy();
    p.mode = Mode::W4A16;
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(r.ok());
    const RoleResolution* mlp = find_role(r, "layer.0.mlp.gate_proj");
    CHECK(mlp && mlp->weight == Precision::Int4 && mlp->resolved_weight == Precision::Int4);
    CHECK(mlp->quantized_from_plain && mlp->lossy_transform && mlp->source_changed);
    const RoleResolution* q = find_role(r, "layer.0.self_attn.q_proj");
    CHECK(q && q->resolved_weight == Precision::Int4 && !q->quantized_from_plain && !q->lossy_transform);
    const RoleResolution* shared = find_role(r, "layer.0.self_attn.shared_expert.down_proj");
    CHECK(shared && shared->resolved_weight == Precision::Int4 && shared->quantized_from_plain);
    const RoleResolution* norm = find_role(r, "layer.0.input_layernorm");
    CHECK(norm && norm->resolved_weight == Precision::Fp32 && !norm->lossy_transform);
    const RoleResolution* head = find_role(r, "lm_head");
    CHECK(head && head->resolved_weight == Precision::Bf16 && head->compute == Precision::Fp32);
  }
  {
    PrecisionPolicy p = default_policy();
    p.mode = Mode::W8A8;
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(r.ok());
    const RoleResolution* mlp = find_role(r, "layer.0.mlp.gate_proj");
    CHECK(mlp && mlp->resolved_weight == Precision::Int8 && mlp->compute == Precision::Int8);
    CHECK(mlp->quantized_from_plain && mlp->lossy_transform);
    const RoleResolution* norm = find_role(r, "layer.0.input_layernorm");
    CHECK(norm && norm->compute == Precision::Fp32);
  }
}

void test_overrides_and_floors() {
  const MappingResult m = sample_mapping();
  {
    const PrecisionPolicy p = parse_policy(R"({
      "schema":"b70.precision-policy.v1",
      "mode":"auto",
      "overrides":[
        {"role":"layer.*.self_attn.q_proj","weight":"bf16","compute":"bf16","reason":"sensitive attention"}
      ]
    })");
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(r.ok());
    const RoleResolution* q = find_role(r, "layer.0.self_attn.q_proj");
    CHECK(q && q->resolved_weight == Precision::Bf16 && q->compute == Precision::Bf16);
    CHECK(q->weight_selected_by == Selection::Override && q->compute_selected_by == Selection::Override);
    CHECK_EQ(q->override_reason, std::string("sensitive attention"));
    CHECK(q->source_changed && q->lossy_transform);
  }
  {
    const PrecisionPolicy p = parse_policy(R"({
      "schema":"b70.precision-policy.v1",
      "overrides":[{"role":"layer.0.input_layernorm","weight":"bf16"}]
    })");
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(!r.ok());
    bool saw = false;
    for (const auto& e : r.errors) saw = saw || e.find("layer.0.input_layernorm") != std::string::npos;
    CHECK(saw);
  }
  {
    const PrecisionPolicy p = parse_policy(R"({
      "schema":"b70.precision-policy.v1",
      "overrides":[{"role":"layer.0.moe.router","compute":"bf16"}]
    })");
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(!r.ok());
    bool saw = false;
    for (const auto& e : r.errors) saw = saw || e.find("compute floor") != std::string::npos;
    CHECK(saw);
  }
  {
    const PrecisionPolicy p = parse_policy(R"({
      "schema":"b70.precision-policy.v1",
      "overrides":[{"role":"nobody.*.matches","weight":"bf16"}]
    })");
    const PrecisionResolution r = resolve_precision(p, m);
    CHECK(r.ok());
    bool warned = false;
    for (const auto& w : r.warnings) warned = warned || w.find("matched no role") != std::string::npos;
    CHECK(warned);
  }
  {
    // Source below a protected floor is preserved with a warning, not silently rewritten or errored.
    MappingResult low = sample_mapping();
    low.roles[0] = role("embedding", SourceEncoding::Gptq, "I32");
    const PrecisionResolution r = resolve_precision(default_policy(), low);
    const RoleResolution* emb = find_role(r, "embedding");
    CHECK(emb && emb->source_precision == Precision::Int4 && emb->source_below_floor);
    bool warned = false;
    for (const auto& w : r.warnings) warned = warned || w.find("below the embedding weight floor") != std::string::npos;
    CHECK(warned);
  }
}

}  // namespace

int main() {
  test_parse();
  test_classification();
  test_auto_preserve();
  test_strict_and_modes();
  test_overrides_and_floors();
  std::printf("precision_policy_test: OK\n");
  return 0;
}
