// Host tests for declarative model descriptors: JSONC schema, tensor-role mapping, quantization companion
// grouping, config agreement and inspection output. No card and no checkpoint weights are read.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "check.h"
#include "common/json.h"
#include "model/descriptor/inspect.h"
#include "model/descriptor/mapping.h"
#include "model/descriptor/schema.h"

namespace {

using namespace model::descriptor;
namespace fs = std::filesystem;

void expect_throw(const std::string& what, const std::function<void()>& fn) {
  bool thrown = false;
  try {
    fn();
  } catch (const std::exception& e) {
    thrown = true;
    const std::string msg = e.what();
    if (msg.find(what) == std::string::npos) {
      std::fprintf(stderr, "exception message '%s' does not contain '%s'\n", msg.c_str(), what.c_str());
      std::exit(1);
    }
  }
  CHECK(thrown);
}

Descriptor dense_descriptor() {
  return parse(R"JSONC(
{
  // a minimal descriptor: comments and a trailing line comment are accepted
  "schema": "b70.model-descriptor.v1",
  "identity": {
    "name": "TinyDense",
    "model_type": "tiny",
    "architectures": ["TinyForCausalLM"],
    "chat_format": "qwen_xml",
    "context_length": 64
  },
  "dimensions": {
    "hidden_size": 4,
    "num_hidden_layers": 1,
    "vocab_size": 32,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 2,
    "intermediate_size": 8
  },
  "layer_stack": [{"kind": "attention", "block": "gqa", "count": 1}],
  "attention": {"kind": "gqa", "rope": {"kind": "full", "dim": 2, "theta": 10000}, "qk_norm": false},
  "mlp": {"kind": "swiglu", "bias": false},
  "media": {"image": false, "audio": false},
  "roles": [
    {"role": "embedding", "pattern": "model.embed_tokens", "shape": ["vocab_size", "hidden_size"]},
    {"role": "layer.{layer}.input_layernorm", "pattern": "model.layers.{layer}.input_layernorm", "shape": ["hidden_size"]},
    {"role": "layer.{layer}.self_attn.q_proj", "pattern": "model.layers.{layer}.self_attn.q_proj"},
    {"role": "layer.{layer}.self_attn.k_proj", "pattern": "model.layers.{layer}.self_attn.k_proj"},
    {"role": "lm_head", "pattern": "lm_head", "shape": ["vocab_size", "hidden_size"]},
    {"role": "optional_probe", "pattern": "probe", "required": false},
    {"role": "metadata_probe", "pattern": "metadata", "required": false}
  ],
  "skip": [
    {"pattern": "mtp", "reason": "MTP head is not used by this checkpoint test"},
    {"pattern": "model.visual", "reason": "vision tower is represented separately"}
  ]
}
)JSONC",
               "tiny.jsonc");
}

std::vector<TensorHeader> dense_tensors() {
  return {
      {"model.embed_tokens.weight", "BF16", {32, 4}},
      {"model.layers.0.input_layernorm.weight", "BF16", {4}},
      {"model.layers.0.self_attn.q_proj.qweight", "I32", {4, 4}},
      {"model.layers.0.self_attn.q_proj.scales", "F16", {4, 4}},
      {"model.layers.0.self_attn.q_proj.qzeros", "I32", {4, 1}},
      {"model.layers.0.self_attn.q_proj.g_idx", "I32", {4}},
      {"model.layers.0.self_attn.k_proj.weight", "BF16", {4, 4}},
      {"lm_head.weight", "BF16", {32, 4}},
      {"mtp.0.weight", "BF16", {4, 4}},
  };
}

const RoleBinding* find_role(const MappingResult& r, std::string_view role) {
  for (const auto& b : r.roles)
    if (b.role == role) return &b;
  return nullptr;
}

void write_file(const fs::path& p, const std::string& bytes) {
  std::ofstream f(p, std::ios::binary);
  CHECK(f.good());
  f.write(bytes.data(), std::streamsize(bytes.size()));
}

// A valid single-tensor safetensors file (one BF16 tensor [32, 4], 256 zero bytes).
void write_snapshot(const fs::path& dir, bool mismatched_embedding = false) {
  fs::create_directories(dir);
  write_file(dir / "config.json",
             R"({"model_type":"tiny","architectures":["TinyForCausalLM"],"hidden_size":4,
                 "num_hidden_layers":1,"vocab_size":32,"max_position_embeddings":64,
                 "num_attention_heads":2,"num_key_value_heads":2,"head_dim":2,"intermediate_size":8})");
  const std::string header =
      R"({"model.embed_tokens.weight":{"dtype":"BF16","shape":[32,4],"data_offsets":[0,256]}})";
  const uint64_t n = header.size();
  std::string file;
  file.resize(8);
  std::memcpy(file.data(), &n, 8);
  file += header;
  file.append(256, '\0');
  write_file(dir / "model.safetensors", file);
  if (mismatched_embedding) {
    // The header is fine; this flag is reserved for future multi-shard cases.
  }
}

void test_schema() {
  const Descriptor d = dense_descriptor();
  CHECK_EQ(d.schema, std::string(kSchema));
  CHECK_EQ(d.identity.name, std::string("TinyDense"));
  CHECK_EQ(d.dims.hidden_size, uint32_t(4));
  CHECK_EQ(d.layer_stack.size(), size_t(1));
  CHECK_EQ(d.layer_stack[0].count, uint32_t(1));
  CHECK(d.attention.has_value());
  CHECK_EQ(d.attention->rope.dim, uint32_t(2));
  CHECK_EQ(d.roles.size(), size_t(7));

  // Comments inside strings are preserved, and block comments keep line breaks.
  const std::string stripped = strip_comments("{\"a\":\"http://x/*y*/\", // gone\n \"b\":1 /* gone\n too */}");
  CHECK(stripped.find("http://x/*y*/") != std::string::npos);
  CHECK(stripped.find("gone") == std::string::npos);
  CHECK(stripped.find('\n') != std::string::npos);

  expect_throw("unterminated block comment", [] { (void)parse("{\"a\":1 /*"); });
  expect_throw("missing required", [] { (void)parse("{}"); });
  expect_throw("unknown key", [] { (void)parse(R"({"schema":"b70.model-descriptor.v1","bogus":1})"); });
  expect_throw("unsupported schema", [] { (void)parse(R"({"schema":"other.v1"})"); });
  expect_throw("counts sum to 2", [] {
    (void)parse(R"({
      "schema":"b70.model-descriptor.v1",
      "identity":{"name":"x","model_type":"x","architectures":["X"]},
      "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":8},
      "layer_stack":[{"kind":"attention","count":2}],
      "roles":[{"role":"embedding","pattern":"embed"}]
    })");
  });
  expect_throw("must both contain '{layer}'", [] {
    (void)parse(R"({
      "schema":"b70.model-descriptor.v1",
      "identity":{"name":"x","model_type":"x","architectures":["X"]},
      "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":8},
      "layer_stack":[{"kind":"attention","count":1}],
      "roles":[{"role":"layer.{layer}.q","pattern":"q"}]
    })");
  });
  expect_throw("unknown dimension", [] {
    (void)parse(R"({
      "schema":"b70.model-descriptor.v1",
      "identity":{"name":"x","model_type":"x","architectures":["X"]},
      "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":8},
      "layer_stack":[{"kind":"attention","count":1}],
      "roles":[{"role":"embedding","pattern":"embed","shape":["hidden_size","nope"]}]
    })");
  });
  expect_throw("duplicate role", [] {
    (void)parse(R"({
      "schema":"b70.model-descriptor.v1",
      "identity":{"name":"x","model_type":"x","architectures":["X"]},
      "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":8},
      "layer_stack":[{"kind":"attention","count":1}],
      "roles":[{"role":"embedding","pattern":"embed"},{"role":"embedding","pattern":"other"}]
    })");
  });
  expect_throw("num_key_value_heads", [] {
    (void)parse(R"({
      "schema":"b70.model-descriptor.v1",
      "identity":{"name":"x","model_type":"x","architectures":["X"]},
      "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":8,
                    "num_attention_heads":2,"num_key_value_heads":4},
      "layer_stack":[{"kind":"attention","count":1}],
      "roles":[{"role":"embedding","pattern":"embed"}]
    })");
  });
}

void test_mapping() {
  const Descriptor d = dense_descriptor();
  const MappingResult r = map_tensors(d, dense_tensors());
  CHECK(r.ok());
  CHECK_EQ(r.missing.size(), size_t(0));
  CHECK_EQ(r.unknown.size(), size_t(0));
  CHECK_EQ(r.skipped.size(), size_t(1));
  CHECK_EQ(r.skipped[0].name, std::string("mtp.0.weight"));
  CHECK_EQ(r.roles.size(), size_t(5));   // optional probe is absent, not listed

  const RoleBinding* q = find_role(r, "layer.0.self_attn.q_proj");
  CHECK(q != nullptr);
  CHECK(q->encoding == SourceEncoding::Gptq);
  CHECK(q->exact_route);
  CHECK_EQ(q->layer.value(), uint32_t(0));
  CHECK_EQ(q->tensors.size(), size_t(4));
  CHECK_EQ(q->tensors.at(".qweight"), std::string("model.layers.0.self_attn.q_proj.qweight"));
  CHECK_EQ(q->dtype, std::string("I32"));

  const RoleBinding* embed = find_role(r, "embedding");
  CHECK(embed != nullptr);
  CHECK(embed->encoding == SourceEncoding::Plain);
  CHECK_EQ(embed->encoding_detail, std::string("BF16"));
  CHECK_EQ(embed->shape.size(), size_t(2));
  CHECK_EQ(embed->shape[0], uint64_t(32));

  // Missing required role.
  auto tensors = dense_tensors();
  tensors.erase(tensors.begin() + 6);   // k_proj
  MappingResult missing = map_tensors(d, tensors);
  CHECK(!missing.ok());
  CHECK_EQ(missing.missing.size(), size_t(1));
  CHECK(missing.missing[0].find("layer.0.self_attn.k_proj") != std::string::npos);

  // Unknown tensor.
  tensors = dense_tensors();
  tensors.push_back({"unexpected.weight", "BF16", {4}});
  MappingResult unknown = map_tensors(d, tensors);
  CHECK(!unknown.ok());
  CHECK_EQ(unknown.unknown.size(), size_t(1));
  CHECK_EQ(unknown.unknown[0].name, std::string("unexpected.weight"));

  // GPTQ without scales.
  tensors = dense_tensors();
  tensors.erase(std::remove_if(tensors.begin(), tensors.end(), [](const TensorHeader& t) {
                  return t.name.ends_with(".scales");
                }),
                tensors.end());
  MappingResult noscales = map_tensors(d, tensors);
  CHECK(!noscales.ok());
  CHECK(!noscales.errors.empty());
  CHECK(noscales.errors[0].find(".qweight without .scales") != std::string::npos);
  CHECK(!find_role(noscales, "layer.0.self_attn.q_proj")->exact_route);

  // Shape mismatch on a plain tensor.
  tensors = dense_tensors();
  for (auto& t : tensors)
    if (t.name == "model.embed_tokens.weight") t.shape = {31, 4};
  MappingResult shape = map_tensors(d, tensors);
  CHECK(!shape.ok());
  bool seen = false;
  for (const auto& e : shape.errors) seen = seen || e.find("descriptor expects 32") != std::string::npos;
  CHECK(seen);

  // Unsupported plain dtype is reported, not silently accepted.
  tensors = dense_tensors();
  tensors[0].dtype = "F8_E4M3";
  MappingResult unsupported = map_tensors(d, tensors);
  CHECK(!unsupported.ok());
  const RoleBinding* bad = find_role(unsupported, "embedding");
  CHECK(bad && bad->encoding == SourceEncoding::Unsupported && !bad->exact_route);

  // Integer metadata tables are plain exact-byte roles, not unsupported floating weights.
  tensors = dense_tensors();
  tensors.push_back({"metadata", "I64", {4}});
  MappingResult meta = map_tensors(d, tensors);
  CHECK(meta.ok());
  const RoleBinding* m = find_role(meta, "metadata_probe");
  CHECK(m && m->encoding == SourceEncoding::Plain && m->exact_route && m->dtype == "I64");
}

void test_inspect() {
  const fs::path dir = fs::temp_directory_path() / ("b70_descriptor_test_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  write_snapshot(dir);

  Descriptor snap = parse(R"({
    "schema":"b70.model-descriptor.v1",
    "identity":{"name":"TinyDense","model_type":"tiny","architectures":["TinyForCausalLM"],"context_length":64},
    "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":32,"num_attention_heads":2,
                  "num_key_value_heads":2,"head_dim":2,"intermediate_size":8},
    "layer_stack":[{"kind":"attention","block":"gqa","count":1}],
    "roles":[{"role":"embedding","pattern":"model.embed_tokens","shape":["vocab_size","hidden_size"]}]
  })",
                   "snap.jsonc");
  const InspectionReport report = inspect_snapshot(snap, dir.string());
  CHECK(report.ok());
  CHECK_EQ(report.tensor_count, size_t(1));
  CHECK_EQ(report.mapping.roles.size(), size_t(1));
  CHECK(report.config_errors.empty());
  const std::string text = report.render_text();
  CHECK(text.find("model: TinyDense (tiny)") != std::string::npos);
  CHECK(text.find("result: OK") != std::string::npos);
  CHECK(text.find("embedding") != std::string::npos);
  const std::string json = report.render_json();
  CHECK(json.find("\"ok\":true") != std::string::npos);
  CHECK(json.find("\"model\":\"TinyDense\"") != std::string::npos);

  // Config disagreement is an error and makes the report fail.
  Descriptor mismatched = parse(R"({
    "schema":"b70.model-descriptor.v1",
    "identity":{"name":"TinyDense","model_type":"tiny","architectures":["TinyForCausalLM"]},
    "dimensions":{"hidden_size":8,"num_hidden_layers":1,"vocab_size":32},
    "layer_stack":[{"kind":"attention","block":"gqa","count":1}],
    "roles":[{"role":"embedding","pattern":"model.embed_tokens","shape":["vocab_size","hidden_size"]}]
  })",
                                 "snap_bad.jsonc");
  const InspectionReport bad = inspect_snapshot(mismatched, dir.string());
  CHECK(!bad.ok());
  CHECK(!bad.config_errors.empty());
  CHECK(bad.config_errors[0].find("hidden_size mismatch") != std::string::npos);

  // Direct config check: architecture mismatch and missing required fields.
  const Descriptor d = dense_descriptor();
  std::vector<std::string> errors, warnings;
  check_config(d, common::json::parse(R"({"model_type":"other","architectures":["Other"],"hidden_size":4})"),
               errors, warnings);
  CHECK(errors.size() >= 4);
  fs::remove_all(dir);
}

}  // namespace

int main() {
  test_schema();
  test_mapping();
  test_inspect();
  std::printf("model_descriptor_test: OK\n");
  return 0;
}
