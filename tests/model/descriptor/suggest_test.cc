// Host tests for descriptor draft inference from config.json + safetensors headers.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "check.h"
#include "model/descriptor/inspect.h"
#include "model/descriptor/schema.h"
#include "model/descriptor/suggest.h"

namespace {

using namespace model::descriptor;
namespace fs = std::filesystem;

struct TS {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
};

size_t elem_bytes(const std::string& dtype) {
  if (dtype == "BF16" || dtype == "F16") return 2;
  if (dtype == "F32" || dtype == "I32") return 4;
  CHECK(false);
  return 1;
}

size_t elements(const std::vector<uint64_t>& shape) {
  size_t n = 1;
  for (const uint64_t d : shape) n *= size_t(d);
  return n;
}

std::string json_escape(const std::string& s) {
  std::string out;
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

void write_snapshot(const fs::path& dir) {
  fs::create_directories(dir);
  {
    std::ofstream f(dir / "config.json");
    f << R"({"model_type":"tiny","architectures":["TinyForCausalLM"],"hidden_size":4,
             "num_hidden_layers":2,"vocab_size":32,"max_position_embeddings":64,
             "num_attention_heads":2,"num_key_value_heads":1,"head_dim":2,"intermediate_size":8})";
  }
  const std::vector<TS> ts = {
      {"model.embed_tokens.weight", "BF16", {32, 4}},
      {"model.layers.0.input_layernorm.weight", "BF16", {4}},
      {"model.layers.1.input_layernorm.weight", "BF16", {4}},
      {"model.layers.0.self_attn.q_proj.qweight", "I32", {1}},
      {"model.layers.0.self_attn.q_proj.scales", "F16", {1}},
      {"model.layers.0.self_attn.q_proj.qzeros", "I32", {1}},
      {"model.layers.0.self_attn.q_proj.g_idx", "I32", {1}},
      {"model.layers.1.self_attn.q_proj.weight", "BF16", {4, 4}},
      {"model.layers.0.self_attn.o_proj.weight", "BF16", {4, 4}},
      {"model.layers.0.mlp.gate_proj.weight", "BF16", {8, 4}},
      {"model.layers.1.mlp.gate_proj.weight", "BF16", {8, 4}},
      {"model.norm.weight", "BF16", {4}},
      {"lm_head.weight", "BF16", {32, 4}},
      {"model.visual.foo.weight", "BF16", {2, 2}},
      {"model.visual.foo.bias", "BF16", {2}},
  };
  std::string header = "{";
  size_t offset = 0;
  std::string data_zeros;
  for (size_t i = 0; i < ts.size(); ++i) {
    const size_t bytes = elements(ts[i].shape) * elem_bytes(ts[i].dtype);
    header += i ? "," : "";
    header += "\"" + json_escape(ts[i].name) + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
    for (size_t k = 0; k < ts[i].shape.size(); ++k) header += (k ? "," : "") + std::to_string(ts[i].shape[k]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
    offset += bytes;
    data_zeros.append(bytes, '\0');
  }
  header += "}";
  std::string file;
  const uint64_t n = header.size();
  file.resize(8);
  std::memcpy(file.data(), &n, 8);
  file += header;
  file += data_zeros;
  std::ofstream out(dir / "model.safetensors", std::ios::binary);
  out.write(file.data(), std::streamsize(file.size()));
}

struct GgufBytes {
  std::vector<uint8_t> b;
  void raw(const void* p, size_t n) {
    const auto* c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
  }
  void u32(uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i)));
  }
  void u64(uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i)));
  }
  void str(const std::string& s) {
    u64(s.size());
    raw(s.data(), s.size());
  }
  void meta_str(const std::string& k, const std::string& v) { str(k); u32(8); str(v); }
  void meta_u32(const std::string& k, uint32_t v) { str(k); u32(4); u32(v); }
};

void write_gguf(const fs::path& path) {
  GgufBytes out;
  out.raw("GGUF", 4);
  out.u32(3);
  out.u64(7);   // tensors
  out.u64(9);   // metadata
  out.meta_str("general.architecture", "llama");
  out.meta_str("general.name", "tiny-gguf");
  out.meta_u32("llama.block_count", 2);
  out.meta_u32("llama.embedding_length", 4);
  out.meta_u32("llama.context_length", 64);
  out.meta_u32("llama.attention.head_count", 2);
  out.meta_u32("llama.attention.head_count_kv", 1);
  out.meta_u32("llama.feed_forward_length", 8);
  out.str("tokenizer.ggml.tokens");
  out.u32(9);    // ARRAY
  out.u32(8);    // STRING
  out.u64(32);
  for (int i = 0; i < 32; ++i) out.str("t" + std::to_string(i));
  struct T {
    const char* name;
    std::vector<uint64_t> dims;
    uint64_t offset;
  };
  const std::vector<T> ts = {
      {"token_embd.weight", {4, 32}, 0},   {"blk.0.attn_q.weight", {4, 4}, 512},
      {"blk.0.attn_norm.weight", {4}, 576}, {"blk.1.attn_q.weight", {4, 4}, 592},
      {"blk.1.attn_norm.weight", {4}, 656}, {"output_norm.weight", {4}, 672},
      {"output.weight", {4, 32}, 688},
  };
  for (const auto& t : ts) {
    out.str(t.name);
    out.u32(uint32_t(t.dims.size()));
    for (const uint64_t d : t.dims) out.u64(d);
    out.u32(0);   // F32
    out.u64(t.offset);
  }
  while (out.b.size() % 32 != 0) out.b.push_back(0);
  out.b.resize(out.b.size() + 1200, 0);
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(out.b.data()), std::streamsize(out.b.size()));
}

const RoleSpec* role_with_pattern(const Descriptor& d, const std::string& pattern) {
  for (const auto& r : d.roles)
    if (r.pattern == pattern) return &r;
  return nullptr;
}

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("b70_suggest_test_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  write_snapshot(dir);

  const DescriptorDraft draft = suggest_descriptor(dir.string());
  CHECK_EQ(draft.descriptor.schema, std::string(kSchema));
  CHECK_EQ(draft.descriptor.identity.model_type, std::string("tiny"));
  CHECK_EQ(draft.descriptor.identity.architectures.size(), size_t(1));
  CHECK_EQ(*draft.descriptor.identity.context_length, uint64_t(64));
  CHECK_EQ(draft.descriptor.dims.hidden_size, uint32_t(4));
  CHECK_EQ(draft.descriptor.dims.num_hidden_layers, uint32_t(2));
  CHECK_EQ(draft.descriptor.dims.vocab_size, uint32_t(32));
  CHECK(draft.descriptor.dims.num_attention_heads.has_value());
  CHECK_EQ(*draft.descriptor.dims.num_attention_heads, uint32_t(2));
  CHECK(draft.descriptor.dims.num_key_value_heads.has_value());
  CHECK_EQ(*draft.descriptor.dims.num_key_value_heads, uint32_t(1));
  CHECK(draft.descriptor.dims.intermediate_size.has_value());
  CHECK_EQ(*draft.descriptor.dims.intermediate_size, uint32_t(8));

  CHECK_EQ(draft.descriptor.layer_stack.size(), size_t(1));
  CHECK_EQ(draft.descriptor.layer_stack[0].kind, std::string("attention"));
  CHECK(draft.descriptor.layer_stack[0].block.has_value());
  CHECK_EQ(*draft.descriptor.layer_stack[0].block, std::string("gqa"));
  CHECK_EQ(draft.descriptor.layer_stack[0].count, uint32_t(2));

  const RoleSpec* ln = role_with_pattern(draft.descriptor, "model.layers.{layer}.input_layernorm");
  CHECK(ln != nullptr);
  CHECK(ln->required);
  CHECK_EQ(ln->role, std::string("layer.{layer}.input_layernorm"));
  CHECK_EQ(ln->shape.size(), size_t(1));
  CHECK_EQ(ln->shape[0], std::string("hidden_size"));

  const RoleSpec* q = role_with_pattern(draft.descriptor, "model.layers.{layer}.self_attn.q_proj");
  CHECK(q != nullptr && q->required);
  const RoleSpec* o = role_with_pattern(draft.descriptor, "model.layers.{layer}.self_attn.o_proj");
  CHECK(o != nullptr && !o->required);

  const RoleSpec* emb = role_with_pattern(draft.descriptor, "model.embed_tokens");
  CHECK(emb != nullptr);
  CHECK_EQ(emb->role, std::string("embedding"));
  CHECK_EQ(emb->shape.size(), size_t(2));
  CHECK_EQ(emb->shape[0], std::string("vocab_size"));
  const RoleSpec* head = role_with_pattern(draft.descriptor, "lm_head");
  CHECK(head != nullptr && head->shape.size() == 2);
  const RoleSpec* fn = role_with_pattern(draft.descriptor, "model.norm");
  CHECK(fn != nullptr && fn->role == "final_norm");

  CHECK_EQ(draft.descriptor.skip.size(), size_t(1));
  CHECK_EQ(draft.descriptor.skip[0].pattern, std::string("model.visual"));
  CHECK(draft.jsonc.find("model.visual") != std::string::npos);

  bool optional_warned = false, unverified_warned = false;
  for (const auto& w : draft.warnings) {
    optional_warned = optional_warned || w.find("o_proj") != std::string::npos;
    unverified_warned = unverified_warned || w.find("unverified") != std::string::npos;
  }
  CHECK(optional_warned);
  CHECK(!unverified_warned);

  // The rendered draft parses back and inspection of the same snapshot succeeds with it.
  const Descriptor reparsed = parse(draft.jsonc, "rendered.jsonc");
  CHECK_EQ(reparsed.roles.size(), draft.descriptor.roles.size());
  const InspectionReport report = inspect_snapshot(draft.descriptor, dir.string());
  CHECK(report.ok());
  CHECK_EQ(report.mapping.skipped.size(), size_t(2));   // model.visual.foo.weight + .bias
  CHECK(report.mapping.unknown.empty());
  CHECK(report.mapping.missing.empty());
  // GGUF metadata + tensor-name draft inference.
  const fs::path gguf = fs::temp_directory_path() / ("b70_suggest_test_" + std::to_string(::getpid()) + ".gguf");
  write_gguf(gguf);
  const DescriptorDraft gd = suggest_descriptor_from_gguf(gguf.string());
  CHECK_EQ(gd.descriptor.identity.model_type, std::string("llama"));
  CHECK_EQ(gd.descriptor.identity.name, std::string("tiny-gguf"));
  CHECK_EQ(gd.descriptor.dims.hidden_size, uint32_t(4));
  CHECK_EQ(gd.descriptor.dims.num_hidden_layers, uint32_t(2));
  CHECK_EQ(gd.descriptor.dims.vocab_size, uint32_t(32));
  CHECK(gd.descriptor.dims.num_key_value_heads.has_value());
  CHECK_EQ(*gd.descriptor.dims.num_key_value_heads, uint32_t(1));
  CHECK_EQ(gd.descriptor.layer_stack.size(), size_t(1));
  CHECK_EQ(gd.descriptor.layer_stack[0].kind, std::string("attention"));
  CHECK_EQ(*gd.descriptor.layer_stack[0].block, std::string("gqa"));
  CHECK_EQ(gd.descriptor.layer_stack[0].count, uint32_t(2));
  const RoleSpec* gq = role_with_pattern(gd.descriptor, "blk.{layer}.attn_q");
  CHECK(gq != nullptr && gq->required && gq->role == "layer.{layer}.attn_q");
  const RoleSpec* ge = role_with_pattern(gd.descriptor, "token_embd");
  CHECK(ge != nullptr && ge->role == "embedding");
  const RoleSpec* gh = role_with_pattern(gd.descriptor, "output");
  CHECK(gh != nullptr && gh->role == "lm_head");
  const RoleSpec* gn = role_with_pattern(gd.descriptor, "output_norm");
  CHECK(gn != nullptr && gn->role == "final_norm");
  const Descriptor gparsed = parse(gd.jsonc, "gguf-rendered.jsonc");
  CHECK_EQ(gparsed.roles.size(), gd.descriptor.roles.size());
  bool gguf_warned = false;
  for (const auto& w : gd.warnings) gguf_warned = gguf_warned || w.find("GGUF architecture") != std::string::npos;
  CHECK(gguf_warned);
  // The generated GGUF descriptor maps the GGUF headers through the same role mapper.
  const GgufInspectionReport greport = inspect_gguf_with_descriptor(gd.descriptor, gguf.string());
  CHECK(greport.ok());
  CHECK_EQ(greport.tensor_count, size_t(7));
  CHECK_EQ(greport.mapping.roles.size(), size_t(7));
  CHECK(greport.mapping.missing.empty());
  CHECK(greport.mapping.unknown.empty());
  CHECK(greport.mapping.skipped.empty());
  CHECK(greport.mapping.errors.empty());

  // A quantized GGUF type is recognized as gguf_block and reported non-exact until device kernels exist.
  {
    const Descriptor qd = parse(R"({
      "schema":"b70.model-descriptor.v1",
      "identity":{"name":"Q","model_type":"tiny","architectures":["T"]},
      "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":8},
      "layer_stack":[{"kind":"attention","count":1}],
      "roles":[{"role":"w","pattern":"w"}]
    })");
    const std::vector<TensorHeader> th{{"w.weight", "Q4_K", {4, 4}, TensorOrigin::Gguf}};
    const MappingResult qm = map_tensors(qd, th);
    CHECK(qm.ok());
    CHECK_EQ(qm.roles.size(), size_t(1));
    CHECK(qm.roles[0].encoding == SourceEncoding::GgufBlock);
    CHECK(!qm.roles[0].exact_route);
    CHECK(!qm.warnings.empty());
    CHECK(qm.warnings[0].find("Q4_K") != std::string::npos);
  }
  fs::remove(gguf);
  fs::remove_all(dir);
  std::printf("descriptor_suggest_test: OK\n");
  return 0;
}
