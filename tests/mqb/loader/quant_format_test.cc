// Host tests for quantization_config parsing and its integration with descriptor inspection.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#include <unistd.h>

#include "check.h"
#include "common/json.h"
#include "model/descriptor/inspect.h"
#include "model/descriptor/schema.h"
#include "mqb/loader/quant_format.h"

namespace {

using namespace mqb::loader;
using namespace model::descriptor;
namespace fs = std::filesystem;

QuantConfig parse_json(const char* text) {
  return parse_quant_config(common::json::parse(text));
}

void test_parse() {
  {
    const QuantConfig q = parse_json(R"({"model_type":"x"})");
    CHECK(q.method == QuantMethod::None);
    CHECK(q.exact_route);
    CHECK(q.recognized);
    CHECK(q.summary().find("none") != std::string::npos);
  }
  {
    const QuantConfig q = parse_json(
        R"({"quantization_config":{"quant_method":"gptq","bits":4,"group_size":64,"sym":true,"desc_act":false}})");
    CHECK(q.method == QuantMethod::Gptq);
    CHECK(q.exact_route);
    CHECK(q.recognized);
    CHECK(q.bits.value() == 4);
    CHECK(q.group_size.value() == 64);
    CHECK(q.sym.value());
    CHECK(!q.desc_act.value());
    CHECK(q.errors.empty());
  }
  {
    const QuantConfig q = parse_json(
        R"({"quantization_config":{"quant_method":"auto-round","packing_format":"auto_round:auto_gptq",
            "bits":4,"group_size":128,"sym":true}})");
    CHECK(q.method == QuantMethod::AutoRound);
    CHECK(q.exact_route);
    CHECK(q.errors.empty());
  }
  {
    const QuantConfig q = parse_json(
        R"({"quantization_config":{"quant_method":"gptq","bits":4,"group_size":64,"desc_act":true}})");
    CHECK(!q.exact_route);
    CHECK(!q.notes.empty());
    bool saw = false;
    for (const auto& n : q.notes) saw = saw || n.find("desc_act") != std::string::npos;
    CHECK(saw);
  }
  {
    const QuantConfig q = parse_json(
        R"({"quantization_config":{"quant_method":"gptq","bits":4,"group_size":64,"sym":false}})");
    CHECK(!q.exact_route);
    bool saw = false;
    for (const auto& n : q.notes) saw = saw || n.find("asymmetric") != std::string::npos;
    CHECK(saw);
  }
  {
    const QuantConfig q = parse_json(
        R"({"quantization_config":{"quant_method":"gptq","bits":4,"group_size":32,"sym":true}})");
    CHECK(!q.exact_route);
  }
  {
    const QuantConfig q = parse_json(R"({"quantization_config":{"quant_method":"awq","bits":4,"group_size":128}})");
    CHECK(q.method == QuantMethod::Awq);
    CHECK(q.recognized);
    CHECK(!q.exact_route);
    CHECK(q.summary().find("awq") != std::string::npos);
  }
  {
    const QuantConfig q = parse_json(R"({"quantization_config":{"quant_method":"compressed-tensors"}})");
    CHECK(q.method == QuantMethod::CompressedTensors);
    CHECK(q.recognized);
    CHECK(!q.exact_route);
  }
  {
    const QuantConfig q = parse_json(R"({"quantization_config":{"quant_method":"fp8"}})");
    CHECK(q.method == QuantMethod::Fp8);
    CHECK(q.recognized);
    CHECK(!q.exact_route);
  }
  {
    const QuantConfig q = parse_json(R"({"quantization_config":{"quant_method":"mystery"}})");
    CHECK(q.method == QuantMethod::Unknown);
    CHECK(!q.recognized);
    CHECK(!q.exact_route);
    CHECK(!q.errors.empty());
  }
  {
    const QuantConfig q = parse_json(R"({"quantization_config":"oops"})");
    CHECK(!q.recognized);
    CHECK(!q.exact_route);
    CHECK(!q.errors.empty());
  }
  {
    const QuantConfig q = parse_json(R"({"quantization_config":{"bits":4}})");
    CHECK(q.method == QuantMethod::Unknown);
    CHECK(!q.recognized);
    CHECK(!q.errors.empty());
  }
  {
    const QuantConfig q = parse_json(R"({"quantization_config":{"quant_method":"gptq","bits":"4","sym":"yes"}})");
    CHECK(!q.errors.empty());
    CHECK(!q.exact_route);
  }
}

void write_file(const fs::path& p, const std::string& bytes) {
  std::ofstream f(p, std::ios::binary);
  CHECK(f.good());
  f.write(bytes.data(), std::streamsize(bytes.size()));
}

void test_inspect_contract() {
  const fs::path dir = fs::temp_directory_path() / ("b70_quant_format_test_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  write_file(dir / "config.json",
             R"({"model_type":"tiny","architectures":["T"],"hidden_size":4,"num_hidden_layers":1,"vocab_size":8,
                 "max_position_embeddings":32,
                 "quantization_config":{"quant_method":"awq","bits":4,"group_size":128}})");
  const std::string header =
      R"({"q.qweight":{"dtype":"I32","shape":[1],"data_offsets":[0,4]},)"
      R"("q.scales":{"dtype":"F16","shape":[1],"data_offsets":[4,6]}})";
  std::string file;
  const uint64_t n = header.size();
  file.resize(8);
  std::memcpy(file.data(), &n, 8);
  file += header;
  file.append(6, '\0');
  write_file(dir / "model.safetensors", file);

  const Descriptor d = parse(R"({
    "schema":"b70.model-descriptor.v1",
    "identity":{"name":"Tiny","model_type":"tiny","architectures":["T"]},
    "dimensions":{"hidden_size":4,"num_hidden_layers":1,"vocab_size":8},
    "layer_stack":[{"kind":"attention","count":1}],
    "roles":[{"role":"q","pattern":"q"}]
  })",
                             "q.jsonc");
  const InspectionReport report = inspect_snapshot(d, dir.string());
  CHECK(!report.ok());
  CHECK(report.quantization.method == QuantMethod::Awq);
  CHECK(!report.quantization.exact_route);
  CHECK_EQ(report.mapping.roles.size(), size_t(1));
  CHECK(report.mapping.roles[0].encoding == SourceEncoding::Gptq);
  CHECK(!report.mapping.roles[0].exact_route);
  bool saw = false;
  for (const auto& e : report.mapping.errors) saw = saw || e.find("awq") != std::string::npos;
  CHECK(saw);
  const std::string json = report.render_json();
  CHECK(json.find("\"quantization\":{\"method\":\"awq\"") != std::string::npos);
  CHECK(json.find("\"exact_route\":false") != std::string::npos);
  fs::remove_all(dir);
}

}  // namespace

int main() {
  test_parse();
  test_inspect_contract();
  std::printf("quant_format_test: OK\n");
  return 0;
}
