// What the loader reads of config.json for every model: max_position_embeddings, the cap of --max-len auto and
// the bound of an explicit --max-len; and the entries a model holds its sizes to (config_check.h). Host only.
//
//   trained_context_test [snapshot-dir/]   with a directory: also its config.json
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.h"
#include "common/json.h"
#include "mqb/loader/config_check.h"
#include "mqb/loader/trained_context.h"

namespace {
uint32_t of(const std::string& text) { return mqb::loader::trained_context(common::json::parse(text)); }

bool throws(const std::string& text) {
  try {
    of(text);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

constexpr mqb::loader::ConfigCheck kCheck("the small model", "small.h");

// The refusal of `run`; "" where there is none.
template <class Run>
std::string refusal(const Run& run) {
  try {
    run();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

void check_layers() {
  enum class Kind : uint8_t { Near, Far };
  constexpr std::array kNames = std::to_array<mqb::loader::LayerName<Kind>>(
      {{"near", Kind::Near}, {"far", Kind::Far}, {"farther", Kind::Far}});
  const auto kinds = [&](const std::string& list, uint32_t layers) {
    const common::json::Value v = common::json::parse(list);
    return mqb::loader::layer_kinds(&v, "layer_types", layers, kNames, kCheck);
  };
  CHECK((kinds(R"(["near","farther","far"])", 3) == std::vector{Kind::Near, Kind::Far, Kind::Far}));
  CHECK_EQ(refusal([&] { kinds(R"(["near","near"])", 3); }),
           "config.json: 'layer_types' is not a list of 3 entries, one a layer - the small model (small.h) is not written "
           "for it");
  CHECK_EQ(refusal([&] { mqb::loader::layer_kinds(nullptr, "layer_types", 1, kNames, kCheck); }),
           "config.json: 'layer_types' is not a list of 1 entries, one a layer - the small model (small.h) is not written "
           "for it");
  CHECK(refusal([&] { kinds(R"(["near","mamba"])", 2); })
            .contains("'layer_types'[1] is 'mamba', not one of 'near', 'far', 'farther'"));
  CHECK(refusal([&] { kinds(R"([7])", 1); }).contains("'layer_types'[0] is not a string"));
  const common::json::Value v = common::json::parse(R"(["near","farther","near"])");
  const auto held = [&](uint32_t far) {
    return refusal([&] {
      mqb::loader::check_layer_kinds(&v, "text.layer_types", 3, kNames,
                                     [&](uint32_t l) { return l == far ? Kind::Far : Kind::Near; }, kCheck);
    });
  };
  CHECK_EQ(held(1), "");
  CHECK(held(2).contains("'text.layer_types'[1] is 'farther', the model's layer 1 is 'near'"));
}

void check_keys() {
  const auto parse = [](const char* text) { return common::json::parse(text); };
  const common::json::Value wrapped = parse(R"({"text_config":{"a":1},"architectures":["A"]})"), plain = parse(R"({"a":1})");
  CHECK(kCheck.text(wrapped).find("a") != nullptr && &kCheck.text(plain) == &plain);
  CHECK(refusal([&] { kCheck.text(parse("[1]")); }).contains("not a JSON object"));
  CHECK(refusal([&] { kCheck.text(parse(R"({"text_config":1})")); }).contains("'text_config' is not an object"));
  CHECK_EQ(refusal([&] { kCheck.architecture(wrapped, "A"); }), "");
  CHECK(refusal([&] { kCheck.architecture(wrapped, "B"); }).contains("architectures[0] is not 'B'"));
  CHECK(refusal([&] { kCheck.architecture(plain, "A"); }).contains("architectures[0] is not 'A'"));
  // a key of the text model's own stands before the one in rope_parameters
  const auto rope = [&](const char* text) { return kCheck.rope(parse(text)); };
  CHECK(rope(R"({"rope_parameters":{"rope_type":"default","rope_theta":10,"partial_rotary_factor":0.25}})").theta == 10 &&
        rope(R"({"rope_parameters":{"rope_theta":10,"partial_rotary_factor":0.25}})").partial == 0.25);
  CHECK(rope(R"({"rope_theta":20,"rope_parameters":{"rope_theta":10}})").theta == 20);
  CHECK(rope(R"({"rope_theta":20})").theta == 20 && rope(R"({"rope_theta":20})").partial == 0);
  CHECK(refusal([&] { rope(R"({"rope_parameters":{"rope_type":"yarn"}})"); })
            .contains("'rope_parameters.rope_type' is 'yarn', only 'default' is implemented"));
}
}  // namespace

int main(int argc, char** argv) {
  check_layers();
  check_keys();
  // Qwen3.8: the multimodal layout, text_config wins.
  CHECK_EQ(of(R"({"architectures":["Qwen3_5ForConditionalGeneration"],
                  "text_config":{"max_position_embeddings":262144,"hidden_size":5120}})"),
           262144u);
  CHECK_EQ(of(R"({"max_position_embeddings":4096,"text_config":{"max_position_embeddings":262144}})"),
           262144u);
  // A text-only checkpoint: the top level.
  CHECK_EQ(of(R"({"max_position_embeddings":32768})"), 32768u);
  CHECK_EQ(of(R"({"text_config":{"hidden_size":5120},"max_position_embeddings":40960})"), 40960u);
  // Not declared: 0, the caller decides.
  CHECK_EQ(of(R"({"text_config":{"hidden_size":5120}})"), 0u);
  CHECK_EQ(of(R"({})"), 0u);
  // Declared but not a positive integer that fits uint32_t.
  CHECK(throws(R"({"max_position_embeddings":"262144"})"));
  CHECK(throws(R"({"max_position_embeddings":0})"));
  CHECK(throws(R"({"max_position_embeddings":-1})"));
  CHECK(throws(R"({"max_position_embeddings":1.5})"));
  CHECK(throws(R"({"max_position_embeddings":4294967296})"));
  CHECK(throws(R"({"text_config":{"max_position_embeddings":null}})"));
  CHECK(throws(R"([1,2])"));
  if (argc > 1) {
    std::string dir = argv[1];
    if (!dir.empty() && dir.back() != '/') dir += '/';
    const uint32_t n = mqb::loader::trained_context(dir);
    std::printf("%sconfig.json: max_position_embeddings %u\n", dir.c_str(), n);
    CHECK(n != 0);
  }
  std::puts("trained_context_test OK");
  return 0;
}
