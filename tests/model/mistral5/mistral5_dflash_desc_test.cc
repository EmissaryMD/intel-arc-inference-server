// The descriptor of a DFlash 2 drafter whose last layer reads every position without RoPE and whose taps are the blocks'
// reads, at Mistral 5 Nano's shapes, held to a settings entry; and that the build holds its kernels, and none for the same
// drafter with rings alone. Host only.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/json.h"
#include "model/settings.h"
#include "mqb/speculation/kinds/dflash/built.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "check.h"
#include "embeds/test_data.h"

namespace {
using namespace mqb::speculation::dflash;

constexpr char kText[] = {
#embed "../mistral5_dflash/config.json" suffix(, 0)
};
const std::string kConfig = kText;

constexpr model::BlockDrafter kEntry{.kind = model::DrafterKind::DFlash2, .hidden = 3072, .heads = {{24, 8, 128}, 3},
    .inter = 12288, .taps = {{0, 10, 19, 29, 39}, 5}, .block = 16, .window = 4096, .whole_layers = 1, .readout = true,
    .conv = 4, .picks = 32, .vocab = 262144, .mask = 999, .of_layers = 40, .linear_inputs = std::nullopt};

DFlashDesc parse(const std::string& text) { return dflash_desc_from_config(common::json::parse(text)); }
std::string with(std::string s, const std::string& from, const std::string& to) {
  const size_t at = s.find(from);
  CHECK(at != std::string::npos);
  return s.replace(at, from.size(), to);
}
template <class F>
void refused(F&& f, const std::string& needle) {
  try {
    f();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    std::printf("refused by \"%s\", not by \"%s\"\n", e.what(), needle.c_str());
  }
  CHECK(false);
}
}  // namespace

int main() {
  const DFlashDesc d = parse(kConfig);
  CHECK((d.window == std::vector<uint32_t>{4096, 4096, 4096, 4096, 0}));
  CHECK((d.rope == std::vector<bool>{true, true, true, true, false}));
  CHECK(d.readout && !d.all_sliding() && !d.all_rotated() && d.conv_taps == 4 && d.sel_top_k == 32);
  CHECK(kEntry.refusal().empty());
  check_drafter(d, kEntry, "a model");

  const auto misfit = [](const std::string& from, const std::string& to, const std::string& needle) {
    refused([&] { check_drafter(parse(with(kConfig, from, to)), kEntry, "a model"); }, needle);
  };
  misfit("\"no_rope_layers\": [4]", "\"no_rope_layers\": []", "no_rope_layers lacks layer 4");
  misfit("\"no_rope_layers\": [4]", "\"no_rope_layers\": [3, 4]", "no_rope_layers names layer 3");
  misfit("\"no_rope_layers\": [4]", "\"no_rope_layers\": [5]", "not a layer of the drafter");
  misfit("\"full_attention\"", "\"sliding_attention\"", "layer_types' window 4096 is not 0");
  misfit("\"tap_mode\": \"block_readout\", ", "", "tap_mode block_readout false is not true");
  misfit("\"block_readout\"", "\"other\"", "tap_mode is not block_readout");
  misfit("\"conv_kernel_size\": 4", "\"conv_kernel_size\": 2", "conv_kernel_size 2 is not 4");
  misfit("\"selector_top_k\": 32", "\"selector_top_k\": 16", "selector_top_k 16 is not 32");

  CHECK(not_built(kEntry).empty());
  model::BlockDrafter other = kEntry;   // a build for a layer that reads the whole context is none for rings alone
  other.whole_layers = 0;
  CHECK(!not_built(other).empty());
  std::puts("mistral5_dflash_desc_test OK");
  return 0;
}
