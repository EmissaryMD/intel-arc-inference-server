#pragma once
// Mistral 5's checkpoints as folders of headers: every tensor a card's table names, with its type and shape, in one sparse file
// whose bytes are zeros, beside the release's params.json. As released, or with the gated delta in int4 for turned rows.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "common/expert_fp.h"
#include "model/mistral5/share.h"
#include "model/mistral5/tensors.h"

namespace mistral5_files {

struct Tensor {
  std::string dtype;
  std::vector<uint64_t> shape;
  uint32_t bytes = 0;   // an element's
};
using Tensors = std::map<std::string, Tensor>;

// The tensors of `d` under the names the table gives them, which stand for themselves in a file.
inline Tensors tensors(const model::mistral5::Mistral5Desc& d, bool int4) {
  using mqb::loader::Encoding;
  Tensors t;
  for (const uint32_t rank : {0u, 1u}) {
    model::mistral5::Weights w;
    const mqb::loader::Table table =
        model::mistral5::table_of(w, d, true, mqb::experts::residence(model::mistral5::routed_of(d, 2, true), rank, 2), {rank, 2}, nullptr);
    for (const mqb::loader::Fill& f : table.fills()) {
      if (!f.packer) continue;   // computed: below
      const size_t from = f.name.rfind('.', f.name.find('|')) + 1;
      std::vector<std::string> parts{f.name.substr(0, f.name.find('|'))};
      for (size_t at = f.name.find('|'); at != std::string::npos;) {
        const size_t next = f.name.find('|', at + 1);
        parts.push_back(f.name.substr(0, from) + f.name.substr(at + 1, next == std::string::npos ? next : next - at - 1));
        at = next;
      }
      const bool delta = std::ranges::any_of(w.blocks, [&](const model::mistral5::BlockWeights& b) {
        return f.slot == &b.delta_in || f.slot == &b.delta_gates || f.slot == &b.delta_out;
      });
      for (uint32_t e = 0; e < f.items; ++e)
        for (uint32_t p = 0; p < f.parts_each; ++p) {
          std::string name = parts[p];
          if (const size_t at = name.find("{e}"); at != std::string::npos) name.replace(at, 3, std::to_string(e));
          const uint64_t K = f.of_item(e)[p].shape.K, N = f.of_item(e)[p].shape.N;
          if (delta && int4) {
            t[name + ".qweight"] = {"I32", {K / 8, N}, 4};
            t[name + ".scales"] = {"F16", {K / 64, N}, 2};
            t[name + ".qzeros"] = {"I32", {K / 64, N / 8}, 4};
          } else if (f.way.in == Encoding::Qscale) {
            t[name + ".weight"] = {"BF16", {N, K}, 2};
            t[name + ".qscale_weight"] = {"F32", {N, K / 32}, 4};
          } else if (f.way.in == Encoding::ExpertFp) {
            t[name] = {"U8", {N, K * common::expert_fp_code_bits(f.way.fp) / 8}, 1};
            t[name + "_scale"] = {"U8", {N, K / common::expert_fp_group(f.way.fp)}, 1};
          } else {
            t[name + ".weight"] = {std::string(f.way.dtype), {N, K}, f.way.dtype == "F32" ? 4u : 2u};
          }
        }
    }
  }
  const auto scalars = [&](const std::string& name) { t[name] = {"BF16", {d.streams}, 2}; };
  for (uint32_t b = 0; b < d.blocks.size(); ++b)
    for (const char* const of : {"attention_connection.", "ffn_connection."}) {
      if (std::string(of) == "ffn_connection." && d.blocks[b].feed == model::mistral5::Feed::None) continue;
      for (const char* const what : {"read_logit", "write_logit", "retention_logit"}) scalars(std::format("blocks.{}.{}{}", b, of, what));
    }
  for (uint32_t b = 0; b < d.blocks.size(); ++b)
    if (d.blocks[b].feed == model::mistral5::Feed::Experts) scalars(std::format("blocks.{}.shortcut_moe_reader.read_logit", b));
  scalars("wide_residual_readout.read_logit");
  return t;
}

// The folder, with `params` the release's params.json.
inline std::string write(const std::filesystem::path& dir, const std::string& params, const Tensors& tensors, bool int4) {
  std::filesystem::create_directories(dir);
  std::string header = "{";
  uint64_t end = 0;
  for (const auto& [name, t] : tensors) {
    std::string shape;
    uint64_t n = t.bytes;
    for (const uint64_t s : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(s), n *= s;
    header += std::format(R"({}"{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{},{}]}})", end == 0 ? "" : ",", name, t.dtype, shape, end, end + n);
    end = (end + n + 7) / 8 * 8;
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  const std::filesystem::path file = dir / "consolidated.safetensors";
  {
    std::ofstream out(file, std::ios::binary);
    const uint64_t length = header.size();
    out.write(reinterpret_cast<const char*>(&length), 8);
    out << header;
  }
  std::filesystem::resize_file(file, 8 + header.size() + end);
  std::ifstream in(params);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  if (int4)
    text.replace(text.rfind('}'), 1,
                 R"(, "quantization_config": {"bits": 4, "group_size": 64, "sym": true, "quant_method": "auto-round",
  "packing_format": "auto_round:auto_gptq", "input_rotation": {"kind": "block_hadamard", "block": 128, "normalised": true,
  "order": "sylvester", "stored": "W R", "runtime": "x R"}}})");
  std::ofstream(dir / "params.json") << text;
  return dir.string();
}

}  // namespace mistral5_files
