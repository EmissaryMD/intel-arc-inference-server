// The descriptor of Mistral 5 Nano against the release's params.json: its blocks, its widths, and the refusals
// of a file that asks for another model. Host only. argv[1] = tests/model/mistral5/
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "model/mistral5/chunk_units.h"
#include "model/mistral5/mistral5.h"
#include "mqb/blocks/token_attention.h"
#include "mqb/prefill/order_rules.h"

namespace {
using namespace model::mistral5;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  CHECK(f.good());
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

// The file with `from` (its first place behind `after`) replaced is refused, and the refusal names `key`.
void refused(const std::string& text, const std::string& after, const std::string& from, const std::string& to,
             const std::string& key) {
  const size_t at = text.find(from, after.empty() ? 0 : text.find(after));
  CHECK(at != std::string::npos);
  std::string changed = text;
  changed.replace(at, from.size(), to);
  std::string what;
  try {
    (void)mistral5_desc(common::json::parse(changed));
  } catch (const std::runtime_error& e) {
    what = e.what();
  }
  if (!what.contains(key)) std::fprintf(stderr, "'%s' for '%s': \"%s\" does not name %s\n", to.c_str(), from.c_str(), what.c_str(), key.c_str());
  CHECK(what.contains(key));
}

}  // namespace

// The units of a prompt chunk: a sparse attention is one card's, dealt in turn, and reads more the deeper the chunk stands;
// the experts read nothing of what crossed behind the mixer. Two chunks stand so far apart that the cards' sparse attentions
// are beside each other. Where experts are copied ahead of them, two places bind them; kAheadPlaces leave them every order.
void units(const Mistral5Desc& d) {
  using Kind = ChunkUnit::Kind;
  using mqb::prefill::Unit;
  const std::vector<ChunkUnit> all = chunk_units(d);
  constexpr uint64_t kRows = 4096;
  const auto facts = [&](uint64_t pos, uint64_t cards) {
    const uint64_t seen = kRows * (pos + kRows / 2);
    return unit_facts(d, all, {.rows = kRows, .cards = cards, .cache = mqb::blocks::TokenAttention{}.touched(kRows, seen)});
  };
  for (const uint32_t cards : {1u, 2u, 4u}) {
    const std::vector<Unit> first = facts(0, cards), deep = facts(1 << 19, cards);
    uint32_t sparse = 0;
    for (size_t u = 0; u < all.size(); ++u) {
      const bool one = all[u].kind == Kind::Mixer && d.blocks[all[u].block].mixer == Mixer::Sparse;
      CHECK_EQ(first[u].alone, one && cards > 1 ? sparse % cards : Unit::kEvery);
      CHECK(one ? deep[u].bytes > 10 * first[u].bytes : deep[u] == first[u]);
      CHECK_EQ(first[u].waits, all[u].kind != Kind::Experts);
      sparse += one;
    }
    CHECK_EQ(sparse, d.sparse_blocks());
    CHECK_EQ(std::ranges::max(first, {}, &Unit::ahead).ahead, d.expert_blocks());
  }
  for (const uint32_t cards : {2u, 4u})
    for (const uint64_t pos : {uint64_t(0), uint64_t(24576), uint64_t(1040384)}) {
      const mqb::prefill::test::Chunks chunks{facts(pos, cards), facts(pos + kRows, cards)};
      mqb::prefill::test::Chunks shared = chunks;
      for (std::vector<Unit>& c : shared)
        for (Unit& u : c) u.alone = Unit::kEvery;
      const auto order = [&](const mqb::prefill::test::Chunks& of, uint32_t places) {
        return mqb::prefill::order(std::array{of, of, of}, 2, cards, places).steps;
      };
      const std::vector<uint32_t> steps = order(chunks, 0);
      CHECK_EQ(mqb::prefill::test::problem(chunks, 2, 0, steps), std::string());
      const mqb::prefill::test::Time now = mqb::prefill::test::time(chunks, cards, steps),
                                     turns = mqb::prefill::test::time(chunks, cards, order(shared, 0)),
                                     two = mqb::prefill::test::time(chunks, cards, order(chunks, 2)),
                                     most = mqb::prefill::test::time(chunks, cards, order(chunks, mqb::experts::kAheadPlaces));
      std::printf("two chunks from %u on, %u cards: %.1f ms, in turns %.1f, with two places for the read ahead %.1f, with %u %.1f\n", uint32_t(pos), cards,
                  now.us / 1e3, turns.us / 1e3, two.us / 1e3, mqb::experts::kAheadPlaces, most.us / 1e3);
      CHECK(now.us < 0.95 * turns.us);
      CHECK(!mqb::prefill::test::problem(chunks, 2, 2, steps).empty() && now.us < 0.95 * two.us);
      CHECK(most.us < 1.001 * now.us);
      CHECK(now.us <= mqb::prefill::test::spaced_us(chunks, 2, 0, cards) * (1 + 1e-9));
    }
}

int main(int argc, char** argv) {
  CHECK(argc > 1);
  const std::string text = slurp(std::string(argv[1]) + "/params.json");
  const Mistral5Desc d = mistral5_desc(common::json::parse(text));

  CHECK_EQ(d.blocks.size(), size_t(40));
  uint32_t me = 0, se = 0, md = 0, m = 0;
  for (const Block& b : d.blocks) {
    const bool delta = b.mixer == Mixer::Delta;
    me += delta && b.feed == Feed::Experts;
    se += !delta && b.feed == Feed::Experts;
    md += delta && b.feed == Feed::Dense;
    m += delta && b.feed == Feed::None;
    CHECK(b.feed == Feed::None || b.feed_layer == b.mixer_layer + 1);
  }
  CHECK(me == 20 && se == 8 && md == 4 && m == 8);
  CHECK(d.delta_blocks() == 32 && d.sparse_blocks() == 8 && d.expert_blocks() == 28 && d.dense_blocks() == 4);
  std::vector<uint32_t> sparse, experts, dense;
  for (uint32_t k = 0; k < d.blocks.size(); ++k) {
    const Block& b = d.blocks[k];
    if (b.mixer == Mixer::Sparse) {
      CHECK_EQ(b.mixer_at, uint32_t(sparse.size()));
      sparse.push_back(b.mixer_layer);
    }
    if (b.feed == Feed::Experts) {
      CHECK_EQ(b.feed_at, uint32_t(experts.size()));
      experts.push_back(k);
    }
    if (b.feed == Feed::Dense) dense.push_back(b.feed_layer);
  }
  CHECK(sparse == (std::vector<uint32_t>{5, 12, 21, 30, 39, 48, 57, 64}));
  CHECK(dense == (std::vector<uint32_t>{1, 3, 69, 71}));
  CHECK(experts == (std::vector<uint32_t>{3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29,
                                          30, 32, 33, 34, 36, 37}));

  CHECK(d.hidden == 3072 && d.vocab == 262144 && d.trained_max_len == 1048576 && d.streams == 3 && d.dense_inter == 12288);
  CHECK(d.q_heads == 16 && d.head_dim == 256 && d.q_n() == 4096 && d.scale_block == 32);
  CHECK(d.draft_layers == 1 && d.draft_depth == 3 && d.eps == 1e-5 && d.max_forget == 0.1 && d.act_clamp == 16);
  CHECK(d.delta.heads == 24 && d.delta.q_n() == 3072 && d.delta.k_n() == 9216 && d.delta.v_n() == 4608);
  CHECK(d.delta.gate_n() == 1536 && d.delta.conv == 4 && d.delta.updates == 3 && d.delta.conv_n() == 16896);
  CHECK(d.index.topk == 2048 && d.index.heads == 4 && d.index.dim == 128 && d.index.eps == 1e-6);
  CHECK(d.experts.count == 512 && d.experts.top == 10 && d.experts.hidden == 768 && d.experts.inter == 4096);
  CHECK(d.experts.shared_inter == 4096 && d.experts.scale == 3.16);

  units(d);

  refused(text, "", "\"M-M-M*", "\"M-M-X*", "'hybrid_layer_pattern' has 'X' at 4");
  refused(text, "", "\"M-M-M*", "\"M--MM*", "'-' at 2 without a mixer");
  refused(text, "", "\"M-M-M*", "\"MM-M*", "has 71 sublayers");
  refused(text, "", "\"M-M-M*", "\"M-M-*M", "'dsa.sharing' has 'off' at sublayer 4");
  refused(text, "", "\"mxfp4\"", "\"nvfp4\"", "experts_fake_quant");
  refused(text, "", "\"mamba2\"", "\"none\"", "output_gate");
  refused(text, "", "\"yarn\": null", "\"yarn\": {}", "'yarn'");
  refused(text, "", "\"squared_relu\"", "\"swiglu\"", "ffn_type");
  refused(text, "", "\"n_kv_heads\": 1", "\"n_kv_heads\": 2", "n_kv_heads");
  refused(text, "\"mtp\"", "\"topk\": 2048", "\"topk\": 1024", "mtp.dsa: 'topk'");
  refused(text, "", "\"n_qk_heads\"", "\"heads\"", "gdp: 'n_qk_heads' is missing");
  std::puts("mistral5_test OK");
  return 0;
}
