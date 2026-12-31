// The two checkpoints of Mistral 5 Nano a start can read, as released and with the gated delta in int4 for turned rows, by their
// headers alone (checkpoint_files.h); no card. Held here:
//   1. a card's table takes every tensor of each: the int4 one's products lie as int4, its few gates as bf16, all of them
//      stored for turned rows; everything else is the same, slot for slot;
//   2. the plan with every expert on the cards: what int4 frees a card, and that both leave no expert off the cards of 32 GB at
//      64k positions in the pool, for 1, 8 and 16 requests, with the drafting layer and without;
//   3. a checkpoint in int4 that does not say how its rows are turned, or says it of bf16 weights, is refused.
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "model/mistral5/checkpoint_files.h"
#include "model/mistral5/plan.h"
#include "mqb/loader/checkpoint.h"
#include "mqb/serve/memory_plan.h"
#include "mqb/speculation/speculation_engine.h"

namespace {
using namespace model::mistral5;
namespace fs = std::filesystem;
namespace ld = mqb::loader;
using Files = std::shared_ptr<const ld::Checkpoint>;
constexpr uint32_t kCards = 2, kContext = 65536;
constexpr double kCard = 32.53e9;   // what a card of 32 GB offers a start

struct Card {
  Weights w;
  std::unique_ptr<ld::Table> t;
};
Card card(const Files& files, uint32_t rank, bool draft) {
  Card c;
  const Mistral5Desc& d = nano();
  c.t = std::make_unique<ld::Table>(table_of(c.w, d, draft, mqb::experts::whole(d.expert_blocks(), d.experts.count), {rank, kCards}, files));
  return c;
}

void tables(const Files& released, const Files& int4) {
  const Mistral5Desc& d = nano();
  for (uint32_t rank = 0; rank < kCards; ++rank) {
    const Card a = card(released, rank, true), b = card(int4, rank, true);
    CHECK_EQ(a.t->slots().size(), b.t->slots().size());
    size_t freed = 0;
    for (uint32_t l = 0; l < d.blocks.size(); ++l) {
      const BlockWeights &x = a.w.blocks[l], &y = b.w.blocks[l];
      if (d.blocks[l].mixer != Mixer::Delta) continue;
      for (ld::Slot BlockWeights::* const s : {&BlockWeights::delta_in, &BlockWeights::delta_out}) {
        CHECK((x.*s).way.out == ld::Form::Bf16Tiles && (x.*s).hadamard == 0);
        CHECK((y.*s).way.out == ld::Form::Tiles && (y.*s).hadamard == 128);
        CHECK((x.*s).K == (y.*s).K && (x.*s).N == (y.*s).N);
        CHECK_EQ((y.*s).bytes(), size_t((y.*s).K / 64) * ((y.*s).N / 16) * 136 * 4);
        freed += (x.*s).bytes() - (y.*s).bytes();
      }
      CHECK(y.delta_gates.way.out == ld::Form::Bf16Tiles && y.delta_gates.hadamard == 128);
      CHECK_EQ(x.delta_gates.bytes(), y.delta_gates.bytes());
      CHECK_EQ(x.delta_small.bytes(), y.delta_small.bytes());
    }
    CHECK(freed != 0);
    CHECK_EQ(a.t->bytes(ld::Place::Card), b.t->bytes(ld::Place::Card) + freed);
    CHECK_EQ(a.t->bytes(ld::Place::Host), b.t->bytes(ld::Place::Host));
    std::printf("card %u: %.3f GB of weights as released, %.3f GB in int4: %.3f GB less\n", rank, a.t->bytes(ld::Place::Card) / 1e9,
                b.t->bytes(ld::Place::Card) / 1e9, freed / 1e9);
  }
}

// Every expert on the cards beside `kContext` positions of K/V, whatever the requests that share them.
void plans(const Files& released, const Files& int4) {
  const Mistral5Desc& d = nano();
  for (const uint32_t requests : {1u, 8u, 16u})
    for (const bool draft : {false, true}) {
      size_t took[2] = {};
      for (const bool four : {false, true}) {
        const model::CopyAsk ask{.max_len = kContext, .requests = requests, .pool_pages = mqb::mnemosyne::kv_pages(kContext),
                                 .drafter = draft ? mqb::speculation::kMtp : 0, .chunk_rows = 4096, .draft_trees = draft};
        const Model m = model_of(four ? int4 : released, d, ask, kCards);
        CHECK_EQ(m.dims.hadamard, four ? 128u : 0u);
        const size_t room = size_t(kCard - mqb::serve::kDefaultReserveGb * 1e9);
        const std::vector<size_t> bytes(kCards, room);
        const model::AtWidth start = at_width(m, bytes, size_t(100e9));
        CHECK(start.fits && start.whole);   // no expert in host memory
        size_t most = 0;
        for (uint32_t r = 0; r < kCards; ++r) {
          const model::FamilyCard::Memory all = least(m, r);   // the plan, its experts partly named as host memory
          most = std::max(most, all.on_card() + all.host);
          std::printf("%s, %2u requests%s, card %u: %.2f of %.2f GB with every expert; weights %.2f, kv %.2f, state %.2f, scratch %.2f\n",
                      four ? "int4    " : "released", requests, draft ? ", drafts" : "", r, (all.on_card() + all.host) / 1e9, room / 1e9,
                      (all.weights + all.host) / 1e9, all.kv / 1e9, all.state / 1e9, all.scratch / 1e9);
          CHECK(all.on_card() + all.host <= room);
        }
        took[four] = most;
      }
      CHECK(took[1] < took[0]);
    }
}

std::string refusal(const Files& files) {
  try {
    (void)card(files, 0, false);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("mistral5_checkpoints_test." + std::to_string(::getpid()));
  const std::string params = B70_TEST_MODELS "/mistral5/params.json";
  const auto as_released = mistral5_files::tensors(nano(), false), in_int4 = mistral5_files::tensors(nano(), true);
  {
    const Files released = ld::Checkpoint::open(mistral5_files::write(root / "released", params, as_released, false));
    const Files int4 = ld::Checkpoint::open(mistral5_files::write(root / "int4", params, in_int4, true));
    CHECK(mistral5_desc(released->config()) == nano() && mistral5_desc(int4->config()) == nano());
    tables(released, int4);
    plans(released, int4);

    // int4 weights and not a word on their rows; bf16 weights and a rotation
    const Files silent = ld::Checkpoint::open(mistral5_files::write(root / "silent", params, in_int4, false));
    CHECK(refusal(silent).contains("is int4, and quantization_config.input_rotation does not say"));
    const Files odd = ld::Checkpoint::open(mistral5_files::write(root / "odd", params, as_released, true));
    CHECK(refusal(odd).contains("and holds none"));
  }
  fs::remove_all(root);
  std::puts("mistral5_checkpoints_test OK");
  return 0;
}
