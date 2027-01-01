// The experts read ahead of a prompt's chunks (src/mqb/experts/ahead.h) on a card that is not there (l0/ze_null.h), which runs
// the copies and waits of the read ahead and of two chunks in flight: however the chunks' layers stand to each other, as far
// apart as the places allow (order_rules.h), each layer of each chunk reads its own experts and no list waits for itself.
// With memory for two of the largest layer's misses and for more, the copies on a list of their own and in pieces between the
// crossings, layers that miss different numbers of experts, and a chunk alone.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/ze_null.h"
#include "mqb/experts/addresses.h"
#include "mqb/experts/ahead.h"
#include "mqb/prefill/order_rules.h"

namespace {
using namespace mqb::experts;
using mqb::prefill::Unit;
using mqb::prefill::test::Chunks;

constexpr uint32_t kLayers = 12, kExperts = 16;
constexpr size_t kUp = 128, kDown = 64, kEach = kUp + kDown;

struct Listed final : mqb::blocks::Recorder {
  explicit Listed(l0::CmdList& to) : list(to) {}
  l0::CmdList& list;
  void run(const mqb::blocks::Binding&, const mqb::blocks::ArgList&) override { std::abort(); }
  void copy(void* dst, const void* src, size_t bytes) override { list.copy(dst, src, bytes); }
  void fill(void* dst, uint32_t word, size_t bytes) override { list.fill(dst, word, bytes); }
  void signal(ze_event_handle_t e) override { list.barrier_signal(e); }
  void wait(ze_event_handle_t e) override { list.wait_event(e); }
};

// A card's experts: `misses[l]` of layer l in host memory, each block filled with a number of its own.
struct Card {
  l0::Context ctx{0u};
  Tier tier = whole(kLayers, kExperts);
  std::vector<std::unique_ptr<l0::Mem>> hosts;
  std::unique_ptr<l0::Mem> here, table;
  std::vector<uint64_t> rows;
  Part part;
  Card(const std::vector<uint32_t>& misses, size_t ahead) {
    here = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, kLayers * kExperts * kEach);
    tier.ahead = ahead;
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t i = 0; i < misses[l]; ++i) tier.vram[l * kExperts + (5 * i + l) % kExperts] = 0;
      hosts.push_back(misses[l] ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, misses[l] * kEach) : nullptr);
      uint8_t* const at = here->as<uint8_t>() + l * kExperts * kEach;
      add_layer(part, rows, tier, l, {.gate_up = at, .down = at + kExperts * kUp, .host = misses[l] ? hosts[l]->ptr() : nullptr,
                                      .gate_up_bytes = kUp, .down_bytes = kDown});
      for (uint32_t e = 0; e < 2 * kExperts; ++e)
        if (!tier.resident(l, e % kExperts)) std::memset(reinterpret_cast<void*>(rows[l * 2 * kExperts + e]), number(l, e), e < kExperts ? kUp : kDown);
    }
    table = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, rows.size() * 8);
    l0::CmdList::immediate(ctx).copy(table->ptr(), rows.data(), rows.size() * 8);
    part.shape.experts = kExperts;
    part.table = table->ptr();
  }
  static uint8_t number(uint32_t l, uint32_t e) { return uint8_t(1 + (l * 2 * kExperts + e) % 251); }
};

// A chunk's units: a layer's mixer and its experts.
std::vector<Unit> units() {
  std::vector<Unit> u = mqb::prefill::units_alike(2 * kLayers, {});
  for (uint32_t l = 0; l < kLayers; ++l) u[2 * l + 1].ahead = l + 1;
  return u;
}

// A walk of `chunks` chunks in the order `steps`: what each layer's products find where the staged rows send them.
void walk(Card& card, Ahead& ahead, uint32_t chunks, std::span<const uint32_t> steps, bool pieces) {
  l0::CmdList compute = l0::CmdList::immediate_async(card.ctx), crossings = l0::CmdList::immediate_copy(card.ctx);
  Listed to(compute);
  const size_t of_layer = kExperts * kEach;
  l0::Mem found(card.ctx, l0::MemKind::Host, chunks * kLayers * of_layer);
  std::memset(found.ptr(), 0, found.size());
  ahead.reset();
  std::vector<Reader> readers;
  for (uint32_t c = 0; c < chunks; ++c)
    readers.emplace_back(ahead.view(c == 0, c + 1 == chunks, pieces), 0, kLayers, kExperts,
                         [&](const std::function<void(ze_command_list_handle_t)>& on) { on(crossings.handle()); });
  std::vector<uint32_t> at(chunks, 0);
  const std::vector<uint64_t>& staged = ahead.rows_at[ahead.level];
  for (const uint32_t c : steps) {
    const uint32_t u = at[c]++, l = u / 2;
    if (u == 0) readers[c].begin();
    if (u % 2 == 0) {
      readers[c].feed();
      continue;
    }
    const void* const row = readers[c].arrived(l, to);
    CHECK_EQ(row != nullptr, card.part.layers[l].host.base != nullptr);
    if (row) CHECK(row == ahead.rows->as<uint8_t>() + size_t(l) * 2 * kExperts * 8);
    for (uint32_t e = 0; e < 2 * kExperts; ++e) {
      const size_t i = size_t(l) * 2 * kExperts + e;
      if (card.tier.resident(l, e % kExperts)) {
        CHECK_EQ(staged[i], card.rows[i]);
        continue;
      }
      to.copy(found.as<uint8_t>() + (c * kLayers + l) * of_layer + (e < kExperts ? e * kUp : kExperts * kUp + (e - kExperts) * kDown),
              reinterpret_cast<const void*>(staged[i]), e < kExperts ? kUp : kDown);
    }
    readers[c].release(l, to);
  }
  compute.host_synchronize();
  crossings.host_synchronize();
  for (uint32_t c = 0; c < chunks; ++c)
    for (uint32_t l = 0; l < kLayers; ++l)
      for (uint32_t e = 0; e < 2 * kExperts; ++e) {
        const uint8_t* const b = found.as<uint8_t>() + (c * kLayers + l) * of_layer + (e < kExperts ? e * kUp : kExperts * kUp + (e - kExperts) * kDown);
        const uint8_t want = card.tier.resident(l, e % kExperts) ? 0 : Card::number(l, e);
        CHECK(std::all_of(b, b + (e < kExperts ? kUp : kDown), [&](uint8_t v) { return v == want; }));
      }
}

void reads(const std::vector<uint32_t>& misses, size_t planned, uint32_t places) {
  Card card(misses, planned);
  const size_t largest = *std::ranges::max_element(misses) * kEach;
  for (const size_t piece : {size_t(64), size_t(1) << 20}) {
    Ahead ahead(card.ctx, card.part, piece);
    CHECK_EQ(ahead.stage->size(), std::max(planned, kAheadBuffers * largest));
    CHECK_EQ(ahead.places(0), places);
    ahead.use_level(0);
    const std::vector<uint32_t> alone(2 * kLayers, 0);
    for (const bool pieces : {false, true}) {
      walk(card, ahead, 1, alone, pieces);
      const Chunks chunks(2, units());
      for (uint32_t seed = 0; seed < 12; ++seed) walk(card, ahead, 2, mqb::prefill::test::allowed(chunks, 2, places, seed), pieces);
      // as far apart as they may stand
      mqb::prefill::test::Rules rules(chunks, 2, places);
      std::vector<uint32_t> steps;
      while (!rules.all()) steps.push_back(rules.refused(0).empty() ? 0 : 1), rules.take(steps.back());
      walk(card, ahead, 2, steps, pieces);
    }
  }
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(1);
  ze_null::whole(true);
  const std::vector<uint32_t> alike(kLayers, 3), uneven{4, 1, 0, 2, 4, 3, 0, 0, 1, 4, 2, 3};
  reads(alike, 0, 2);
  reads(alike, 5 * 3 * kEach, 5);
  reads(alike, 4 * 3 * kEach - 1, 3);
  reads(alike, 20 * 3 * kEach, kAheadPlaces);   // more memory than places are of use
  reads(uneven, 0, 2);
  reads(uneven, 5 * 4 * kEach, 5);
  {   // every expert on the card: nothing is copied
    Card card(std::vector<uint32_t>(kLayers, 0), 0);
    const Ahead ahead(card.ctx, card.part, 1 << 20);
    CHECK(!ahead.stage && ahead.places(0) == 0);
  }
  std::printf("ahead_test: two chunks and one, two to five places\n");
  return 0;
}
