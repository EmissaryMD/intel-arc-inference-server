// Experts lent card memory that prompts take back (mqb/experts/lend.h), on a driver that is not there: a fill a prompt stops
// goes on behind what the prompt left alone, so it ends under prompts that follow each other; a prompt takes back no more than
// it writes; at every moment the table points at the expert's own bytes; the bytes on their way are two batches.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "l0/ze_null.h"
#include "mqb/experts/lend.h"

namespace {
using namespace mqb::experts;

constexpr uint32_t kLayers = 2, kExperts = 32;
constexpr size_t kUp = 768, kDown = 256, kExpert = kUp + kDown;
constexpr size_t kNarrow = 4096, kWide = 5 * 4096, kAll = 10 * 4096;   // what each kind of walk writes of the scratch
constexpr uint32_t kShort = 32, kLong = 64, kLongest = 128;            // ... and its rows

struct Rig {
  l0::Context card{0};
  l0::Mem host{card, l0::MemKind::Host, kLayers * kExperts * kExpert};
  l0::Mem table{card, l0::MemKind::Device, kLayers * 2 * kExperts * 8};
  l0::Mem scratch{card, l0::MemKind::Device, kAll, 4096};
  l0::CmdList list = l0::CmdList::immediate_copy(card);
  std::vector<uint64_t> home;   // each row's place in host memory
  Part part;
  Tier tier;
  std::unique_ptr<Lend> lend;
  Rig() {
    for (size_t i = 0; i < host.size(); ++i) host.as<uint8_t>()[i] = uint8_t(i * 31 + i / 256 + i / 1024 * 7);
    home.resize(kLayers * 2 * kExperts);
    for (uint32_t l = 0; l < kLayers; ++l)
      for (uint32_t e = 0; e < kExperts; ++e) {
        const auto at = reinterpret_cast<uint64_t>(host.as<uint8_t>() + (l * kExperts + e) * kExpert);
        home[(l * 2) * kExperts + e] = at;
        home[(l * 2 + 1) * kExperts + e] = at + kUp;
      }
    l0::CmdList::immediate(card).copy(table.ptr(), home.data(), table.size());
    part.shape = {.experts = kExperts, .per_row = 1};
    part.layers.assign(kLayers, Layer{.host = {.base = host.as<std::byte>()}, .gate_up = kUp, .down = kDown});
    part.table = table.ptr();
    tier.experts = kExperts;
    tier.vram.assign(kLayers * kExperts, uint8_t(0));
    for (uint32_t i = 0; i < kLayers * kExperts; ++i) tier.rank.push_back(uint16_t(i % kExperts));
    lend = std::make_unique<Lend>(card, part, tier, Walks{.narrow = kShort, .wide = kLong},
                                  tail_regions({{&scratch, kNarrow, kWide, "scratch"}}, {{scratch.ptr(), scratch.size()}}),
                                  list.handle(), std::vector<std::vector<std::pair<void*, size_t>>>{}, 0);
    lend->fill_now();
  }
  // The experts on the card; each row's bytes, wherever it points, are the expert's.
  uint32_t lent() {
    std::vector<uint64_t> rows(home.size());
    l0::CmdList::immediate(card).copy(rows.data(), table.ptr(), table.size());
    CHECK(rows == lend->rows());
    uint32_t n = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const size_t bytes = i / kExperts % 2 == 0 ? kUp : kDown;
      std::vector<uint8_t> now(bytes);
      if (rows[i] == home[i]) continue;
      l0::CmdList::immediate(card).copy(now.data(), reinterpret_cast<const void*>(rows[i]), bytes);
      CHECK(std::memcmp(now.data(), reinterpret_cast<const void*>(home[i]), bytes) == 0);
      ++n;
    }
    CHECK(n % 2 == 0);
    return n / 2;
  }
  // A prompt of `rows` rows: it takes back what it writes, writes it and lets go.
  void prompt(uint32_t rows) {
    lend->reclaim(false, rows);
    lent();
    const size_t writes = rows <= kShort ? kNarrow : rows <= kLong ? kWide : kAll;
    const std::vector<uint8_t> junk(writes, uint8_t(0xA0 + rows));
    l0::CmdList::immediate(card).copy(scratch.ptr(), junk.data(), writes);
    lent();   // what stayed is not what it wrote over
    lend->fill();
  }
};

constexpr size_t kBatch = 2 * kExpert;

// What the card's copy engine has to do stands until go().
struct Held {
  l0::SyncEvent gate;
  explicit Held(Rig& r) : gate(r.card, {&r.card}) {
    ze_event_handle_t e = gate.handle();
    ZE_CHECK(zeCommandListAppendWaitOnEvents(r.list.handle(), 1, &e));
  }
  void go() { gate.host_signal(); }
};
size_t bytes(const Lend& l, size_t from, size_t to) {
  size_t n = 0;
  for (size_t i = from; i < to; ++i) n += l.copies[i].bytes;
  return n;
}

// One prompt is over before the next comes, with time for two batches in between.
void prompts_in_a_row() {
  Rig r;
  const uint32_t all = r.lent();
  CHECK_EQ(all, uint32_t(kAll / kExpert));
  r.prompt(kLongest);
  CHECK_EQ(r.lent(), 0u);
  uint32_t before = 0, most = 0, rounds = 0;
  for (; most < (kAll - kNarrow) / kExpert; ++rounds) {
    CHECK(rounds < 40);
    const size_t from = r.lend->next_;
    {
      Held held(r);
      CHECK(!r.lend->lend(kBatch));   // nothing has landed
      CHECK(r.lend->unfinished());
      CHECK(bytes(*r.lend, from, r.lend->next_) <= 2 * kBatch + kExpert);   // what a prompt that comes now waits for
      CHECK_EQ(r.lent(), before);
      held.go();
    }
    r.prompt(kShort);
    most = r.lent();
    CHECK(most > before);   // each goes on where the one before stopped
    before = most;
  }
  std::printf("lend_test: %u experts are back after %u short prompts in a row\n", most, rounds);
  while (r.lend->unfinished()) r.lend->lend(kBatch);
  CHECK_EQ(r.lent(), all);
  CHECK(!r.lend->lend(kBatch) && !r.lend->unfinished());
}

// A wider prompt takes back what it writes over, also of a fill that had not ended.
void wider() {
  Rig r;
  const uint32_t all = r.lent(), far = (kAll - kWide) / kExpert, tails = (kAll - kNarrow) / kExpert;
  r.prompt(kLong);
  CHECK_EQ(r.lent(), far);
  {
    Held held(r);
    r.lend->lend(kBatch);
    held.go();
  }
  r.prompt(kShort);
  const uint32_t some = r.lent();
  CHECK(some > far && some < tails);
  r.prompt(kLong);
  CHECK_EQ(r.lent(), far);   // what had come back lies where it writes
  {
    Held held(r);
    r.lend->lend(kBatch);
    held.go();
  }
  r.prompt(kLongest);
  CHECK_EQ(r.lent(), 0u);
  while (r.lend->unfinished()) r.lend->lend(kBatch);
  CHECK_EQ(r.lent(), all);
  r.prompt(kShort);
  CHECK_EQ(r.lent(), tails);
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::cards(1);
  ze_null::whole(true);
  prompts_in_a_row();
  wider();
  std::puts("lend_test OK");
  return 0;
}
