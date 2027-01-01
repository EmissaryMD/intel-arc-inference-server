// What a start does with the routed experts (src/mqb/experts/start.h), on shapes of its own, for one to four cards and one
// to sixteen requests: every expert has one place, a card or host memory; the K/V pool borrows whole segments up to what it
// may grow to, never more than host memory takes experts for, and nothing where the settings do not lend it; experts that
// must stay on the cards are never given up; and a step is the slower the more of them lie in host memory.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/experts/start.h"

namespace {
using namespace mqb::experts;

constexpr uint32_t kLayers = 4, kExperts = 32, kMaxLen = 131072;
constexpr size_t kEach = size_t(64) << 20;   // an expert of a layer
constexpr size_t kAll = kLayers * kExperts * kEach, kOther = size_t(4) << 30, kHost = size_t(1) << 40;
constexpr uint32_t kSegment = 8;   // pages
constexpr size_t kPage = size_t(16) << 20, kSpare = size_t(1) << 20;

Settings settings(bool pool) {
  Settings s{};
  if (pool) s.lend.v[s.lend.n++] = Memory::Pool;
  s.lend.v[s.lend.n++] = Memory::Prompt;
  return s;
}
const Settings kLends = settings(true), kKeeps = settings(false);

// An expert of so many bytes on every card; `computed`: by the CPU too.
struct Form final : mqb::blocks::ExpertFormat {
  explicit Form(size_t n, bool cpu = false) : each(n), computed(cpu) {}
  size_t each;
  bool computed;
  Bytes bytes(const mqb::blocks::ExpertWidths&) const override { return {each - each / 4, each / 4}; }
  const cpu::Expert* on_cpu(const mqb::blocks::ExpertWidths&) const override {
    static const cpu::Expert some{};
    return computed ? &some : nullptr;
  }
};
const Form kCard(kEach), kCpu(kEach, true);

Facts routed(const Settings& s = kLends, const Form& form = kCard) {
  return {.experts = kExperts, .chosen = 4, .hidden = 64, .inter = 64,
          .layers = std::vector<const mqb::blocks::ExpertFormat*>(kLayers, &form), .settings = &s};
}
StartFacts facts(uint32_t requests, const Settings& s = kLends) {
  const uint32_t pages = kSegment;
  return {.of = routed(s), .beside = {{"a table", 1000}},
          .host_free = kHost, .requests = requests, .max_len = kMaxLen, .pages = pages,
          .pages_most = requests * mqb::mnemosyne::kv_pages(kMaxLen)};
}
// Cards with `room` for experts beside the rest of a plan, a gigabyte of which is weights that every token reads.
Budget budget(uint32_t cards, size_t room, const Facts& of = routed()) {
  return mqb::experts::budget(of, cards, std::vector<size_t>(cards, kOther + room + kSpare), std::vector<size_t>(cards, kOther + kAll),
                              size_t(1) << 30);
}
bool refuses(const std::function<void()>& f, const char* what) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(what) != std::string::npos) return true;
    std::fprintf(stderr, "refused by: %s\n", e.what());
  }
  return false;
}

void places() {
  for (uint32_t cards = 1; cards <= 4; ++cards)
    for (const uint32_t requests : {1u, 2u, 8u, 16u})
      for (const size_t room : {3 * kAll / 4, kAll, 2 * kAll}) {
        const Segment seg{.pages = kSegment, .bytes = std::vector<size_t>(cards, kSegment * kPage)};
        const Start start(facts(requests));
        const Budget before = budget(cards, room);
        Budget b = before;
        const Start::Growth g = start.grow(b, seg);
        CHECK(g.borrow == 0 || g.segment == kSegment);
        CHECK(kSegment + g.borrow * kSegment < requests * mqb::mnemosyne::kv_pages(kMaxLen) + kSegment);
        for (uint32_t r = 0; r < cards; ++r) {
          CHECK_EQ(b.cards[r].segments, g.borrow * seg.bytes[r]);
          CHECK(b.cards[r].segments + b.cards[r].room.bytes + b.cards[r].ahead <= room + kSpare);
        }
        const std::vector<Tier> t = start.tiers(b);
        CHECK_EQ(t.size(), size_t(cards));
        size_t off = 0;
        for (const Tier& x : t)
          for (uint32_t l = 0; l < kLayers; ++l) off += (kExperts - x.n_vram(l)) * kEach;
        CHECK_EQ(start.in_host(b), off);
        CHECK(start.holds(b));
        start.check_host(b);
        CHECK(start.in_host(before) <= off);   // what the pool takes, experts leave
        // the settings do not lend it, or the pool may not grow: every page stays the experts'
        Budget same = before;
        CHECK_EQ(Start(facts(requests, kKeeps)).grow(same, seg).borrow, 0u);
        StartFacts full = facts(requests);
        full.pages_most = full.pages;
        CHECK_EQ(Start(full).grow(same, seg).borrow, 0u);
        CHECK_EQ(same.cards[0].room.bytes, before.cards[0].room.bytes);
        // host memory with room for a few experts more than leave the cards without a loan
        StartFacts tight = facts(requests);
        tight.host_free = host_margin() + start.in_host(before) + 1000 + 8 * cards * kEach;
        Budget less = before;
        const Start few(tight);
        CHECK(few.grow(less, seg).borrow <= g.borrow && few.holds(less));
      }
}

void stays() {
  StartFacts f = facts(2);
  f.of.stay = true;
  const Start start(f);
  Budget all = budget(2, 2 * kAll);
  start.grow(all, {.pages = kSegment, .bytes = {kSegment * kPage, kSegment * kPage}});
  CHECK(all_held(all) && start.in_host(all) == 0);
  CHECK_EQ(start.tiers(all).size(), size_t(2));
  CHECK(refuses([&] { (void)start.tiers(budget(2, 3 * kAll / 4)); }, "not read from host memory"));
  CHECK(refuses([&] { (void)Start(facts(1)).tiers(budget(1, kEach)); }, "card 0 has no room"));
  StartFacts none = facts(1);
  none.host_free = host_margin() + 1;
  CHECK(refuses([&] { Start(none).check_host(budget(1, kAll / 2)); }, "a table"));
}

void widths() {
  const Start start(facts(1));
  double before = 0;
  for (const size_t room : {2 * kAll, 7 * kAll / 8, 3 * kAll / 4, 5 * kAll / 8}) {
    const model::AtWidth w = start.at_width(budget(1, room), std::vector<size_t>{0}, false);
    CHECK(w.fits && w.whole == (room >= kAll) && w.step_ms >= before);
    before = w.step_ms;
    // what the idle prompt scratch lends holds experts between prompts
    CHECK(start.at_width(budget(1, room), std::vector<size_t>{kAll / 8}, false).step_ms <= w.step_ms);
    CHECK(start.at_width(budget(1, room), std::vector<size_t>{0}, true).step_ms <= w.step_ms);
  }
  CHECK(!start.at_width(budget(1, kEach), std::vector<size_t>{0}, false).fits);
}

// A model without routed experts asks the same questions and has nothing to place.
void without() {
  StartFacts f = facts(4);
  f.of = {};
  const Start start(f);
  const Budget all = mqb::experts::budget(f.of, 1, std::vector{kOther + kEach}, std::vector{kOther}, size_t(1) << 30);
  CHECK(all_held(all) && all.cards[0].read_routed == 0 && all.cards[0].read_other == size_t(1) << 30);
  Budget b = all;
  CHECK_EQ(start.grow(b, {.pages = kSegment, .bytes = {kSegment * kPage}}).borrow, 0u);
  CHECK(start.tiers(b).empty() && start.in_host(b) == 0 && start.holds(b));
  start.check_host(b);
}

// Layers that only the card computes are held first beside layers the CPU computes; alone they are like any others.
void first() {
  Facts mixed = routed();
  mixed.layers = {&kCpu, &kCard, &kCpu, &kCard};
  const Budget b = budget(2, 5 * kAll / 8, mixed);
  CHECK((b.first == std::vector<uint8_t>{0, 1, 0, 1}));
  CHECK(b.cards[0].room.whole == 2 * kEach && b.cards[0].room.each == kLayers * kEach && b.cards[0].room.largest == kEach);
  for (const Form* form : {&kCard, &kCpu}) {
    const Budget same = budget(2, 5 * kAll / 8, routed(kLends, *form));
    CHECK((same.first == std::vector<uint8_t>(kLayers, 0)) && same.cards[0].room.whole == 0);
  }
  CHECK(b.cards[0].read_routed == kLayers * 4 * kEach && b.cards[0].read_other == size_t(1) << 30);
  // units that one card computes alone stand apart among several cards only
  Facts alone = routed();
  alone.alone = true;
  CHECK(!budget(1, kAll, alone).apart && budget(2, kAll, alone).apart && !budget(2, kAll).apart);
}

// The model's setting unless a start names another, and no name but the three; the least plan of a share gives up every
// expert but the read ahead's buffers, and none where they hold them all.
void options() {
  using Option = model::CopyAsk::Option;
  Settings s = settings(true);
  s.host = HostMode::Gpu;
  const Option other{"n-gram-location", "ssd"}, cpu[] = {other, {"host-experts", "cpu"}}, wrong[] = {{"host-experts", "none"}};
  CHECK(host_mode(s, {}) == HostMode::Gpu && host_mode(s, std::span(&other, 1)) == HostMode::Gpu);
  CHECK(host_mode(s, cpu) == HostMode::Cpu);
  bool refused = false;
  try {
    (void)host_mode(s, wrong);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHECK(refused);
  const model::FamilyCard::Memory all{.weights = kAll + kOther, .kv = 3, .state = 5, .scratch = 7};
  const model::FamilyCard::Memory a = least(all, routed(), 0, 1);
  CHECK(a.host > 0 && a.host < kAll);
  CHECK_EQ(a.weights + a.host, all.weights);
  CHECK_EQ(a.on_card() + a.host, all.on_card());
  Facts one = routed();
  one.layers.resize(1);   // the read ahead's places hold two layers
  CHECK_EQ(least(all, one, 0, 1).host, size_t(0));
  Facts stay = routed();
  stay.stay = true;
  CHECK(least(all, stay, 0, 1).weights == all.weights && least(all, {}, 0, 1).weights == all.weights);
}
}  // namespace

int main() {
  unsetenv("B70_EXPERTS_RESIDENT");
  unsetenv("B70_HOST_MARGIN_GB");
  places();
  stays();
  widths();
  without();
  first();
  options();
  std::printf("experts start_test: ok\n");
}
