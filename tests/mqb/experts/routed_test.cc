// One card's routed experts as its lists read them (src/mqb/experts/routed.h), for one to four cards and one to sixteen
// requests, on the driver that is not there: the cards' parts of a layer make up the whole of it and the drafting layer lies
// on one card; every expert's address stands in the table where its block is; a step's and a chunk's description follow from
// what the model states of its experts; and the CPU takes a part only where it can compute every layer's. Where a layer lies whole
// on one card everything follows from that: the bytes, the loader's lines, the room, the table, the lists of the card that has it and
// of those that have not; and two cards that leave each other their sums have the same ones as with every layer cut.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "l0/ze_null.h"
#include "model/small_family/small_experts.h"
#include "model/small_family/small_kernels.h"
#include "mqb/experts/routed.h"
#include "mqb/experts/start.h"

namespace {
using namespace mqb::experts;
using mqb::blocks::ExpertChunk;
using mqb::blocks::ExpertRows;
using mqb::blocks::ExpertStep;
using mqb::blocks::ExpertWidths;
using Order = ExpertRows::Order;

constexpr uint32_t kLayers = 3, kExperts = 8, kInter = 48;

// A form of the test's: read through a table or not, int8 rows over a copy, the CPU's or not.
struct Form final : mqb::blocks::ExpertFormat {
  Form(bool all_by_table, bool computed) : by(all_by_table), computed(computed) {}
  bool by, computed;
  Bytes bytes(const ExpertWidths& w) const override { return {size_t(w.inter) * 8, size_t(w.inter) * 4}; }
  bool by_table() const override { return by; }
  Order order(uint32_t rows, bool several, const mqb::blocks::ExpertWeights&) const override {
    return several ? Order::Planned : rows > 1 ? Order::Once : Order::Each;
  }
  mqb::blocks::ExpertShape shape(const ExpertWidths& w) const override {
    return {.experts = w.experts, .per_row = w.chosen, .shared = w.shared, .together = 4};
  }
  bool int8_rows(const mqb::blocks::ExpertWeights& w) const override { return w.up8 != nullptr; }
  const cpu::Expert* on_cpu(const ExpertWidths&) const override {
    static const cpu::Expert some{};
    return computed ? &some : nullptr;
  }
};
const Form kTable(true, true), kDirect(false, true), kCardOnly(false, false);
constexpr Settings kSettings{.lend = {}, .ahead = 2, .host = {}, .copy_from_rows = 1, .copy_from_chunks = 1, .pieces_from_rows = 1, .copy_piece_mb = 1};

Facts facts(const Form& form, bool settings = true) {
  return {.experts = kExperts, .chosen = 2, .hidden = 64, .inter = kInter, .shared = true, .layers = std::vector<const mqb::blocks::ExpertFormat*>(kLayers, &form),
          .draft = &form, .settings = settings ? &kSettings : nullptr, .int8 = true};
}
// Expert e of layer l lies on the card where e + l is even.
Tier tier() {
  Tier t = whole(kLayers, kExperts);
  for (uint32_t l = 0; l < kLayers; ++l)
    for (uint32_t e = 0; e < kExperts; ++e) t.vram[l * kExperts + e] = (e + l) % 2 == 0;
  return t;
}

void parts() {
  const Facts of = facts(kTable);
  for (uint32_t cards = 1; cards <= 4; ++cards) {
    for (uint32_t l = 0; l < kLayers; ++l) {
      uint32_t inter = 0;
      for (uint32_t r = 0; r < cards; ++r) inter += lies(of, l, cards).on(r) ? widths(of, l, cards).inter : 0;
      CHECK_EQ(inter, kInter);
      CHECK_EQ(widths(of, l, cards).split, cards > 1);
      CHECK_EQ(cards * expert_bytes(of, l, cards).both(), expert_bytes(of, l, 1).both());
    }
    const ExpertWidths draft = widths(of, of.drafting(), cards);
    CHECK(draft.inter == kInter && !draft.split);
    for (uint32_t r = 0; r < cards; ++r) CHECK_EQ(lies(of, of.drafting(), cards).on(r), r + 1 == cards);
    for (uint32_t r = 0; r < cards; ++r) {
      CHECK_EQ(host_bytes(of, r, cards, tier()), kLayers * kExperts / 2 * expert_bytes(of, 0, cards).both());
      CHECK_EQ(widest_drafting(of, r, cards), r + 1 == cards ? kInter : kInter / cards);
      CHECK_EQ(widest(of, cards), kInter / cards);
    }
  }
}

// A card's blocks of every layer, each in memory of its own.
struct Blocks {
  Blocks(l0::Context& ctx, const Facts& of, uint32_t cards, uint32_t layers) {
    for (uint32_t l = 0; l < layers; ++l) {
      const auto one = expert_bytes(of, l, cards);
      up.emplace_back(ctx, l0::MemKind::Device, kExperts * one.up);
      down.emplace_back(ctx, l0::MemKind::Device, kExperts * one.down);
      host.emplace_back(ctx, l0::MemKind::Host, kExperts * one.both());
      slots.push_back({.up = up.back().ptr(), .down = down.back().ptr(), .host = host.back().ptr(), .shared_up = up.back().ptr(),
                       .up8 = l == 1 ? down.back().ptr() : nullptr, .bias = host.back().ptr()});
    }
  }
  std::vector<l0::Mem> up, down, host;
  std::vector<Routed::Slots> slots;
};

// Layer 1 of three whole on the second card of two, the others cut.
void one_whole(std::span<l0::Context* const> ctx) {
  Facts of = facts(kTable);
  of.draft = nullptr;
  of.whole_on = {Facts::kCut, 1, Facts::kCut};
  const size_t all = expert_bytes(of, 0, 1).both(), half = expert_bytes(of, 0, 2).both();
  CHECK(expert_bytes(of, 1, 2).both() == all && !widths(of, 1, 2).split && !sums_of(of, 0, 2) && sums_of(of, 1, 2) == 1u);
  CHECK(lies(of, 1, 1).on(0) && !sums_of(of, 1, 1));   // one card has them all, whatever is said for several
  for (const uint32_t r : {0u, 1u}) {
    CHECK_EQ(held_bytes(of, r, 2), kExperts * (2 * half + r * all));
    CHECK_EQ(largest(of, r, 2), r ? all : half);
    CHECK_EQ(widest(of, 2), kInter);
    const mqb::loader::Residence lines = residence(of, r, 2);
    CHECK(lines.shares[0].cards == 2 && lines.shares[0].rank == r && lines.shares[1].rank == 0 && lines.shares[1].cards == r);
    // what the budget leaves, what a token reads, what the fill gives
    const std::vector<size_t> plan{2 * kExperts * half, kExperts * (2 * half + all)}, room(2, size_t(1) << 20);
    const Budget b = budget(of, 2, room, plan, 1000);
    CHECK(b.cards[r].room.each == 2 * half + r * all && b.cards[r].read_routed == of.chosen * b.cards[r].room.each && b.cards[r].read_other == 1000);
    const Tier none = fill(b, r, nullptr, "none");
    CHECK_EQ(none.n_vram(1), r ? 0u : kExperts);   // none of another card's is missing here
    CHECK(none.share({}) == 0.0);
    CHECK_EQ(host_bytes(of, r, 2, none), kExperts * b.cards[r].room.each);

    const Blocks blocks(*ctx[r], of, 2, kLayers);
    std::vector<Routed::Slots> slots = blocks.slots;
    if (r == 0) slots[1] = {};
    Routed routed(of, {r, 2});
    routed.placed(*ctx[r], tier(), slots);
    CHECK(routed.part().layers[1].host.bytes == r * kExperts / 2 * all && routed.part().layers[1].inter == r * kInter);
    if (r == 0) {
      std::vector<uint64_t> row(2 * kExperts, 1);
      ze_null::read(static_cast<const uint8_t*>(routed.table()) + row.size() * 8, row.data(), row.size() * 8);
      CHECK(std::ranges::all_of(row, [](uint64_t at) { return at == 0; }));
    }
    std::array<uint32_t, 64> there{}, here{};
    void *const out[] = {there.data()}, *const in[] = {here.data()};
    const model::CardSeat::Landing box{.out = out, .in = in, .state = &here[60], .rows = 16, .limit = 5};
    const ExpertStep cut = routed.step(0, 4, true, nullptr, &box, &box), s = routed.step(1, 4, true, nullptr, &box, &box);
    CHECK(!cut.away && cut.sums->takes && cut.inner && cut.sums->out == there.data());
    CHECK(s.away == (r == 0) && s.sums->takes == (r == 0) && !s.inner && (s.sums->out == there.data()) == (r == 1) && s.sums->in == here.data());
    CHECK(routed.chunk(1, 100).away == (r == 0) && !routed.chunk(0, 100).away);
    bool refused = false;   // blocks of a layer that lies elsewhere, or none of one that lies here
    try {
      std::vector<Routed::Slots> wrong = blocks.slots;
      if (r == 1) wrong[1] = {};
      Routed(of, {r, 2}).placed(*ctx[r], tier(), wrong);
    } catch (const std::logic_error&) {
      refused = true;
    }
    CHECK(refused);
  }
}

// The small family's layers in a step of several requests' rows, on two cards that leave each other their sums: every card has
// the whole of them, the experts all cut or some layers whole on a card.
void crossed(std::span<l0::Context* const> ctx) {
  constexpr uint32_t kRows = 16;
  for (const bool whole : {false, true}) {
    std::vector<std::shared_ptr<l0::Module>> modules;
    std::vector<std::unique_ptr<small::SmallExperts>> of;
    std::vector<l0::Mem> boxes, sums;   // [card]: a box a layer, two words a row as a row has two values; the rows' sums
    const std::vector<uint32_t> none(size_t(small::kExpertLayers) * 2 * kRows);
    for (uint32_t r = 0; r < 2; ++r) {
      modules.push_back(ctx[r]->module(small::module_file()));
      of.push_back(std::make_unique<small::SmallExperts>(*ctx[r], *modules.back(), 2, r, kRows, 32, false, whole));
      boxes.emplace_back(*ctx[r], l0::MemKind::Device, none.size() * 4);
      sums.emplace_back(*ctx[r], l0::MemKind::Device, kRows * 4);
    }
    for (const uint32_t rows : {5u, 16u}) {
      std::vector<uint32_t> x(rows);
      for (uint32_t i = 0; i < rows; ++i) x[i] = small::embed(i * 7 + rows);
      std::vector<l0::CmdList> lists;
      std::vector<std::unique_ptr<l0::Queue>> queues;
      std::vector<std::unique_ptr<l0::Fence>> fences;
      for (uint32_t r = 0; r < 2; ++r) {
        ze_null::write(boxes[r].as<uint8_t>(), none.data(), none.size() * 4);
        ze_null::write(sums[r].as<uint8_t>(), none.data(), kRows * 4);
        ze_null::write(of[r]->x(), x.data(), x.size() * 4);
      }
      std::vector<std::array<void*, 2>> at(2 * small::kExpertLayers);   // [card x layer]: out, in
      std::vector<model::CardSeat::Landing> landings;
      for (uint32_t i = 0; i < at.size(); ++i) {
        const uint32_t r = i / small::kExpertLayers, l = i % small::kExpertLayers;
        at[i] = {boxes[1 - r].as<uint32_t>() + l * 2 * kRows, boxes[r].as<uint32_t>() + l * 2 * kRows};
        landings.push_back({.out = std::span<void* const>(&at[i][0], 1), .in = std::span<void* const>(&at[i][1], 1), .rows = kRows});
      }
      for (uint32_t r = 0; r < 2; ++r) {
        lists.push_back(l0::CmdList::regular(*ctx[r]));
        of[r]->step(lists.back(), rows, true, nullptr, sums[r].ptr(), std::span(landings).subspan(r * small::kExpertLayers, small::kExpertLayers));
        lists.back().close();
        queues.push_back(std::make_unique<l0::Queue>(*ctx[r]));
        fences.push_back(std::make_unique<l0::Fence>(*queues.back()));
      }
      for (uint32_t r = 0; r < 2; ++r) queues[r]->execute(lists[r], fences[r].get());
      for (uint32_t r = 0; r < 2; ++r) {
        CHECK(fences[r]->wait_for(10'000'000'000));
        std::vector<uint32_t> got(rows);
        ze_null::read(sums[r].as<uint8_t>(), got.data(), rows * 4);
        for (uint32_t i = 0; i < rows; ++i) CHECK_EQ(got[i], small::experts_of(x[i]));
      }
    }
  }
}

void addresses(l0::Context& ctx, uint32_t rank, uint32_t cards) {
  const bool drafts = rank + 1 == cards;
  const Tier t = tier();
  for (const Form* form : {&kTable, &kDirect}) {
    const Facts of = facts(*form);
    const Blocks b(ctx, of, cards, kLayers + drafts);
    Routed routed(of, {rank, cards});
    routed.placed(ctx, t, b.slots);
    const uint32_t rows = kLayers + (drafts && form->by);   // the drafting layer has a row where its form reads nothing else
    CHECK_EQ(routed.bytes(), table_bytes(rows, kExperts));
    std::vector<uint64_t> at(size_t(rows) * 2 * kExperts);
    ze_null::read(static_cast<const uint8_t*>(routed.table()), at.data(), at.size() * 8);
    for (uint32_t l = 0; l < rows; ++l) {
      const auto one = expert_bytes(of, l, cards);
      size_t here = 0, away = 0, all_away = l < kLayers ? kExperts / 2 : 0;
      for (uint32_t e = 0; e < kExperts; ++e) {
        const bool on_card = l == kLayers || t.resident(l, e);
        const uint64_t up = on_card ? reinterpret_cast<uint64_t>(b.up[l].ptr()) + here * one.up
                                    : reinterpret_cast<uint64_t>(b.host[l].ptr()) + away * one.up;
        const uint64_t down = on_card ? reinterpret_cast<uint64_t>(b.down[l].ptr()) + here * one.down
                                      : reinterpret_cast<uint64_t>(b.host[l].ptr()) + all_away * one.up + away * one.down;
        CHECK_EQ(at[size_t(l) * 2 * kExperts + e], up);
        CHECK_EQ(at[(size_t(l) * 2 + 1) * kExperts + e], down);
        ++(on_card ? here : away);
      }
      CHECK(routed.chunk(l, 1).weights.table == static_cast<const uint64_t*>(routed.table()) + size_t(l) * 2 * kExperts);
    }
    if (drafts && !form->by) CHECK(routed.chunk(kLayers, 1).weights.table == nullptr);
    CHECK(routed.part().layers.size() == kLayers && routed.part().in_host());
    CHECK(routed.part().layers[1].inter == kInter / cards && routed.part().shape.slots == 3);
  }
  // every expert on the cards: no table, and nothing to move
  const Facts whole_ones = facts(kDirect, false);
  const Blocks b(ctx, whole_ones, cards, kLayers);
  Routed routed(whole_ones, {rank, cards});
  routed.placed(ctx, {}, b.slots);
  CHECK(!routed.table() && routed.bytes() == 0 && !routed.loans(ctx, {}) && routed.chunk(0, 1).weights.first() == b.slots[0].up);
  bool refused = false;
  try {
    Routed(whole_ones, {rank, cards}).placed(ctx, {}, std::span(b.slots).first(kLayers - 1));
  } catch (const std::logic_error&) {
    refused = true;
  }
  CHECK(refused);
}

void lists(l0::Context& ctx, uint32_t rank, uint32_t cards) {
  const bool drafts = rank + 1 == cards;
  Facts of = facts(kDirect);
  of.laid_from = 77;
  const Blocks b(ctx, of, cards, kLayers + drafts);
  Routed routed(of, {rank, cards});
  routed.placed(ctx, tier(), b.slots);
  std::array<uint32_t, 64> there{}, here{};
  void *const out[] = {there.data()}, *const in[] = {here.data()};
  const model::CardSeat::Landing box{.out = out, .in = in, .state = &here[60], .rows = 16, .limit = 5};
  for (uint32_t rows = 1; rows <= 16; ++rows)
    for (const bool several : {false, true}) {
      const ExpertStep s = routed.step(1, rows, several, nullptr, cards > 1 ? &box : nullptr);
      CHECK(s.rows.rows == rows && s.rows.several == several && s.rows.table && !s.rows.cpu);
      CHECK(s.rows.order == (several ? Order::Planned : rows > 1 ? Order::Once : Order::Each));
      CHECK(s.weights.format == &kDirect && s.weights.bias == b.slots[1].bias && s.widths.inter == kInter / cards);
      CHECK(s.sums.has_value() == (cards > 1) && !s.inner);
      if (s.sums) CHECK(s.sums->out == there.data() && s.sums->in == here.data() && s.sums->spins == 5 && s.sums->rank == rank);
      if (drafts) {   // whole on its card: it crosses nothing, whatever landing the list has
        const ExpertStep d = routed.step(routed.drafting(), rows, several, nullptr, &box, &box);
        CHECK(!d.sums && !d.inner && d.widths.inter == kInter);
      }
    }
  CHECK(mail(box, mqb::fiber::tp::Wait::Word, rank, 16).out == &there[4]);
  for (uint32_t l = 0; l < kLayers; ++l)
    for (const uint32_t rows : {1u, 63u, 64u, 1000u}) {
      const ExpertChunk c = routed.chunk(l, rows, ExpertChunk::Part::First);
      CHECK(c.part == ExpertChunk::Part::First && c.rows == rows && c.layer == l && c.laid_from == 77);
      CHECK(c.sort.binary == "experts_prompt_sort_E8_T2" && c.sort.lanes == kExperts);
      CHECK(c.listed % 4 == 0 && c.listed >= c.items() && c.listed < c.items() + 4);
      CHECK_EQ(c.int8, l == 1);   // the layer that has a copy for int8 rows
    }
}

void computed(std::span<l0::Context* const> ctx) {
  std::vector<std::shared_ptr<l0::Module>> modules;
  std::vector<std::unique_ptr<small::SmallExperts>> made;
  std::vector<const Routed*> of;
  const uint32_t cards = uint32_t(ctx.size());
  for (uint32_t r = 0; r < cards; ++r) {
    modules.push_back(ctx[r]->module(small::module_file()));
    made.push_back(std::make_unique<small::SmallExperts>(*ctx[r], *modules.back(), cards, r, 16, 32, false));
    of.push_back(&made.back()->routed());
  }
  CHECK(hosts(ctx, of, HostMode::Gpu, 2).empty());
  const auto routes = hosts(ctx, of, HostMode::Cpu, 3);
  CHECK_EQ(routes.size(), size_t(3));
  for (uint32_t r = 0; r < cards; ++r)
    for (uint32_t rows = 1; rows <= 16; ++rows) {
      const ExpertStep s = of[r]->step(0, rows, false, routes[1].get());
      CHECK(s.rows.cpu && s.cpu.ready == routes[1]->channel(r, rows, 0).ready);
    }
  // one layer that nothing on the CPU computes, and there is no side of the CPU's
  Facts mixed = facts(kDirect);
  mixed.layers[2] = &kCardOnly;
  const Blocks b(*ctx[0], mixed, cards, kLayers);
  Routed routed(mixed, {0, cards});
  routed.placed(*ctx[0], tier(), b.slots);
  CHECK(hosts(ctx.first(1), std::vector<const Routed*>{&routed}, HostMode::Cpu, 1).empty());
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  small::expert_kernels();
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  parts();
  for (uint32_t cards = 1; cards <= 4; ++cards)
    for (uint32_t r = 0; r < cards; ++r) addresses(*all[r], r, cards), lists(*all[r], r, cards);
  one_whole(std::span<l0::Context* const>(all.data(), 2));
  crossed(std::span<l0::Context* const>(all.data(), 2));
  for (const uint32_t cards : {1u, 2u, 4u}) computed(std::span<l0::Context* const>(all.data(), cards));
  std::printf("experts_routed_test: ok\n");
  return 0;
}
