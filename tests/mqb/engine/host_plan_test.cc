// What the copies of one process plan their host memory with (src/mqb/engine/host_plan.h), on the stand-in family and cards that
// are not there: copies of one card, and four cards as two pairs, made as a server makes them. A second copy of the same ask
// plans with the first one's figures and so puts the same experts on its cards; one that asks for something else, or has less
// room, plans with what is free and is told that the model's tables are there; other files, and a copy whose like is gone,
// know nothing of it.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_settings.h"
#include "mqb/engine/copy.h"
#include "mqb/experts/start.h"

namespace {
constexpr uint32_t kLayers = 4, kExperts = 32;
constexpr size_t kEach = size_t(64) << 20;   // an expert of a layer

struct Form final : mqb::blocks::ExpertFormat {
  Bytes bytes(const mqb::blocks::ExpertWidths&) const override { return {kEach - kEach / 4, kEach / 4}; }
};
const Form kForm;

model::Settings with_experts() {
  model::Settings s = small::kSettings.value;
  s.experts.emplace();
  return s;
}
const model::Settings kWithExperts = with_experts();

// The stand-in family with experts for the start to place, which keeps what each copy was planned with.
class Placing final : public model::ModelFamily {
 public:
  Placing() : info_(of_.info()) { info_.settings = &kWithExperts; }
  const model::FamilyInfo& info() const override { return info_; }
  bool takes(const model::CheckpointFacts& c) const override { return of_.takes(c); }
  model::CrossingAsk crosses(const model::CopyAsk& ask, uint32_t cards) const override { return of_.crosses(ask, cards); }
  model::FamilyCard::Memory plan(const model::CheckpointFacts& c, const model::CopyAsk& ask, uint32_t rank, uint32_t cards) const override {
    return of_.plan(c, ask, rank, cards);
  }
  std::vector<std::unique_ptr<model::FamilyCard>> cards(std::span<l0::Context* const> ctx, const model::CheckpointFacts& c,
                                                        const model::CopyAsk& ask, std::span<const model::CardSeat> seats) const override {
    const uint32_t n = uint32_t(ctx.size());
    const mqb::experts::Facts experts{.experts = kExperts, .chosen = 4, .hidden = 64, .inter = 64,
                                      .layers = std::vector<const mqb::blocks::ExpertFormat*>(kLayers, &kForm),
                                      .settings = &*kWithExperts.experts};
    Made m{.free = ask.host_free, .tables = ask.host_tables};
    for (const model::CardSeat& s : seats) m.spare.push_back(s.spare_bytes);
    const mqb::experts::Start start({.of = experts, .host_free = ask.host_free, .requests = ask.requests, .max_len = ask.max_len,
                                     .pages = 8, .pages_most = 8});
    const mqb::experts::Budget b = mqb::experts::budget(experts, n, m.spare, std::vector<size_t>(n, kLayers * kExperts * kEach), 0);
    for (uint32_t r = 0; r < n; ++r) m.on_card.push_back(start.tier(b, r).vram);
    made.push_back(std::move(m));
    return of_.cards(ctx, c, ask, seats);
  }

  struct Made {
    size_t free = 0;
    bool tables = false;
    std::vector<size_t> spare{};
    std::vector<std::vector<uint8_t>> on_card{};   // [card]: which experts
  };
  mutable std::vector<Made> made;

 private:
  small::SmallFamily of_;
  model::FamilyInfo info_;
};

// A part of the experts, beside the places others are read into ahead of their layer.
constexpr size_t kRoom = kLayers * kExperts * kEach / 8 * 7;

struct Copies {
  Copies(const Placing& family, std::span<l0::Context* const> all, uint32_t cards) : family(family), all(all), cards(cards) {}
  std::unique_ptr<mqb::engine::Copy> on(uint32_t pair, size_t room, uint32_t requests = 2, std::string_view dir = "/a") const {
    model::CheckpointFacts facts;
    facts.model_type = "small", facts.dir = dir;
    const model::CopyAsk ask{.max_len = 80, .requests = requests, .pool_pages = 2 * requests, .vocab = family.info().vocab};
    mqb::engine::Copy::Prompt prompt;
    prompt.cut.rows = {{0, small::kPromptRows}};
    prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
    prompt.split = [n = cards](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(n, rows); };
    prompt.waits = model::Wait::Word;
    const std::vector<size_t> spare(cards, room);
    return std::make_unique<mqb::engine::Copy>(all.subspan(size_t(pair) * cards, cards), family, facts, ask, prompt,
                                               mqb::engine::BatchCards::Prices{}, spare);
  }
  const Placing& family;
  std::span<l0::Context* const> all;
  uint32_t cards;
};

void test(std::span<l0::Context* const> all, uint32_t cards) {
  const Placing family;
  const Copies copies(family, all, cards);
  auto& made = family.made;
  auto first = copies.on(0, kRoom);
  CHECK(!made[0].tables);
  // a gigabyte more on its cards: the same plan nevertheless
  auto second = copies.on(1, kRoom + (size_t(1) << 30));
  CHECK_EQ(made[1].free, made[0].free);
  CHECK(!made[1].tables && made[1].spare == made[0].spare && made[1].on_card == made[0].on_card);
  size_t held = 0;
  for (const auto& card : made[0].on_card)
    for (const uint8_t e : card) held += e;
  CHECK(held > 0 && held < size_t(cards) * kLayers * kExperts);
  // less room, and another ask
  second.reset();
  second = copies.on(1, kRoom / 2);
  CHECK(made[2].tables && made[2].spare == std::vector<size_t>(cards, kRoom / 2) && made[2].on_card != made[0].on_card);
  second.reset();
  second = copies.on(1, kRoom, 1);
  CHECK(made[3].tables);
  // the first one's like is found once it is made again beside this one
  first.reset();
  first = copies.on(0, kRoom);
  CHECK(made[4].tables);
  second.reset();
  second = copies.on(1, kRoom);
  CHECK(made[5].tables && made[5].free == made[4].free);
  const auto other = copies.on(1, kRoom, 2, "/b");
  CHECK(!made[6].tables);
  first.reset(), second.reset();
  second = copies.on(0, kRoom);
  CHECK(!made[7].tables);
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  for (const uint32_t cards : {1u, 2u}) test(all, cards);
  std::printf("host_plan_test ok\n");
}
