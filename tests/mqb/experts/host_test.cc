// The hand-off between the cards and the CPU (mqb/experts/host.h), on the small test family's experts and the stand-in
// driver, for one, two and four cards. The stand-in writes every event at once: what a card or the host sees late is not shown.
//   - steps of 1 to 16 rows, the row count changing between them, give every row's sum, and the CPU computes each hand-off
//     once, also when the host thread has time to look again behind the step; where some layers of experts lie whole on a
//     card too, which hands them off alone
//   - where a list begins no event of any row count is set: behind the measurement at the start, behind each step, behind one
//     that was set and not submitted, behind one that was given up, and where a `done` was set again behind its step
//   - a hand-off of the measurement that does not arrive: the card is let go on and the measurement is made again
//   - none that arrives: an error in words, with nothing left waiting on the card
#include <level_zero/ze_api.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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
#include "mqb/experts/cpu/expert.h"
#include "mqb/experts/host.h"

namespace {
using mqb::experts::Host;
constexpr uint32_t kRows = Host::kRows;
constexpr uint64_t kMs = 1'000'000, kLong = 10'000 * kMs;

// The family's experts on the CPU, whole ones and a card's parts, their jobs counted.
using Run = decltype(mqb::experts::cpu::Expert::run);
std::array<Run, 2> own_run{};
std::atomic<uint32_t> jobs_run{0};
template <uint32_t part>
void counted(const mqb::experts::cpu::Job* jobs, uint32_t count, mqb::experts::cpu::Pool* pool, mqb::experts::cpu::Isa isa) {
  jobs_run += count;
  own_run[part](jobs, count, pool, isa);
}
// A card's jobs for layer `layer` in a step of these rows: the experts in host memory are the odd ones.
uint32_t jobs_of(const std::vector<uint32_t>& x, uint32_t layer) {
  std::map<uint32_t, uint32_t> rows;
  for (const uint32_t v : x)
    for (const uint32_t e : small::chosen_by(v, small::word_of(layer)))
      if (e % 2 == 1) ++rows[e];
  uint32_t n = 0;
  for (const auto& [e, of] : rows) n += (of + mqb::experts::cpu::kMaxRows - 1) / mqb::experts::cpu::kMaxRows;
  return n;
}

void unset(const Host& host, uint32_t cards) {
  for (uint32_t r = 0; r < cards; ++r)
    for (uint32_t M = 1; M <= kRows; ++M)
      for (uint32_t l = 0; l < small::kExpertLayers; ++l) {
        if (!host.has(r, M, l)) continue;
        const Host::Channel c = host.channel(r, M, l);
        CHECK_EQ(zeEventQueryStatus(c.ready), ZE_RESULT_NOT_READY);
        CHECK_EQ(zeEventQueryStatus(c.done), ZE_RESULT_NOT_READY);
      }
}

struct Seat {
  Seat(l0::Context& ctx, uint32_t cards, uint32_t rank, bool whole)
      : module(ctx.module(small::module_file())), experts(ctx, *module, cards, rank, kRows, 32, false, whole),
        sums(ctx, l0::MemKind::Device, kRows * 4), queue(ctx), fence(queue) {}
  std::shared_ptr<l0::Module> module;
  small::SmallExperts experts;
  l0::Mem sums;
  l0::Queue queue;
  l0::Fence fence;
};

class Copy {
 public:
  explicit Copy(std::span<l0::Context* const> ctx, bool whole = false) : ctx_(ctx.begin(), ctx.end()) {
    for (uint32_t r = 0; r < ctx.size(); ++r) seats_.push_back(std::make_unique<Seat>(*ctx[r], uint32_t(ctx.size()), r, whole));
    for (const auto& s : seats_) parts_.push_back(&s->experts.part());
  }
  std::unique_ptr<Host> host() const {
    std::array<mqb::experts::cpu::Expert, small::kExpertLayers> experts;
    std::vector<const mqb::experts::cpu::Expert*> of;
    for (uint32_t l = 0; l < experts.size(); ++l) {
      experts[l] = seats_[0]->experts.on_cpu(l);
      const bool whole = experts[l].inter == small::kInner;
      own_run[whole] = std::exchange(experts[l].run, whole ? counted<1> : counted<0>);
      of.push_back(&experts[l]);
    }
    return std::make_unique<Host>(ctx_, parts_, of, mqb::experts::HostMode::Cpu);
  }
  // The cards' lists of a step of `rows` rows, submitted; end() waits for them and checks the sums.
  void begin(Host& host, uint32_t rows) {
    lists_.clear();
    x_.clear();
    for (uint32_t r = 0; r < rows; ++r) x_.push_back(small::embed(++id_));
    const std::vector<uint32_t> zero(kRows);
    for (size_t r = 0; r < seats_.size(); ++r) {
      Seat* const s = seats_[r].get();
      ze_null::write(s->experts.x(), x_.data(), x_.size() * 4);
      ze_null::write(s->sums.ptr(), zero.data(), zero.size() * 4);
      lists_.push_back(l0::CmdList::regular(*ctx_[r]));
      s->experts.step(lists_.back(), rows, false, &host, s->sums.ptr());
      lists_.back().close();
    }
    host.before_step(rows);
    CHECK(host.on(rows));
    unset(host, cards());
    jobs_run = 0;
    for (size_t r = 0; r < seats_.size(); ++r) seats_[r]->queue.execute(lists_[r], &seats_[r]->fence);
  }
  void end() {
    for (const auto& s : seats_) CHECK(s->fence.wait_for(kLong));
    std::vector<uint32_t> all(x_.size()), part(x_.size());
    for (const auto& s : seats_) {
      ze_null::read(s->sums.ptr(), part.data(), part.size() * 4);
      for (size_t i = 0; i < all.size(); ++i) all[i] += part[i];
    }
    for (size_t i = 0; i < all.size(); ++i) CHECK_EQ(all[i], small::experts_of(x_[i]));
    std::this_thread::sleep_for(std::chrono::milliseconds(3));   // the host thread looks for hand-offs meanwhile
    uint32_t jobs = 0;
    for (uint32_t l = 0; l < small::kExpertLayers; ++l)
      for (const auto& s : seats_) jobs += s->experts.routed().here(l) ? jobs_of(x_, l) : 0;
    CHECK_EQ(jobs_run.load(), jobs);
  }
  Seat& seat(uint32_t r) { return *seats_[r]; }
  uint32_t cards() const { return uint32_t(seats_.size()); }

 private:
  std::vector<l0::Context*> ctx_;
  std::vector<std::unique_ptr<Seat>> seats_;
  std::vector<const mqb::experts::Part*> parts_;
  std::vector<l0::CmdList> lists_;
  std::vector<uint32_t> x_;
  uint32_t id_ = 0;
};

void test(std::span<l0::Context* const> ctx, bool whole) {
  Copy copy(ctx, whole);
  const std::unique_ptr<Host> host = copy.host();
  unset(*host, copy.cards());
  const auto steps = [&] {
    for (const uint32_t rows : {1u, 1u, 4u, 2u, 16u, 16u, 1u, 3u, 8u, 4u}) {
      copy.begin(*host, rows);
      copy.end();
    }
  };
  steps();
  host->before_step(4);   // set and not submitted
  steps();
  for (uint32_t r = 0; r < copy.cards(); ++r)   // the last step had 4 rows: as a signal that is written late leaves it
    CHECK_EQ(zeEventHostSignal(host->channel(r, 4, 0).done), ZE_RESULT_SUCCESS);
  steps();

  // the first card's hand-off does not arrive: its list stands until the answer is given in the CPU's place
  ze_null::lose(0, ze_null::Signal::Event, 1);
  copy.begin(*host, 4);
  for (uint32_t r = 1; r < copy.cards(); ++r) CHECK(copy.seat(r).fence.wait_for(kLong));
  CHECK(!copy.seat(0).fence.wait_for(50 * kMs));
  for (uint32_t l = 0; l < small::kExpertLayers; ++l)
    if (host->has(0, 4, l)) CHECK_EQ(zeEventHostSignal(host->channel(0, 4, l).done), ZE_RESULT_SUCCESS);
  CHECK(copy.seat(0).fence.wait_for(kLong));
  host->reset();
  unset(*host, copy.cards());
  steps();
}

void measured_again(std::span<l0::Context* const> ctx) {
  Copy copy(ctx);
  ze_null::lose(0, ze_null::Signal::Event, 3);
  const std::unique_ptr<Host> host = copy.host();
  CHECK_EQ(ze_null::to_lose(0, ze_null::Signal::Event), 0u);
  unset(*host, copy.cards());
  copy.begin(*host, 1);
  copy.end();
}

void never_arrives(std::span<l0::Context* const> ctx) {
  Copy copy(ctx);
  ze_null::lose(0, ze_null::Signal::Event, 1, UINT32_MAX);
  std::string said;
  try {
    copy.host();
  } catch (const std::runtime_error& e) {
    said = e.what();
  }
  ze_null::lose(0, ze_null::Signal::Event, 0);
  CHECK(said.contains("card 0 and the CPU could not hand"));
  const std::unique_ptr<Host> host = copy.host();   // the card took everything up to there
  copy.begin(*host, 4);
  copy.end();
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
  for (const uint32_t n : {1u, 2u, 4u}) {
    for (const bool whole : {false, true}) test(std::span<l0::Context* const>(all.data(), n), whole);
    std::printf("experts_host_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  measured_again(std::span<l0::Context* const>(all.data(), 1));
  never_arrives(std::span<l0::Context* const>(all.data(), 1));
  std::printf("experts_host_test: hand-offs that do not arrive OK\n");
  return 0;
}
