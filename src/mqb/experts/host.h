#pragma once
// The experts in host memory computed on the CPU, where they lie, instead of read by the card over the link: for the
// steps of 1 .. kFew rows and the step of kRows rows, on one card or two.
//
// **On two cards** each holds its half of every expert. Each hands off its own halves at every layer, both cards at once;
// the CPU computes each half into that card's cpu_y, and the card's down sends it to the other as its own partial: the
// exchange and what follows it are unchanged. The host thread serves the two cards' hand-offs of a layer together - it
// waits for the second card's (microseconds behind the first: the cards meet at every layer's exchange) and runs both
// cards' halves in one pool run a phase (cpu::Expert); the route's CPU cost is a half's in that batch.
//
// **The hand-off, per layer with a mirror** (recorded by the model's lists from channel()): behind the route the list
// copies its M rows of x (bf16) and of the route to host memory and signals `ready`; gate||up runs without the CPU's
// experts; the list waits on `done`; the down takes the CPU's fp32 sums from cpu_y. The
// host thread polls the running M's `ready` events (each card's layers in order), finds the experts in the layer's
// mirror from its own copy of the card's table rows, gives the first dec[M][n] of the n to the CPU (bit for bit the
// card's), writes cpu_y and signals `done`. The card and the host derive the same set from the same rows, route and
// table, which change only between steps.
//
// **An event is signalled once in a run of the list, and the host makes every reset.** Each hand-off has a `ready` and a `done` of
// its own. Neither side sees the other's writes to an event in one piece, nor those to two events in the order they were made:
//   - a reset of `done` by the card right behind its wait may meet a signal that is not written in all its parts yet. The rest
//     lands behind the reset, `done` is set when the list runs again, and the card goes straight through its wait, without the
//     CPU's sums. So the host resets it, behind the end of the run: before_step() stands in front of every submission of a list
//     with hand-offs, the lists of the step before have ended there (the engine waits for them), and it waits for the host thread
//     to be done with its signals
//   - a reset of `ready` may arrive behind the signal of `done` made after it, and take away what the card signals next. The host
//     thread resets it where it takes the hand-off, with a store fence before the signal, and the same event comes again only in
//     the next run
// So both are unset wherever a list with hand-offs begins: they are made unset, a list that is recorded or set and not run signals
// nothing, a list of another row count has its own, measure() resets behind each of its runs, and reset() clears all behind the
// end of a failed step's lists.
//
// **The choice** (HostMode::Auto): at startup a ~100 ms measurement - one expert on the CPU at 1 and kFew rows, one
// expert's blocks over the actual link, the hand-off's own cost - gives each M's per-expert costs; dec splits a layer's n
// misses between the CPU and the link to finish soonest (the CPU's share runs while the card reads the rest), and the
// hand-off lists run at M where an expert on the CPU plus a hand-off costs less than one over the link. While requests
// write, the observed CPU time an expert (an EWMA; the CPU is shared) re-splits the misses between steps, the row counts
// that hand off staying the startup measurement's; a change prints one line. Cpu: every host expert on the CPU at every
// M. Gpu: none of this.
//
// **Nothing to hand off.** While every expert of host memory has a copy on the cards (mqb/experts/lend.h), a hand-off costs
// its wait and brings nothing: on() then says no, and the step runs the list without one. The answer is that of the tables'
// rows as they stand: whoever moves a row calls set_rows() before the next step is set, and a step asks behind the pages it
// takes, so the step in which the K/V pool grows into the experts' memory hands off already. Either list computes the same bits.
#include <level_zero/ze_api.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "mqb/experts/cpu/pool.h"
#include "mqb/experts/cpu/expert.h"
#include "mqb/experts/part.h"
#include "mqb/experts/settings.h"

namespace mqb::experts {

class Host {
 public:
  static constexpr uint32_t kRows = kHostRows;   // the most rows a hand-off carries
  static constexpr uint32_t kFew = 4;                           // the plain verify step's most rows: what is timed beside one

  // `parts`: a card each, over `cards` (views of one Level Zero context); copied here. `experts` [layer]: what computes
  // an expert of the layer, in the model's own form and as wide as the cards hold it. Measures, decides, logs one line and starts the host thread. Construct
  // only where some layer has a mirror (Part::in_host).
  // `pool_of`: another request's route of the same engine (several requests in flight) - this one runs its experts on
  // that route's pool, one route's batch at a time: two pools pinned to the same cores spin against each other.
  // It takes that route's startup costs (the CPU's, the link's, a hand-off's) rather than timing its own.
  Host(const std::vector<l0::Context*>& cards, std::span<const Part* const> parts,
       std::span<const cpu::Expert* const> experts, HostMode mode, const Host* pool_of = nullptr);
  ~Host();
  Host(const Host&) = delete("runs its own threads; pass it by reference");
  Host& operator=(const Host&) = delete("runs its own threads; pass it by reference");

  // A layer's hand-off on card `card` at M rows (li: the layer; valid when has(card, M, li)).
  struct Channel {
    ze_event_handle_t ready = nullptr, done = nullptr;
    void* x = nullptr;              // host: bf16 [M][hidden]
    void* route = nullptr;          // host: u32 [M][Shape::route_words]
    const float* cpu_y = nullptr;   // host: fp32 [M][Shape::slots][hidden]
    const uint32_t* dec = nullptr;  // host: u32 [most() + 1], this M's
    uint64_t mlo = 0, msz = 0;      // the layer's mirror
  };
  bool has(uint32_t card, uint32_t M, uint32_t li) const;   // false for a list of more rows than a hand-off carries
  Channel channel(uint32_t card, uint32_t M, uint32_t li) const;

  // Whether a step of M rows runs the list with the hand-offs, on every card alike.
  bool on(uint32_t M) const { return host_takes(M) && on_[M] && missing_; }
  // Between steps, before lists at M rows run (every card's list at M, each through all its host-RAM layers) and with those of
  // the step before ended: reset the `done` events that step used, re-decide
  // on drift (one line when the route changes), then let the host thread poll M's events (when the CPU-route list runs
  // at M).
  void before_step(uint32_t M);
  // The rows the card's table now holds (the loans'; between steps).
  void set_rows(uint32_t card, const std::vector<uint64_t>& rows);
  // After a failed or abandoned step, its lists ended or never submitted: every event reset, every card back at its first layer.
  void reset();

 private:
  struct Card {
    Part part;
    uint32_t n = 0;                             // its layers
    std::vector<uint32_t> host_layers;          // li with a mirror, in order
    std::vector<uint8_t> has;                   // [li]
    std::vector<uint64_t> mlo, msz;             // [li]
    std::vector<uint64_t> rows;                 // [li][2][experts]: the table rows (gate||up then down addresses)
    std::unique_ptr<l0::SyncEventPool> ev;      // [M - 1][li][ready, done]
    std::unique_ptr<l0::Mem> x, route, y;
    std::array<uint32_t, kRows + 1> cursor{};   // [M]: index into host_layers of the next hand-off
  };
  uint32_t ev_index(const Card& c, uint32_t M, uint32_t li, uint32_t which) const {
    return ((M - 1) * c.n + li) * 2 + which;
  }
  void measure(const std::vector<l0::Context*>& cards);
  void decide(bool log);
  void find_missing();   // whether some card's table has an expert in host memory (reads_host)
  bool route();   // dec and on_ for mode_ from the costs; true when on_ changed
  // The first card with a layer in host memory: the costs are measured on that layer (li).
  uint32_t first(uint32_t& li) const;
  // A hand-off's CPU experts appended to `jobs` (the order the lists number them in); returns how many.
  uint32_t collect(const Card& c, uint32_t M, uint32_t li, std::vector<cpu::Job>& jobs);
  void loop();
  void end_step();   // the last step's `done` events reset, its lists ended

  uint32_t most() const { return kRows * shape_.per_row; }   // distinct experts a layer at most

  HostMode mode_;
  Shape shape_;
  std::vector<cpu::Expert> experts_;   // [layer]
  uint32_t inter_ = 0;                 // the inner width of the experts the costs are of
  std::vector<uint32_t> ids_;     // collect(): a layer's distinct experts ...
  std::vector<uint8_t> in_host_;  // ... and which of them lie in its mirror
  std::vector<Card> cards_;
  std::unique_ptr<l0::Mem> dec_;                // host: u32 [kRows + 1][most() + 1]
  std::shared_ptr<cpu::Pool> pool_;
  std::shared_ptr<std::mutex> pool_mu_;          // held around each batch on pool_ (the routes sharing it)
  unsigned cores_ = 0;
  // The kernel's instruction set: AVX-512 where the CPU has it, unless B70_CPU_EXPERTS_AVX2=1 (same bits by design).
  bool avx2_forced_ = false;
  cpu::Isa isa_ = cpu::Isa::Avx2;
  size_t gate_up_ = 0, down_ = 0;   // the bytes of an expert's two blocks in host memory
  uint32_t share_ = 1;   // the cards that hand off the same layer at once: the startup measurement's batch
  // Costs in microseconds: an expert on the CPU at M rows, one over the link, a hand-off at M rows. One of another width takes
  // the CPU and the link longer alike, so the split of a layer's misses is made for one width.
  std::array<double, kRows + 1> cpu_us_{}, hand_us_{};
  std::array<double, kRows + 1> startup_cpu_us_{};   // cpu_us_ as measure() left it
  double pcie_us_ = 0.0;
  // The host thread's observations (written before it signals `done`; read between steps).
  std::array<double, kRows + 1> obs_cpu_{};
  std::array<uint32_t, kRows + 1> obs_n_{};
  std::array<bool, kRows + 1> on_{};
  bool missing_ = true;
  std::atomic<uint32_t> poll_m_{0};             // the M whose events the host thread polls (0: none)
  std::atomic<uint32_t> pending_{0};            // hand-offs of the running step not yet served
  std::atomic<uint32_t> signalling_{0};         // not 0: the host thread is at its signals
  uint32_t handed_ = 0;                         // the M of the last step with hand-offs, its events not reset yet (0: none)
  std::atomic<uint64_t> wake_{0};
  std::atomic<bool> quit_{false};
  std::thread th_;
};

// Before a list of `rows` rows runs whose host side is `host` (null: none), of so many `variants`, the second half of which hand off:
// the first card's call readies the host. Returns what the list's variant rises by for this step.
inline uint32_t hands_off(Host* host, uint32_t rank, uint32_t rows, uint32_t variants) {
  if (host == nullptr) return 0;
  if (rank == 0) host->before_step(rows);
  return host->on(rows) ? variants / 2 : 0;
}

}  // namespace mqb::experts
