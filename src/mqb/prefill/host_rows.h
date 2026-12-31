#pragma once
// Rows of a prompt that the host brings while the cards read it: a table's rows out of a drive. The model names a part's
// rows and reads them (HostSource); when they are read, where they lie, what waits for them and when an error of theirs is
// thrown is decided here, the same for every model.
//
// The chunks take their memory in turn, as many as are in flight and as many again read ahead of them. Every part has an
// event the host signals once its rows are there or its read has failed, so no list waits for ever; the launch that reads
// them waits for it on the device (arrive). A chunk's errors are thrown before a snapshot point of it is stored and before
// the next walk begins. One a copy; every card reads the same memory.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "mqb/prefill/call.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/cut.h"

namespace mqb::prefill {

// What a model whose prompt reads such rows says of them (PromptUnits::host_rows).
class HostSource {
 public:
  virtual ~HostSource() = default;
  // Host memory of one position's rows.
  virtual size_t row_bytes() const = 0;
  // The positions [pos, pos + rows) of `request`, whose ids of this call are `ids`, the first at position `base`: their
  // rows into `to`, one position behind the other. `there` is called once, on any thread, when they lie there or cannot
  // come. Returns at once, with the read's number of this call; `ids` and `to` stay until over().
  virtual size_t start(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows, uint8_t* to,
                       std::function<void()> there) = 0;
  // Lists that wait for read `n` are submitted next: a read that would keep a card waiting too long is waited for here.
  virtual void hand(size_t n) = 0;
  // Until read `n` has ended; throws the error it ended with.
  virtual void wait(size_t n) = 0;
  // The call is over: every read of it has ended when this returns, errors dropped.
  virtual void over() noexcept = 0;
  // The rows of [pos, pos + rows) into the source's cache, for a later start(); `ids` as there, for this call alone.
  virtual void warm(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows) = 0;
  // `rows` ids of the request were read: what names the rows behind them.
  virtual void read(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t rows) = 0;
  // The positions whose rows its cache holds; and those of [from, from + rows) of a prompt that waits for its turn, into
  // it beside everything else: letting go the return ends what has not begun. Any thread, also while a call runs.
  virtual size_t cached() const = 0;
  virtual std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from, uint32_t rows) = 0;
};

class HostRows {
 public:
  // `rows`: a chunk's most; `requests`: the copy's.
  HostRows(std::span<l0::Context* const> cards, HostSource& source, uint32_t lanes, uint32_t rows, uint32_t requests);

  // A call, no list of the copy's prompts running: each part is told where its rows will lie (Part::brought). Plan and runs
  // stay until end() or drop().
  void begin(Plan& plan, std::span<const Run> runs);
  // Before the chunk's first commands: its reads under way, and those of the chunks whose memory is free.
  void chunk(const Chunk& chunk);
  // The chunk is recorded on every card. Behind the call's last one the ids the next call reads are warmed.
  void recorded(const Chunk& chunk);
  // The chunk, or the first `chunks` of the plan, have ended on every card: throws the error a read of theirs ended with.
  void landed(const Chunk& chunk) { ended(at(chunk) + 1); }
  void ended(uint32_t chunks);
  // `rows[k]` ids of run k were read; or the call failed.
  void end(std::span<const uint32_t> rows);
  void drop() noexcept;
  // PromptUnits' question of a waiting prompt: no more of it than its request's share of half the cache.
  std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from, uint32_t rows) const;

 private:
  uint32_t at(const Chunk& c) const { return plan_->walks[c.walk].chunk0 + c.index; }
  uint32_t slot(uint32_t chunk) const { return chunk % uint32_t(memory_.size()); }
  std::vector<l0::Context*> cards_;
  HostSource& source_;
  const uint32_t lanes_, rows_, requests_;
  std::vector<std::unique_ptr<l0::Mem>> memory_;   // [2 x lanes], made at the first call
  std::unique_ptr<l0::SyncEventPool> there_;       // [2 x lanes][parts_]
  uint32_t parts_ = 0;                             // the most parts of a chunk so far
  const Plan* plan_ = nullptr;
  std::span<const Run> runs_;
  std::vector<uint32_t> base_;                     // each run's first position of the call
  std::vector<std::vector<size_t>> reads_;         // [chunk][part]: the reads started, in the order of the plan
  uint32_t checked_ = 0;                           // the chunks before it ended without an error
};

// Everything appended behind this waits until the part's rows are there.
inline void arrive(Context& cx, const Brought& b) {
  if (b.there) cx.wait_event(static_cast<ze_event_handle_t>(b.there));
}
inline void arrive(l0::CmdList& list, const Brought& b) {
  if (b.there) list.wait_event(static_cast<ze_event_handle_t>(b.there));
}

}  // namespace mqb::prefill
