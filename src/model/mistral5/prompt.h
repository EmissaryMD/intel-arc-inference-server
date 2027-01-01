#pragma once
// Mistral 5's layers as prompt units (mqb/prefill/units.h), for card r of N: a chunk's rows of one or several requests, block
// after block in up to three units, each of which ends where rows cross between the cards:
//   Mixer     the update before written into the streams, the mixer's read and the experts'; the mixer: its part crosses
//   Experts   the router, the rows sorted by expert, the two products: this card's part of the rows' sums crosses
//   Feed      the mixer's update written, the feed-forward's read; the shared expert or the dense layer, and the projection
//             behind the experts' sums: their part crosses
//   End       the last update written, the final read; the rows the heads and the drafting layer read
// Parts cross as bf16 rows. The matrices, int4 ones too, are unpacked to bf16 a slab at a time, but for the few narrow ones.
//
// The state at a snapshot point is copied into an image in host memory block by block, behind the part that ends there and
// in front of the rows behind it: no card waits.
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "model/mistral5/chunk_units.h"
#include "model/mistral5/share.h"
#include "mqb/experts/experts.h"
#include "mqb/prefill/call_memory.h"
#include "mqb/prefill/state_images.h"
#include "mqb/prefill/units.h"

namespace model::mistral5 {

using mqb::prefill::state_images;   // of a call's snapshot points, one memory for the cards of a copy

// A chunk in flight has a lane of these.
struct LaneSizes {
  [[=gs::scratch]] size_t ids = 0, words = 0, tables = 0;   // what the host stages of a chunk
  [[=gs::scratch]] size_t streams = 0;
  [[=gs::scratch]] size_t experts_in = 0;                   // bf16 [rows][hidden]: between the units of a block
  [[=gs::scratch]] size_t update = 0, update_peer = 0;      // the parts of an update; the other card's, two in turn
  [[=gs::scratch]] size_t latent = 0, latent_peer = 0;      // ... of the experts' sums
};
struct LaneBuffers {
  std::unique_ptr<l0::Mem> ids, words, tables, streams, experts_in, update, update_peer, latent, latent_peer;
};
static_assert(gs::sizes_problem<LaneSizes, NoTensor>().empty(), gs::sizes_problem<LaneSizes, NoTensor>());
static_assert(gs::buffers_problem<l0::Mem, LaneBuffers, LaneSizes>().empty(), gs::buffers_problem<l0::Mem, LaneBuffers, LaneSizes>());

class Prompt final : public mqb::prefill::PromptUnits {
 public:
  // `best`: where a step's best ids lie, on the card and the host's copy, which a prompt's head writes too.
  Prompt(Share& c, mqb::prefill::StateImages::Memory& images, mqb::experts::Experts* experts, l0::CmdList& list, void* best,
         void* best_host);
  ~Prompt() override;

  // The card memory of the units over chunks of `s.prompt_rows` rows.
  static size_t bytes(const Dims& s);
  static mqb::prefill::Room room_of(const Dims& s);
  // The staging of a block drafter's rows.
  static mqb::speculation::TappedPrompts::Facts taps_of(const Dims& s);
  // The scratch no request holds between prompts, which experts may be lent.
  std::vector<mqb::experts::Lend::Region> idle() const;

  mqb::prefill::Room room(mqb::prefill::Pass) const override { return room_of(c_.s); }
  Crossings crossings() const override { return {uint32_t(units_.size()), 1}; }
  void* buffer(uint32_t lane, uint32_t buffer) const override;
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& chunk) const override;
  uint32_t copies_ahead(const mqb::prefill::Plan& plan, uint32_t walk) const override;
  void together(std::span<const mqb::prefill::Chunk> chunks) override { together_ = chunks; }
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  Staged staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const override;
  Image image(const mqb::prefill::Chunk& chunk) const override { return images_.image(chunk); }
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override;
  void dropped() override;
  void head(uint32_t request) override;

  // The image of request `r`'s state at `pos`, or null: the request stands there.
  uint8_t* image_of(uint32_t r, uint32_t pos) const { return images_.of(r, pos); }

 private:
  // What begin() staged of a chunk: its words' places in the lane's `tables`, all counted in bytes.
  struct Laid {
    size_t words = 0, tables = 0, table_bytes = 0;   // in the host's staging
    // the runs' parts in turn: the first part of every run, then the second ones; a snapshot point ends a part
    struct Wave {
      size_t runs = 0, spans = 0;   // `spans`: each run's part of `blocks`
      uint32_t n = 0;
    };
    std::vector<Wave> waves{};
    size_t blocks = 0;               // the runs' rows by the settings' prompt.delta_blocks, every wave's
    uint32_t blocks_n = 0;
    // the attention's turns: {first row, rows}, their groups of rows
    struct Turn {
      size_t groups = 0;
      uint32_t row0 = 0, rows = 0, n = 0;
    };
    std::vector<Turn> turns{};
    size_t behind = 0, hidden = 0;   // the drafting layer's words, their hidden rows' numbers
    size_t held = 0, start = 0;      // rows copied at a chunk's end and start: {from, to}
    uint32_t held_n = 0, start_n = 0;
    uint32_t stride = 0;             // the scores'
    uint32_t tops_rows = UINT32_MAX;   // a turn of so many rows chooses by the largest of each eight scores, which lie behind them
  };
  struct Lane {
    LaneBuffers b;
    std::optional<mqb::experts::Reader> ahead;
    At* at = nullptr;   // the unit's, while it is recorded
  };
  struct Walk;   // one unit's launches

  mqb::blocks::TokenAttention::Memory scores() const;   // for a turn's: what a sparse attention leaves of the room, or the step's
  uint32_t index(const mqb::prefill::Chunk& c) const { return plan_->walks[c.walk].chunk0 + c.index; }
  Lane& lane_of(const mqb::prefill::Chunk& c) { return lanes_[c.lane]; }

  Share& c_;
  mqb::experts::Experts* experts_;
  l0::CmdList& list_;
  void *best_, *best_host_;
  const std::vector<ChunkUnit> units_;
  const std::vector<mqb::speculation::CardRows> state_;
  mqb::prefill::StateImages images_;
  std::vector<Lane> lanes_;
  std::unique_ptr<l0::Mem> room_;        // what a unit uses within itself, laid out by its kind
  mqb::speculation::TappedPrompts taps_;
  std::unique_ptr<l0::Mem> last_rows_;   // bf16 [requests][hidden]: what a request's head reads

  const mqb::prefill::Plan* plan_ = nullptr;
  mqb::prefill::HostStage words_, tables_;
  std::vector<Laid> staged_;
  std::optional<std::span<const mqb::prefill::Chunk>> together_{};   // together()'s, for the unit recorded next
};

}  // namespace model::mistral5
