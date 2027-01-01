#pragma once
// Qwen4-35B-A3B's and Qwen3.8-Flash-Next's prompt units (mqb/prefill/units.h) on one card: a chunk's rows through the
// layers, recorded by the model's walk (model/qwen4/prompt.h, Q4ChunkWalk) a part at a time. One card: a
// chunk is one unit. Several: a unit is a layer's mixer or its MoE block, whole, or in parts where the cards split its
// rows or cross the cut of a rotated layer; the parts are the same for every chunk of a walk.
//
// The state at a snapshot point is copied into an image in host memory layer by layer, behind the part that ends there
// and before the rows behind it: no card waits.
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "l0/memory.h"
#include "model/model_family.h"
#include "model/qwen4/card.h"
#include "model/qwen4/prompt.h"
#include "model/qwen_vision/chunk_rows.h"
#include "mqb/prefill/call_memory.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/int8.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/state_images.h"
#include "mqb/prefill/units.h"

namespace model::qwen4 {

using mqb::prefill::state_images;   // of a call's snapshot points (Copy::images)
mqb::prefill::Room room_of(const Model& m, uint32_t prompt_rows);
// The staging of a drafter's rows, on every card: under the row split each taps its own and sends them to the first.
mqb::speculation::TappedPrompts::Facts prompt_taps(const Model& m, uint32_t prompt_rows);
// The card memory the units take beside the prompt scratch and the crossings.
size_t extra_bytes(const Model& m, uint32_t prompt_rows);

class Units final : public mqb::prefill::PromptUnits {
 public:
  Units(Card& card, const FamilyCard::PromptLists& lists);
  ~Units() override;

  mqb::prefill::Room room(mqb::prefill::Pass pass) const override;
  Crossings crossings() const override;
  void* buffer(uint32_t lane, uint32_t buffer) const override;

  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  mqb::prefill::HostSource* host_rows() override;
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& chunk) const override;
  uint32_t copies_ahead(const mqb::prefill::Plan& plan, uint32_t walk) const override;
  void together(std::span<const mqb::prefill::Chunk> chunks) override { together_ = chunks; }
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  bool tails(const mqb::prefill::Plan& plan, uint32_t walk) const override;
  void tail(const mqb::prefill::Chunk& chunk, At& at) override;
  Staged staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const override;
  Image image(const mqb::prefill::Chunk& chunk) const override { return images_.image(chunk); }   // every card's part of it
  void walked(const mqb::prefill::Plan& plan, uint32_t walk, uint32_t ran) override;
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override;
  void dropped() override;
  void head(uint32_t request) override;

  // The image of request `r`'s state at `pos`, or null: the request stands there.
  const uint8_t* image_of(uint32_t r, uint32_t pos) const { return images_.of(r, pos); }
  size_t bytes() const;
  bool int8_mixers() const { return int8_ != nullptr; }   // the int8 pass's state of the four mixer linears is here

 private:
  // What the chunks have beside the scratch, a lane's rows of a buffer behind the other's (PfDevSizes).
  struct Beside {
    std::unique_ptr<l0::Mem> fold, yf, H1, inj1, lists1, packed, x1, route_rows, ple_ring, rot_box, mtp_part, mtp_q16, mtp_R;
  };
  static_assert(mqb::blocks::gpu_state::buffers_problem<l0::Mem, Beside, PfDevSizes>().empty(),
                mqb::blocks::gpu_state::buffers_problem<l0::Mem, Beside, PfDevSizes>());
  // A chunk in flight, which its walk points into until the lane's next chunk.
  struct Lane {
    Q4Lane own;
    std::optional<mqb::experts::View> ring;   // the experts copied to the card ahead of its layers
    std::vector<Q4PfRun> runs;
    std::vector<ChunkUnit> units;   // several cards
    std::optional<Q4ChunkWalk> walk;
  };
  // A copy of a snapshot: behind the part's rows of `layer` (`ngram`: of the n-gram layer's state; the layers' count:
  // the MTP head's). `ring`: the n-gram convolution's, which the card that computed the part's last row holds.
  struct StateCopy {
    uint32_t layer;
    bool ngram, ring;
    const uint8_t* dev;
    size_t at, bytes;
  };
  struct Head {
    uint32_t end = 0;        // the position behind the prompt
    bool int8_sums = false;  // the form its last chunk's sums crossed in
  };

  uint32_t index(const mqb::prefill::Chunk& c) const { return plan_->walks[c.walk].chunk0 + c.index; }
  uint32_t part0(const mqb::prefill::Chunk& c) const { return uint32_t(c.parts.data() - plan_->parts.data()); }
  ChunkShape shape(const mqb::prefill::Chunk& chunk) const;
  void open(const mqb::prefill::Chunk& c);
  void bind_lane(uint32_t lane);
  std::vector<StateCopy> copies_of(uint32_t request, uint32_t pos);
  void lend();

  Card& card_;
  const uint32_t cards_, rank_, lanes_, rows_;
  const bool overlap_, rotation_parts_;
  mqb::prefill::Context cx_;
  mqb::prefill::KernelCache kc_;
  Qwen4ExpPrefillScratch s_;
  std::unique_ptr<mqb::prefill::Int8State> int8_;
  Beside beside_;
  mqb::speculation::TappedPrompts taps_;                  // the rows a drafter reads
  std::optional<l0::Mem> positions_;                      // [lane] of a chunk's rotary positions
  l0::Mem last_;                                          // the prompts' last rows, a place a request
  std::vector<Lane> lane_;

  // the call
  const mqb::prefill::Plan* plan_ = nullptr;
  std::span<const mqb::prefill::Run> runs_;
  Q4PromptCard walks_;   // what every walk of the call is recorded with
  std::optional<std::span<const mqb::prefill::Chunk>> together_{};   // together()'s, for the unit recorded next
  mqb::prefill::HostStage words_;            // each chunk's Controls
  std::vector<std::unique_ptr<qwen_vision::RowStage>> pictures_;   // [2 x lanes] a chunk's rotary positions
  mqb::prefill::StateImages images_;
  std::vector<std::vector<StateCopy>> copies_;   // [the images' points]
  mqb::prefill::Ends<Head> heads_;
};

}  // namespace model::qwen4
