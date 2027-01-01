#pragma once
// The routed experts of the small test family (small_family.h): layers of sixteen, two a row and one more that takes every
// row, over a row's embedding. The even ones lie on the card, the odd ones in host memory, and every kernel reads them
// through the table of their addresses. On several cards each holds a part of every expert's inner width, or, asked to, some
// layers lie whole, on each card in turn, and the rest stays cut. A card's part of a row's sum goes into the words that cross
// for the attention; one that has nothing of a layer adds nothing.
//
// They go through the shared part (mqb/experts/routed.h) and its layer (mqb/blocks/expert_layer.h) with a form of their own, so
// what both do is checked by the model's words: a row by itself, a list of rows and a plan for many rows, the CPU's part of those in
// host memory (mqb/experts/host.h), a prompt chunk sorted by expert, its experts read ahead (mqb/experts/ahead.h). While
// nobody uses them, a prompt chunk's buffer or a segment of the K/V pool holds experts of host memory
// (mqb/experts/lend.h): a chunk writes over its buffer, and the segment is unmapped when the pool borrows it.
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/virtual_memory.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/experts/experts.h"
#include "mqb/experts/host.h"
#include "mqb/experts/part.h"
#include "mqb/experts/routed.h"
#include "mqb/experts/tier.h"
#include "mqb/mnemosyne/kv_elastic.h"
#include "mqb/prefill/units.h"

namespace small {

class SmallExperts {
 public:
  // `rows`: of a step's list at most, `prompt_rows`: of a prompt chunk. `pool`: a segment of the pool holds experts, else a
  // chunk's buffers do. `whole`: some layers lie whole on a card.
  SmallExperts(l0::Context& ctx, l0::Module& module, uint32_t cards, uint32_t rank, uint32_t rows, uint32_t prompt_rows, bool pool,
               bool whole = false);

  uint8_t* x() const { return x_.as<uint8_t>(); }   // the rows' embeddings, a word a row: the caller's launch fills them
  // The experts of `rows` rows into `sums`, a word a row, added to what stands there. `several`: rows of several requests.
  // `host`: the CPU computes those in host memory; null: the card reads them there. `boxes`: a landing a layer in which two cards
  // leave each other their sums, so that each has the whole of them (for lists with a plan); none: `sums` are the card's part.
  void step(l0::CmdList& into, uint32_t rows, bool several, const mqb::experts::Host* host, void* sums,
            std::span<const model::CardSeat::Landing> boxes = {});
  // The same for a chunk of the prompt call the loans() were told of, those in host memory copied to the card first where
  // they say so, on several cards a part of them on the copy list that `at` records the crossings on.
  // Of several chunks in one call: their rows side by side, `sums` by chunk.
  void chunk(l0::CmdList& into, std::span<const mqb::prefill::Chunk> chunks, const std::function<void*(const mqb::prefill::Chunk&)>& sums,
             mqb::prefill::PromptUnits::At& at);
  // The pool has pages of the model's (`borrowed`), or none any more.
  void pool(bool borrowed);
  // The first loans, once the CPU's side has read where the experts lie at home.
  void lend();
  mqb::experts::Experts& loans() const { return *experts_; }
  // Called with the rows of the addresses' table whenever they changed.
  void on_change(std::function<void(const std::vector<uint64_t>&)> f) { changed_ = std::move(f); }

  const mqb::experts::Routed& routed() const { return routed_; }
  const mqb::experts::Part& part() const { return routed_.part(); }
  const mqb::experts::cpu::Expert& on_cpu(uint32_t layer) const;

 private:
  struct Layer {   // its blocks; none where the layer lies on another card
    std::unique_ptr<l0::Mem> card, host, shared, word;
  };
  l0::Module& module_;
  mqb::experts::Routed routed_;
  const uint32_t inter_;   // the widest layer's part of an expert
  std::vector<Layer> layers_;
  mqb::experts::Tier tier_;
  std::function<void(const std::vector<uint64_t>&)> changed_;
  l0::Mem x_, route_, plan_, inner_, parts_;
  l0::Mem counts_, header_, tiles_, order_, pairs_, items_, gathered_, out_;   // a chunk's
  std::unique_ptr<l0::ZeVm> vm_;
  std::unique_ptr<l0::Mem> pages_;                      // the pool's place for the segment
  std::unique_ptr<mqb::mnemosyne::ElasticKv> segment_;   // null: a chunk's buffers hold the experts
  std::unique_ptr<mqb::experts::Experts> experts_;
};

// What the model says of its experts on `cards` cards; `pool`: a segment of the pool holds some, else a chunk's buffers do;
// `whole`: two layers of three lie whole, each on the next card.
mqb::experts::Facts routed_of(bool pool, uint32_t cards = 1, bool whole = false);
void expert_kernels();   // gives the stand-in driver theirs

}  // namespace small
