#pragma once
// What a model brings to the prompt pass: card r's commands for a chunk's rows, unit by unit. One object a card of a
// copy, made by the model's plug-in. XMXCaesar holds the cut, the walk, the order between chunks, the snapshot points,
// the stop and the failure, and asks nothing else of a model.
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/order.h"

namespace mqb::prefill {

class HostSource;

class PromptUnits {
 public:
  virtual ~PromptUnits() = default;
  using At = fiber::UbersMeerFiber::Exchange::At;

  // What this card's prompt scratch holds at a pass (cut.h); every card of a copy the same.
  virtual Room room(Pass pass) const = 0;

  // The crossings of a chunk between the cards, for the exchange's shape: its points and the model's kinds; and
  // where a lane's buffer of the crossings' pieces lies on this card.
  struct Crossings {
    uint32_t points = 1, groups = 1;
  };
  virtual Crossings crossings() const { return {}; }
  virtual void* buffer(uint32_t lane, uint32_t buffer) const {
    (void)lane;
    (void)buffer;
    return nullptr;
  }

  // The host half before the call's first walk, the card's lists idle: every part's positions staged (its ids and the rows
  // of files are there: Chunk::ids, Chunk::files), each run's state named, what the scratch lent between prompts taken back for the plan's rows. The plan and the runs stay as they are until end() or dropped(), and so does whatever it
  // allocates or records for the call.
  virtual void begin(const Plan& plan, std::span<const Run> runs) = 0;

  // The kinds of products the calls from now on multiply in int8, in place of the settings' choice (prompt.int8_products). Told
  // between two calls of an int8 pass; only kinds change that the plug-in has both ways (Plug::both_ways).
  virtual void int8_kinds(model::Forms<model::ProductKind> kinds) { (void)kinds; }

  // The rows of a prompt that the host brings while the cards read it (host_rows.h); null: the model reads none. Asked once,
  // of the first card. A part then says where its rows will lie (Part::brought), and the unit that reads them waits for them
  // (arrive).
  virtual HostSource* host_rows() { return nullptr; }

  // What is true of the chunk's units, the same on every card (order.h): asked before begin(), once a value of
  // Chunk::cuts. From them XMXCaesar finds the order of the chunks in flight, and how far they are cut. One card
  // may have a chunk as one unit, where its launches take what a crossing would part. Where a card computes one alone, asked too for chunks of no call (cut.h, typical()), which have rows, a split
  // and parts of a position and rows, and nothing else.
  virtual std::vector<Unit> units(const Chunk& chunk) const {
    (void)chunk;
    return {Unit{}};
  }

  // Where this card copies experts ahead of the chunks of walk `walk` (Unit::ahead): into how many places, each a layer's; 0:
  // it copies none. Asked of every card, before begin(). The one with the fewest places binds the order of all, which is the same
  // on every card.
  virtual uint32_t copies_ahead(const Plan& plan, uint32_t walk) const {
    (void)plan;
    (void)walk;
    return 0;
  }

  // This card's commands of the chunk's unit `unit` of units(), appended to its prompt list, behind its units before and
  // whatever other chunks' units the order puts between. A unit ends where rows cross (at.send), where the chunk ends, or
  // at a cut. False: it was the chunk's last. The model records here whatever lies inside the chunk: the rows
  // of files over the embedding (files_over), a snapshot image behind the layer whose state a later part or chunk rewrites (Part::snap),
  // the taps of Part::tap0 on into the staging, the hidden rows a head reads.
  virtual bool unit(const Chunk& chunk, uint32_t unit, At& at) = 0;

  // Told in front of unit(), of a unit that states Unit::together and in a walk whose order has such calls (Order::takes): the
  // chunks whose rows its launches take, all of the walk, whose units before this one are recorded; what crossed of the
  // others is waited for through At::of. None: a unit before took the chunk's rows, and only what stands behind
  // the launches is recorded, such as its crossing.
  virtual void together(std::span<const Chunk> chunks) {
    (void)chunks;
    throw std::logic_error("prompt units: a call of several chunks' rows, and the model has none");
  }

  // Whether the chunks of walk `walk` have tails (every card the same).
  virtual bool tails(const Plan& plan, uint32_t walk) const {
    (void)plan;
    (void)walk;
    return false;
  }
  // A chunk's last commands, recorded behind every chunk's units in a walk whose chunks stand apart: what reads rows
  // the other chunks' last units still hold (a head with K/V of its own over every row).
  virtual void tail(const Chunk& chunk, At& at) {
    (void)chunk;
    (void)at;
  }

  // Where a part's staged taps lie once its chunk's units are recorded: the rows of Part::tap0 on, and scratch of
  // the chunk that nothing reads any more, for the drafter's launches. XMXCaesar hands them to the copy
  // (Copy::record_taps) behind the chunk's last unit, or behind its tail.
  struct Staged {
    const void* rows = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
  };
  virtual Staged staged(const Chunk& chunk, const Part& part) const {
    (void)chunk;
    (void)part;
    return {};
  }

  // The memory of a request's state this chunk writes over on this card, which a save of an earlier snapshot point
  // may still read: the image of a chunk with a point, or the rows a save reads in place. Before the chunk's first
  // unit is recorded XMXCaesar has the copy wait for such a save (Copy::image_free). None: null.
  struct Image {
    void* base = nullptr;
    size_t bytes = 0;
  };
  virtual Image image(const Chunk& chunk) const {
    (void)chunk;
    return {};
  }

  // The host's work once a walk's lists have ended, `ran` of its chunks: what the next walk's commands are made of
  // (rows read back, a part computed on the host). Not called for a failed walk.
  virtual void walked(const Plan& plan, uint32_t walk, uint32_t ran) {
    (void)plan;
    (void)walk;
    (void)ran;
  }

  // The host half after the last walk: `rows[k]` of run k were read; where each request stands. Commands it appends
  // to the prompt list are waited for before the call returns.
  virtual void end(const Plan& plan, std::span<const uint32_t> rows) = 0;
  // The call failed: what begin() staged is let go, the card's lists idle. Also on the card whose begin() threw, at
  // whatever line. The caller resets the requests, unless the first card refused the call.
  virtual void dropped() {}

  // The head of a request whose prompt ended in the last call: this card's commands on its prompt list. The prompt's last
  // row may be of any chunk of the call, and the chunks behind it have used the lanes since: the model keeps the row by
  // request. Its logits lie where a step's row 0 lies, its candidates where a step's lie.
  virtual void head(uint32_t request) = 0;

  // The rows a run hands back (Run::reads), where Room::reads: this card's commands on its prompt list behind the
  // units of the chunk that holds the run, and where the rows lie in host memory once the list has ended, until the
  // next call: laid out as RunRead's, the runs of a call apart from each other. The hidden rows are whole on every
  // card and card 0's are taken: another card may leave them out. A card that holds a share of the head names its
  // ids [first, first + ids): of each logits row it writes those columns that are its own, and each value asked is
  // taken from the card that holds its id.
  struct ReadOut {
    const uint16_t *hidden = nullptr, *logits = nullptr, *prefix = nullptr;
    uint32_t first = 0, ids = UINT32_MAX;
  };
  virtual ReadOut read(const Chunk& chunk, const Part& part, const Reads& reads) {
    (void)chunk, (void)part, (void)reads;
    return {};
  }
};

}  // namespace mqb::prefill
