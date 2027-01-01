#pragma once
// How a prompt call is cut: its rows into chunks, a chunk into the parts of its requests, the chunks into walks of the
// exchange between the cards. Host arithmetic over the model's values; one rule for every model and number of cards.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "model/settings.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/prefill/call.h"
#include "mqb/prefill/order.h"

namespace mqb::prefill {

// The model's values of the cut for one number of cards and one pass: `prompt.cut.<cards>` of its settings file
// (src/model/<model>/config.jsonc), each with its source; `lanes` is `prompt.exchange.<cards>`'s.
struct Cut {
  // How a prompt's walks are cut, by the rows it had to read when its reading began (Run::to_read): the last entry whose
  // `from` is at most that.
  struct Rows {
    uint32_t from = 0;
    uint32_t rows = UINT32_MAX;   // a chunk's most rows, never more than the card's scratch holds (Room::rows)
    // A walk of at least `even_least` rows is spread evenly over `even_over` chunks (0: the lanes) on a multiple of `even`,
    // the first chunk never shorter than the next, so that what one chunk sends crosses beside the other's work (`even` 0:
    // chunks are filled in order). `from` goes by the prompt, `even_least` by the walk: a long prompt's last walk may be a
    // short one.
    uint32_t even = 0, even_over = 0, even_least = 0;
    uint32_t together = 0;     // a call takes the rows of all chunks of a walk that begins below this position (Unit::together, Room::together)
  };
  std::vector<Rows> rows{};  // none: chunks as wide as the scratch, filled in order
  uint32_t slack = 0;        // a prompt's last chunk may be so many rows wider, where the scratch holds them
  uint32_t lanes = 1;        // the chunks in flight
  // The chunks of a walk. Joined: any number, each taking its lane as the one before leaves it, the next one's first
  // layers beside this one's last. Apart: as many as lanes, and every card ends behind them before the next walk.
  bool joined = false;
  // A run that goes on in the next chunk is cut on a multiple of it, counted from its first row in this chunk: a chunk
  // counts its sub-chunks from its own first id. `by_position`: counted from the prompt's position 0, for a model that
  // takes rows together by their positions.
  uint32_t multiple = 1;
  bool by_position = false;
  // A run whose cut (Part::cut_from .. cut_end) has at most so many rows is never cut inside a walk, it goes whole to
  // the next chunk: its rows round by their number. 0: any run may be cut.
  uint32_t whole = 0;
  uint32_t runs = 1;         // the most runs a call
  // The rows of a walk of chunks apart that may follow snapshot points kept in an image (Room::image), each run's
  // counted from its first such point to its end in the call: what a drafter's staged rows and its rows kept aside are
  // sized by. A point with more rows behind it than are left of these ends the walk. UINT32_MAX: any number.
  uint32_t image_back = UINT32_MAX;
  // The settings' prompt.state_images: how many images wait, beside one a request where `image_a_request`; 0: any number.
  uint32_t images = 0;
  bool image_a_request = false;
  uint32_t least = 0;        // Facts::least_rows
  // Facts'. `stride` 0: the rows a call has in flight, in whole blocks, so that no call ends short of them at a point.
  uint32_t block = 0, grid = 1, stride = 0, tail = 0, margin = 0;
};
// The chunks in flight at once, each with a lane of buffers: `prompt.exchange.<cards>`'s, one on one card.
constexpr uint32_t lanes_of(const model::Settings& settings, uint32_t cards) {
  return cards > 1 ? settings.prompt.exchange.at(cards).lanes : 1;
}
// The most rows of a chunk that the bf16 pass multiplies with the int4 weights as they lie: `prompt.direct_rows.<cards>`'s,
// 0 where a model has none.
constexpr uint32_t direct_rows(const model::Settings& settings, uint32_t cards) {
  return settings.prompt.direct_rows ? settings.prompt.direct_rows->at(cards).rows : 0;
}
// A model's cut on `cards` cards at a pass, from its settings: `prompt.cut` and `prompt.exchange` (one card: one chunk
// in flight). `deterministic`: a row's bits are the same in any chunk (--deterministic).
Cut cut_of(const model::Settings& settings, uint32_t cards, Pass pass, bool deterministic);

// What a card's prompt scratch holds at a pass: the model's units answer it (PromptUnits::room).
struct Room {
  uint32_t rows = 0;      // a chunk's most rows
  uint32_t requests = 1;  // the requests whose rows one chunk holds side by side
  // The card copies a request's state at a snapshot point into an image while later rows run (for the points
  // Cut::image_back allows). False: the state is read from where it lives, so the cards end at the point before the
  // call goes on.
  bool image = false;
  // The image is the state behind a chunk's rows of a run: a part that ends at a snapshot point is its run's last in
  // the chunk, unless at most so many rows of the run's rows of the call follow it. 0: always the last; UINT32_MAX:
  // any rows may follow.
  uint32_t image_tail = UINT32_MAX;
  // The images that wait for Call::stored at once. Joined chunks: at least the lanes, and a chunk holds images / lanes
  // snapshot points; chunks apart: a walk holds so many.
  uint32_t images = UINT32_MAX;
  // The rows of a call that takes several chunks' (Unit::together) stand chunk behind chunk, each from a multiple of
  // `together_from`. Its launches may write whole tiles of `together_tile` rows, and it has memory for `together` rows; 0: the
  // model has no such calls.
  uint32_t together = 0, together_from = 1, together_tile = 1;
  // The units take rows in sets (Run::sets), and give rows back to the host (Run::reads, PromptUnits::read).
  bool sets = false, reads = false;
  // The bytes of a value of its embedded rows, which the rows of files are copied over (inputs.h): bf16's or fp32's.
  uint32_t file_value_bytes = 2;
  // The most parts a chunk is cut into: a request's rows each, and one more behind each snapshot point.
  constexpr uint32_t parts() const { return requests + images; }
  bool operator==(const Room&) const = default;
};
// The room of a model whose state is copied at a snapshot point: a chunk of `rows` rows of up to `requests` requests, and the images
// its cut has. The model adds what else is true of its units.
Room room_for(const Cut& cut, uint32_t rows, uint32_t requests);

// The snapshot points of a call that wait at once for their saves to start (Call::stored), and the most rows that are
// written behind them before that, the points' together, a row that follows several of its run counted once: for whoever keeps a state of its own beside the model's. Joined chunks: a
// chunk with a point has ended, and its saves have started, before a later chunk's rows go into such a state; so only
// those of the point's own chunk come behind it. Chunks apart: the saves start behind the walk.
struct Waiting {
  uint32_t points = 0, rows = 0;
};
Waiting waiting(const Cut& cut, const Room& room);

// What the host brings of a part while the cards read it (mqb/prefill/host_rows.h): where its rows will lie, and the event of
// their arrival; null where the model reads none.
struct Brought {
  const void* rows = nullptr;
  void* there = nullptr;
};

// Rows of files inside a chunk, which stand in place of the embedding's: rows [row, row + rows) of it, in host memory.
struct FileRows {
  uint32_t row = 0, rows = 0;
  const void* values = nullptr;
};

// Rows of one run inside a chunk: [pos, pos + rows) of request `request` at the chunk's row `row0`.
struct Part {
  uint32_t run = 0, request = 0;
  uint32_t pos = 0, rows = 0, row0 = 0;
  uint32_t cut_from = 0, cut_end = 0;   // the cut its rows are a part of (Run's, or the run's rows of the call)
  bool first = false;    // the run's first part of the call: the request's state is read as the call found it
  bool snap = false;     // it ends at a snapshot point of its run: the state there is kept for Call::stored
  // ... in an image, while later rows of the walk run. False at a point the walk ends at: the cards are idle when
  // Call::stored reads the state, so it is read where it lives and the model copies nothing.
  bool image = false;
  bool last = false;     // it ends its prompt: row0 + rows - 1 is its head's row
  // A block drafter's taps: the part's rows from `tap0` on (`rows`: none) lie in the drafter's window before the next
  // point at or behind the part's end (its own snapshot point, the run's next one, else its reach). The first of
  // them is row `stage` of a staging that holds the whole call's (a model that stages a lane's rows needs it not).
  uint32_t tap0 = 0, stage = 0;
  Brought brought{};
};

// One chunk: a lane's rows through every layer.
struct Chunk {
  uint32_t walk = 0, index = 0;      // which walk of the call, which chunk of that walk
  uint32_t lane = 0;                 // which of the lanes of buffers it has, of lanes_of()
  uint32_t of = 1;                   // the walk's chunks
  uint32_t rows = 0;
  std::span<const Part> parts{};     // one run's rows, or several runs' side by side, in the order of rows
  // The rows each card computes of the linears cut by rows between the cards: the model's `prompt.row_split.<cards>`
  // at these rows and this number of chunks. Not split: every card every row. Every chunk is asked by itself,
  // whatever it holds. With several requests the rows a card reads are split.reads(rank, the parts' rows): the rule's
  // rows back stay inside a request, and each request's last rows reach every card.
  fiber::UbersMeerFiber split{};
  bool heads = false;                // a part of it ends a prompt
  bool lands = false;                // the host steps in once it has ended: a part of it ends at a snapshot point
  // Where its units end beside the places rows have to cross at (order.h): every chunk of a walk alike, as the order found
  // it faster. Set before PromptUnits::begin.
  Cuts cuts = Cuts::None;
  // The rows of all the walk's chunks where a launch may take them side by side, each chunk's behind the ones before:
  // Cut::Rows::together, no more chunks than lanes, and Room::together holds them. 0: none does.
  uint32_t together = 0;
  uint32_t widest = 0;               // the most rows a launch of the call takes, by which the scratch is laid out
  // What it reads from the host (inputs.h), set before PromptUnits::begin and before its first unit: host memory every card
  // reads.
  const uint32_t* ids = nullptr;     // [rows]
  std::span<const FileRows> files{};
};

// One walk: chunks [chunk0, chunk0 + chunks) of the plan, in flight together by the cut's lanes. The
// cards have ended when the next one starts.
struct Walk {
  uint32_t chunk0 = 0, chunks = 0;
};

// Its chunks' parts point into its own storage: a plan is moved, never copied.
struct Plan {
  Plan() = default;
  Plan(Plan&&) = default;
  Plan& operator=(Plan&&) = default;
  Pass pass = Pass::L0;
  uint32_t cards = 1, runs = 0;
  uint32_t lanes = 1;                // the chunks of a walk in flight at once, at most
  std::vector<Part> parts{};
  std::vector<Chunk> chunks{};
  std::vector<Walk> walks{};
  uint32_t staged = 0;               // rows of the taps' staging the call fills
  std::vector<uint32_t> tap_from{};  // per run: the first position staged (its first position: none is left out
                                     // before it; its end: none is staged)
};

// Each run's first position of the call.
inline std::vector<uint32_t> starts(const Plan& plan) {
  std::vector<uint32_t> at(plan.runs, 0);
  for (const Part& p : plan.parts)
    if (p.first) at[p.run] = p.pos;
  return at;
}
// A chunk's ids in the order of its rows, each part's from its run's: `to` holds Chunk::rows. `starts`: starts(plan).
inline void chunk_ids(const Chunk& chunk, std::span<const Run> runs, std::span<const uint32_t> starts, uint32_t* to) {
  for (const Part& p : chunk.parts) std::ranges::copy(runs[p.run].ids.subspan(p.pos - starts[p.run], p.rows), to + p.row0);
}

// One run as the plan needs it: where its request stands, its ids' count, its points.
struct RunAt {
  uint32_t request = 0, pos = 0, n = 0, reach = 0;
  uint32_t cut_from = 0, cut_end = 0;
  uint32_t to_read = 0;
  bool last = false;
  std::span<const uint32_t> snaps{};
  bool whole = false;   // it lies in one chunk (Run::whole)
};

struct PlanAsk {
  std::span<const RunAt> runs{};
  Pass pass = Pass::L0;
  uint32_t cards = 1;
  Room room{};
  uint32_t call_rows = 0;      // Call::rows
  uint32_t window = 0;         // a block drafter's window (0: none)
  uint32_t max_len = 0;        // a request's positions
};

// What is wrong with the call; empty where it is taken.
std::string refused(const PlanAsk& ask, const Cut& cut);

// The call's plan. The rule, for any number of runs, lanes and cards:
// - a walk takes the rows that are left, run after run in the caller's order, up to lanes times a chunk's rows (and
//   Call::rows)
// - its rows go to the chunks evenly, or fill them in order (Cut::even); a run that does not fit a chunk is cut on
//   Cut::multiple and goes on in the next, or goes there whole; the runs behind it still fill the chunk
// - a run that is one chunk's (RunAt::whole) is never cut, past the chunk's rows by the cut's rule where it must
// - a chunk's rows of one run are a part, and a part ends at each snapshot point of its run. Where the cards keep no
//   image of the state (Room::image false), the walk ends at the point too
// - joined chunks: the call is one walk of all its chunks; apart: a walk of as many chunks as lanes
// - a block drafter's taps: each run's rows inside the window before its reach and before each snapshot point
// `split`: a chunk's row cut (mqb::fiber::UbersMeerFiber::of over the model's settings) from its rows and the walk's chunks.
Plan plan(const PlanAsk& ask, const Cut& cut,
          const std::function<fiber::UbersMeerFiber(uint32_t rows, uint32_t chunks)>& split);

Facts facts(const Cut& cut, const Room& room);

// A walk's chunks as those of one of a few walks, by which an order is found that holds for all near it: the widest has `rows`
// rows, any other a quarter, a half, three quarters or all of that, whichever is nearest to its share. A chunk is one part,
// whose rows stand about as deep as its own on average: 4,096 positions, or four times that, and so on. An order hangs on how the
// chunks' units compare, so a walk of narrow chunks has the order of a wide one.
struct Typical {
  std::vector<Part> parts{};
  std::vector<Chunk> chunks{};   // their parts lie in `parts`: moved, never copied
  Typical() = default;
  Typical(Typical&&) = default;
  Typical& operator=(Typical&&) = default;
};
Typical typical(std::span<const Chunk> walk, uint32_t rows,
                const std::function<fiber::UbersMeerFiber(uint32_t rows, uint32_t chunks)>& split);

// The rows of request `k` where `requests` share a start's call of `rows`: the first the most, so that a chunk it ends in
// holds the next one's too, also where the rows go to the chunks in even halves.
constexpr uint32_t start_share(uint32_t rows, uint32_t requests, uint32_t k) {
  const uint32_t other = rows / (2 * requests);
  return k == 0 ? rows - (requests - 1) * other : other;
}
// The fewest rows of a call that reads `requests` prompts from their first ids, each its start_share, and has
// `in_flight` chunks split between the cards in one walk; with several prompts each of these holds rows of more than
// one. 0: no call has. `ask`: the copy's values, no runs.
uint32_t split_call(PlanAsk ask, const Cut& cut,
                    const std::function<fiber::UbersMeerFiber(uint32_t rows, uint32_t chunks)>& split, uint32_t requests,
                    uint32_t in_flight);

}  // namespace mqb::prefill
