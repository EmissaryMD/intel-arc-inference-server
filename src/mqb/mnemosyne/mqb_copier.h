#pragma once
// MQBCopier: every copy of a chat's state and KV rows between the cards and the prefix cache, both ways, for any number of
// cards and slots. A model's adapter says where a slot's things lie, as pieces; the copier owns the lists the copies
// run on, their order, the waits, and what has ended or failed.
//
// The prefix cache is ordinary memory of the process, which a short machine may take away for a while. A card never touches
// it: its copies end in a ring, a small amount of memory the cards and the process both reach, and threads of the copier's
// own carry the bytes between the ring and the cache. They alone wait for the cache's memory. So a copy has two halves, and
// who asks after it asks after the half that concerns it:
//
// - A save (the cards to the cache). What the cards still read of it is over once its bytes lie in the ring: that is what a
//   slot's next call waits for (state_wait), what the page pool hands pages out by (reads_ended) and what a pass's staging
//   waits for (staging). It takes a copy engine's time, whatever the machine's memory does. The save itself has ended when
//   the bytes lie in the cache (ended, save_wait).
// - A slot's state is written over by its next call, so all of a state goes into the ring at once, or, where the ring has no
//   room for it now, the save is left out: a prefix cache may lack an entry. Rows stay as they are on the cards while the
//   page pool keeps them (MQBMnemosyne::reading), so a save of rows waits for room in the ring, part by part. Where their
//   pages are needed first, what has not started is left out (reads_wait).
// - A restore (the cache to the cards). The threads fill the ring's parts and start each part's copy to its cards as soon as
//   it is filled. The slot gets no other call until restored(slot) says that all of it has ended, or restore_wait(slot) has
//   waited for it; what a model must do then (a history it keeps in host memory) is the `after` the restore was given,
//   called once, on the thread that asks. The ring keeps parts for restores alone: a hit never waits for the saves.
// - A state's image that a pass copies on a card first (a staging, a shadow, a slot's image of a point inside the
//   pass) is memory the pass writes again. The pass gets it from staging() each time it is about to write it, and
//   the copier gives it out once the last save has read it; so its copies run beside the next chunks and no pass keeps a
//   list or an event for them.
// - Strided rows past the reach of the driver's 2D copy in their allocation (kCopyRowsReach) go through a small
//   allocation on their card, in slices, on the card's list for rows whatever they belong to: one after the other
//   there, with no wait. That holds for every model.
// - A copy that failed throws from the call that asks after it. The slot's session is then unknown: nothing of it is
//   stored, and its request reads its prompt again (PrefixSlots).
// - A caller that reads a save's image or steps a restored slot right after the call (a tool, a test) leaves
//   save_beside and restore_beside off: the calls then return with their copies ended. The server turns them on.
//
// Threads: any thread may call; a call holds the copier until it returns or waits. The copier's own threads sleep while
// nothing is on its way. An engine of several cards has one copier for all of them; each card of --parallel replica has its
// engine's own.
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace mqb::mnemosyne {

// Where a part of a slot's state or KV rows lies: `count` rows of `row_bytes` bytes on card `card` from `dev` on, the
// rows `dev_pitch` bytes apart, and in the host image from offset `at` on, the rows `host_pitch` apart (a pitch of 0:
// the rows lie one after the other, row_bytes apart). The pieces of one call do not overlap on the cards. A row's
// bytes, its count and its pitches have the names of the piece that crosses between cards
// (mqb/fiber/ubers_meer_fiber.h).
struct CopyPiece {
  uint32_t card = 0;
  uint8_t* dev = nullptr;
  size_t at = 0;
  size_t row_bytes = 0;
  size_t count = 1, dev_pitch = 0, host_pitch = 0;
  // a restore writes zeros there and reads nothing of the image; a save writes zeros at its place in the image
  bool zero = false;
  size_t dev_end = 0;   // where the piece ends inside its device allocation, in bytes (strided pieces say it)
  // rows the slot's next call may rewrite (a drafter's own, the part of a point's image that still lies
  // in the slot's state): a save of them is waited for as the state's is
  bool rewritten = false;
  size_t dev_step() const { return dev_pitch ? dev_pitch : row_bytes; }
  size_t host_step() const { return host_pitch ? host_pitch : row_bytes; }
  bool plain() const { return dev_step() == row_bytes && host_step() == row_bytes; }   // one run of bytes on both sides
  size_t dev_bytes() const { return (count - 1) * dev_step() + row_bytes; }
};

// The driver's 2D copies read and write the right bytes only below 4 GiB into a device allocation.
inline constexpr size_t kCopyRowsReach = size_t(1) << 32;
inline constexpr bool far(const CopyPiece& p) { return !p.plain() && p.dev_end > kCopyRowsReach; }

// The bytes [dev, dev + bytes) of card `card`, which lie inside one of `pieces` that is a plain run, are taken from
// `from` instead (a staging that holds them as they were): the piece is cut around them. False: no piece holds them.
inline bool take_from(std::vector<CopyPiece>& pieces, uint32_t card, const uint8_t* dev, size_t bytes, uint8_t* from) {
  for (size_t i = 0; i < pieces.size(); ++i) {
    const CopyPiece p = pieces[i];
    const size_t len = p.count * p.row_bytes;
    if (p.card != card || p.zero || !p.plain() || dev < p.dev || dev + bytes > p.dev + len) continue;
    const size_t before = size_t(dev - p.dev), after = len - before - bytes;
    pieces[i] = {.card = card, .dev = from, .at = p.at + before, .row_bytes = bytes};
    if (before)
      pieces.push_back({.card = card, .dev = p.dev, .at = p.at, .row_bytes = before, .rewritten = p.rewritten});
    if (after)
      pieces.push_back({.card = card, .dev = p.dev + before + bytes, .at = p.at + before + bytes, .row_bytes = after,
                        .rewritten = p.rewritten});
    return true;
  }
  return false;
}

// One list of copies on a card, appended in order and run beside the card's compute work.
struct CopyList {
  virtual ~CopyList() = default;
  virtual void copy(void* dst, const void* src, size_t bytes) = 0;
  // `rows` rows of `width` bytes, the source's `src_pitch` apart, the destination's `dst_pitch` apart
  virtual void copy_rows(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows) = 0;
  virtual void zero(void* dst, size_t bytes) = 0;
  virtual bool done() = 0;   // every copy appended so far has ended; throws where one failed
  virtual void wait() = 0;   // ... waited for
  // A mark: the point of the list where the last copy appended between mark_open() and mark_close() ends. reached()
  // says that everything up to it has ended and wait_mark() waits for that, whatever was appended behind it. 0 is a
  // mark already reached (nothing was appended); kWhole stands for the list's end as it is when it is asked, which a
  // list without marks gives.
  static constexpr uint64_t kWhole = ~uint64_t{0};
  virtual void mark_open() {}
  virtual uint64_t mark_close() { return kWhole; }
  virtual bool reached(uint64_t /*mark*/) { return done(); }
  virtual void wait_mark(uint64_t /*mark*/) { wait(); }
  // the card's small allocation the far rows pass through (null: the card has none, and no piece may be far)
  virtual uint8_t* slices() { return nullptr; }
  virtual size_t slice_bytes() { return 0; }
};

// The part of `p` whose bytes lie in [begin, end) of the image, its offsets counted from `begin`: at most three pieces (a row
// cut at either end, the whole rows between).
void cut(const CopyPiece& p, size_t begin, size_t end, std::vector<CopyPiece>& out);

class MQBCopier {
 public:
  // The copier's own lists on a card: restores, the saves of states, the saves of rows. A wait for one kind does not wait
  // for the others.
  enum class Kind : uint8_t { Restore, State, Rows };
  static constexpr size_t kKinds = 3;
  using Lists = std::function<std::unique_ptr<CopyList>(uint32_t card, Kind kind)>;
  // `bytes` of memory the cards and the process both reach.
  using Memory = std::function<std::shared_ptr<uint8_t>(size_t bytes)>;
  // The ring: its memory comes in allocations of `buffer` bytes and is given out in parts of `part` bytes, `hits` for
  // restores and `saves` for saves, at least two states. One allocation is small, so that a card whose driver has moved it
  // out has it back at once; a part is what one thread carries in less than a millisecond, so the first copies to the cards
  // start at once and a short restore keeps all threads busy. The parts for restores are few: while they go round within the
  // processor's cache, a byte costs the machine's memory one read, as where a card reads it there itself.
  struct Sizes {
    size_t buffer = size_t(32) << 20, part = size_t(2) << 20;
    size_t hits = size_t(32) << 20, saves = size_t(640) << 20;
    uint32_t threads = 0;   // 0: four a card, at most a third of the processors
  };

  MQBCopier(uint32_t cards, uint32_t slots, Lists lists, Memory memory);
  ~MQBCopier();
  MQBCopier(const MQBCopier&) = delete("engines hold a pointer to it");
  MQBCopier& operator=(const MQBCopier&) = delete("engines hold a pointer to it");

  uint32_t cards() const { return cards_; }
  // Before the first copy: other sizes than the default; and the ring and the threads made now, for states of `state_bytes`
  // (else the first copy makes them).
  void sizes(const Sizes& sizes);
  void start(size_t state_bytes);
  // What start(state_bytes) takes of the host's memory.
  static size_t ring_bytes(const Sizes& sizes, size_t state_bytes);
  // Whether save, and whether restore, return with their copies still running (the server's way); off, they wait.
  void save_beside(bool on);
  bool save_beside() const;
  void restore_beside(bool on);

  // ---- restore ----------------------------------------------------------------------------------------------------
  // `host` holds the image the pieces name; it stays as it is until the restore has ended. Several calls for a slot
  // add up to one restore (a state, then runs of rows); `after` runs when all of it has ended, inside the call that
  // finds it so: it calls nothing of the copier. The pieces of one call do not overlap on a card, so its parts end in any
  // order; the calls of one restore do not overlap either.
  void restore(uint32_t slot, std::span<const CopyPiece> pieces, const void* host, std::function<void()> after = {});
  // ... `bytes` that no card needs (a prompt's head image), to `to`, which stays there until the restore has ended.
  void restore_host(uint32_t slot, void* to, const void* host, size_t bytes);
  // True once the slot's restore has ended (or none runs): its `after`s have run. Throws where a copy failed.
  bool restored(uint32_t slot);
  void restore_wait(uint32_t slot);
  bool restoring(uint32_t slot) const;
  // The slot's restore is given up: no `after` of it runs, and no card writes the slot any more when the call returns. A
  // thread may still read the cache for it: dropped_over() says when none does, of all restores given up.
  void restore_drop(uint32_t slot);
  bool dropped_over() const;

  // ---- save -------------------------------------------------------------------------------------------------------
  // The pieces go to the image at `host`, which nothing else writes or gives back until the save has ended. `state`: the
  // slot's state, which its next call writes over (state_wait); else rows, which the page pool keeps, but for pieces that
  // say otherwise (CopyPiece::rewritten) or read a staging: those go into the ring at once as a state does. Without
  // save_beside the save has ended when the call returns. `after` runs once, on the thread that carried the save's last
  // bytes into the cache, before the save counts as ended: it writes words of the image no card has, and nothing else. A
  // save left out or failed never runs it.
  void save(uint32_t slot, bool state, std::span<const CopyPiece> pieces, void* host, std::function<void()> after = {});
  // A save of the slot's image of a point inside a prompt pass (memory the pass got from staging()): no step writes over
  // it, so no call of the slot waits for it, but for the pieces that say so (CopyPiece::rewritten).
  void save_image(uint32_t slot, std::span<const CopyPiece> pieces, void* host, std::function<void()> after = {});
  // ... of bytes no card has (a prompt's head image).
  void save_host(uint32_t slot, std::vector<uint8_t> from, void* host);
  // Whether the ring has room for a state of `bytes` now.
  bool room(size_t bytes);

  // Before a call that writes over the slot's state: no card reads it any more for a save.
  void state_wait(uint32_t slot);
  // The memory a prompt pass is about to write a state's image into: `base` again, once no card reads any of its `bytes` for
  // a save. A pass writes such memory only through this call.
  uint8_t* staging(void* base, size_t bytes);
  // The number up to which no save's rows are read on the cards any more, and the wait for all of them: what has not
  // started by then is left out.
  uint64_t reads_ended();
  // ... and whether they read one behind number `after` up to `upto`, or are still to.
  bool reads(uint64_t after, uint64_t upto);
  void reads_wait();

  // The saves by number, in the order of their calls: the last one's, and what became of those behind number `after` up to
  // `upto`. Throws where one of them failed. Whole is said only of saves the copier knows to have ended so: asked after
  // thousands of others were left out or failed, it says Left of older ones, whatever became of them.
  enum class Saves : uint8_t { Run, Whole, Left };
  uint64_t saves() const;
  Saves ended(uint64_t after, uint64_t upto);
  bool saved();       // every save has ended
  void save_wait();   // ... waited for; throws where one failed since the last such call
  bool saving(uint32_t slot) const;
  // How long no part of a save has moved while some are on their way, in seconds (0: none is).
  double still() const;

  // Throws where two pieces of one call overlap on a card (restore and save ask it in builds with assertions).
  static void check_apart(std::span<const CopyPiece> pieces);

 private:
  using Clock = std::chrono::steady_clock;
  // Bytes [from, from + bytes) of an image, which an operation carries as its own bytes [at, at + bytes).
  struct Run {
    size_t from = 0, at = 0, bytes = 0;
  };
  // A save or a restore on its way: its bytes [0, bytes) go part by part. They are those of the image its pieces name, close
  // together: a short chat's state fills little of its image, and the rest takes no room in the ring.
  struct Op {
    bool save = false;
    uint64_t number = 0;           // a save's
    uint32_t slot = 0;
    bool state = false;            // a save the slot's next call waits for
    Kind kind = Kind::Restore;     // the list of its copies on each card
    std::vector<CopyPiece> pieces;   // `at` in the operation's bytes
    std::vector<Run> runs;           // where those lie in the image, in order
    uint8_t* host = nullptr;         // the image
    std::vector<uint8_t> own;      // save_host's bytes
    uint8_t* to = nullptr;         // restore_host's
    size_t bytes = 0, next = 0;    // those below `next` are on their way
    uint32_t on_cards = 0, on_host = 0;   // its parts there
    uint32_t appending = 0;        // ... of a restore's on_host, those a thread puts on the cards' lists now
    bool left = false;             // no further part starts
    std::exception_ptr error;
    std::function<void()> after;
    bool started() const { return next >= bytes; }
    bool over() const { return started() && on_cards == 0 && on_host == 0; }
  };
  // Bytes [begin, begin + bytes) of an operation, and where they lie in the ring (null: they need none).
  struct Part {
    Op* op = nullptr;
    uint8_t* ring = nullptr;
    size_t begin = 0, bytes = 0;
    std::vector<CopyPiece> pieces{};                     // cut to it
    std::vector<std::pair<uint32_t, uint64_t>> marks{};  // the lists that carry its copies, and its last one's mark there
  };
  struct Slot {
    bool filling = false;   // a restore runs
    uint32_t fills = 0;     // ... its calls that have not ended
    std::exception_ptr error;
    std::vector<std::function<void()>> after;
  };

  enum class What : uint8_t { State, Rows, Image };
  static void pack(Op& op);                  // its pieces, given as they lie in the image, into its own bytes
  void put(uint32_t slot, What what, std::span<const CopyPiece> pieces, void* host, std::vector<uint8_t> own,
           std::function<void()> after);
  void fill(std::unique_ptr<Op> op, std::span<const CopyPiece> zeros, std::unique_lock<std::mutex>& lock);
  void begin();                              // the ring and the threads
  size_t parts_of(size_t bytes) const { return (bytes + sizes_.part - 1) / sizes_.part; }
  Slot& at(uint32_t slot);
  // A list and the lock its calls take. Taken with mu_ held or without, and mu_ never while one of these is.
  struct Own {
    std::mutex mu;
    std::unique_ptr<CopyList> list;   // made at its first use
  };
  uint32_t list_of(const Op& op, const CopyPiece& p) const;   // where in own_
  void help();                               // a thread's
  void advance();                            // what the cards have ended, and the saves that find room now
  bool next(Part& part);                     // work for a thread
  void carry(const Part& part) const;        // ... done, without the lock
  void carried(Part part, std::unique_lock<std::mutex>& lock);
  bool start_part(Op& op);                   // a save's next one: its copies to the ring
  std::exception_ptr append(Part& part);     // the part's copies between the ring and the cards, with mu_ or without
  void fly(Part part);                       // ... and it is on its way
  void to_cards(Part part, std::unique_lock<std::mutex>& lock);   // ... a restore's
  void flies(Part part, std::exception_ptr error);
  void landed(Part part);                    // the cards are through with it
  void land(const std::function<bool(const Part&)>& which);   // ... waited for
  void leave_out(Op& op);
  void leaves(uint64_t number);              // a save's number, left out
  void over(Op& op);                         // the last of it has ended: it goes
  void moved() { moved_ = Clock::now(); }
  void filled(Slot& s);                      // its restore has ended: its `after`s, or its error thrown
  bool any_save() const;

  mutable std::mutex mu_;
  std::condition_variable work_, done_;
  bool save_beside_ = false, restore_beside_ = false;
  uint32_t cards_;
  Lists lists_;
  Memory memory_;
  Sizes sizes_;
  std::vector<Own> own_;                         // [card x kind]
  std::vector<Slot> slots_;
  std::vector<std::shared_ptr<uint8_t>> ring_;
  std::vector<uint8_t*> hit_parts_, save_parts_;   // the free ones
  size_t for_state_ = 0;                           // the parts rows leave to a state
  std::deque<std::unique_ptr<Op>> ops_;            // in the order of their calls
  std::deque<Part> flying_;                        // on the cards' lists, in the order they were appended
  std::deque<Part> landed_;                        // saves' parts whose bytes lie in the ring
  std::vector<std::pair<const uint8_t*, size_t>> stagings_;
  uint64_t saves_ = 0;                             // started so far
  std::deque<uint64_t> left_;                      // the numbers of the last saves left out
  std::deque<std::pair<uint64_t, std::exception_ptr>> failed_;
  uint64_t let_go_ = 0;                            // the highest number either of the two no longer holds
  std::exception_ptr error_;                       // the first since save_wait() was last asked
  Clock::time_point moved_{};
  std::vector<std::thread> threads_;
  uint32_t carrying_ = 0;                          // threads that carry a save's part
  bool looking_ = false, stop_ = false;            // looking_: one thread asks the cards' lists meanwhile
};

}  // namespace mqb::mnemosyne
