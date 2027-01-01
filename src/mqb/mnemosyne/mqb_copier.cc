#include "mqb/mnemosyne/mqb_copier.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common/cpus.h"

namespace mqb::mnemosyne {
namespace {
// How often a thread asks the cards' lists while copies run there.
constexpr std::chrono::microseconds kLook{50};
// The numbers of saves left out, and of those that failed, that are kept one by one. What is older than one that was let go
// counts as left out (ended).
constexpr size_t kKept = 4096;
constexpr uint32_t kNoSlot = ~uint32_t{0};

bool overlap(const uint8_t* a, size_t n, const uint8_t* b, size_t m) { return a < b + m && b < a + n; }


void append_piece(CopyList& l, const CopyPiece& p, uint8_t* ring, bool save) {
  uint8_t* const h = ring + p.at;
  if (p.zero) return l.zero(p.dev, p.count * p.row_bytes);
  if (p.plain()) return save ? l.copy(h, p.dev, p.count * p.row_bytes) : l.copy(p.dev, h, p.count * p.row_bytes);
  if (!far(p))
    return save ? l.copy_rows(h, p.host_step(), p.dev, p.dev_step(), p.row_bytes, p.count)
                : l.copy_rows(p.dev, p.dev_step(), h, p.host_step(), p.row_bytes, p.count);
  // the strided copy is between the ring and the card's slices, plain copies between those and the rows
  uint8_t* const via = l.slices();
  const size_t most = via ? l.slice_bytes() / p.row_bytes : 0;
  if (most == 0)
    throw std::logic_error("MQBCopier: rows past the strided copy's reach on card " + std::to_string(p.card) +
                           ", which has no allocation for their slices");
  for (size_t i = 0; i < p.count; i += most) {
    const size_t n = std::min(most, p.count - i), step = p.dev_step();
    // one copy where the rows lie together on the card, else one a row
    const size_t runs = step == p.row_bytes ? 1 : n, bytes = n * p.row_bytes / runs;
    uint8_t* const rows = h + i * p.host_step();
    if (!save) l.copy_rows(via, p.row_bytes, rows, p.host_step(), p.row_bytes, n);
    for (size_t r = 0; r < runs; ++r) {
      uint8_t *const dev = p.dev + (i + r) * step, *const to = via + r * p.row_bytes;
      save ? l.copy(to, dev, bytes) : l.copy(dev, to, bytes);
    }
    if (save) l.copy_rows(rows, p.host_step(), via, p.row_bytes, p.row_bytes, n);
  }
}
}  // namespace

void cut(const CopyPiece& p, size_t begin, size_t end, std::vector<CopyPiece>& out) {
  if (p.count == 0 || p.row_bytes == 0 || p.at >= end) return;
  const auto run = [&](size_t row, size_t from, size_t to) {   // bytes [from, to) of the image, which lie in that row
    const size_t in = from - (p.at + row * p.host_step());
    CopyPiece q{.card = p.card, .dev = p.zero ? p.dev : p.dev + row * p.dev_step() + in, .at = from - begin,
                .row_bytes = to - from};
    q.zero = p.zero;
    q.rewritten = p.rewritten;
    out.push_back(q);
  };
  if (p.plain()) {
    const size_t from = std::max(begin, p.at), to = std::min(end, p.at + p.count * p.row_bytes);
    if (from >= to) return;
    CopyPiece q = p;
    q.dev = p.zero ? p.dev : p.dev + (from - p.at);
    q.at = from - begin;
    q.row_bytes = to - from;
    q.count = 1;
    q.dev_pitch = q.host_pitch = 0;
    out.push_back(q);
    return;
  }
  const size_t step = p.host_step();
  const auto starts = [&](size_t row) { return p.at + row * step; };
  size_t first = begin < p.at + p.row_bytes ? 0 : (begin - p.at - p.row_bytes) / step + 1;
  size_t last = std::min(p.count, (end - p.at - 1) / step + 1);
  if (first >= last) return;
  if (starts(first) < begin) {
    run(first, begin, std::min(end, starts(first) + p.row_bytes));
    if (++first == last) return;
  }
  if (starts(last - 1) + p.row_bytes > end) {
    run(last - 1, starts(last - 1), end);
    if (--last == first) return;
  }
  CopyPiece q = p;
  q.dev = p.zero ? p.dev : p.dev + first * p.dev_step();
  q.at = starts(first) - begin;
  q.count = last - first;
  out.push_back(q);
}

void MQBCopier::pack(Op& op) {
  std::erase_if(op.pieces, [](const CopyPiece& p) { return p.count == 0 || p.row_bytes == 0; });
  std::vector<std::pair<size_t, CopyPiece*>> by;
  for (CopyPiece& p : op.pieces) by.emplace_back(p.at, &p);
  std::ranges::sort(by);
  for (const auto& [at, p] : by) {
    const size_t end = at + (p->count - 1) * p->host_step() + p->row_bytes;
    if (op.runs.empty() || at > op.runs.back().from + op.runs.back().bytes) op.runs.push_back({.from = at, .at = op.bytes});
    Run& r = op.runs.back();   // the rows of several cards lie between each other: their pieces are one run
    r.bytes = std::max(r.bytes, end - r.from);
    op.bytes = r.at + r.bytes;
    p->at = r.at + (at - r.from);
  }
}

MQBCopier::MQBCopier(uint32_t cards, uint32_t slots, Lists lists, Memory memory)
    : cards_(cards), lists_(std::move(lists)), memory_(std::move(memory)), own_(size_t(cards) * kKinds), slots_(slots) {}

MQBCopier::~MQBCopier() {
  {
    const std::lock_guard lock(mu_);
    stop_ = true;
  }
  work_.notify_all();
  for (std::thread& t : threads_) t.join();
  own_.clear();   // the lists end before the ring their copies read and write
}

void MQBCopier::sizes(const Sizes& sizes) {
  const std::lock_guard lock(mu_);
  if (!ring_.empty()) throw std::logic_error("MQBCopier: the ring's sizes after its first copy");
  sizes_ = sizes;
}

size_t MQBCopier::ring_bytes(const Sizes& s, size_t state_bytes) {
  const auto round = [](size_t n, size_t unit) { return (n + unit - 1) / unit * unit; };
  return round(round(s.hits, s.part) + std::max(round(s.saves, s.part), 2 * round(state_bytes, s.part)), s.buffer);
}

void MQBCopier::start(size_t state_bytes) {
  std::unique_lock lock(mu_);
  const size_t parts = parts_of(state_bytes);
  if (!ring_.empty()) {
    if (for_state_ >= parts) return;
    done_.wait(lock, [&] { return ops_.empty(); });
    hit_parts_.clear();
    save_parts_.clear();
    ring_.clear();
  }
  for_state_ = parts;
  sizes_.saves = std::max(sizes_.saves, 2 * parts * sizes_.part);
  begin();
}

void MQBCopier::begin() {
  if (ring_.empty()) {
    const size_t hits = parts_of(sizes_.hits);
    for (size_t left = ring_bytes(sizes_, 0) / sizes_.buffer; left > 0; --left) {
      ring_.push_back(memory_(sizes_.buffer));
      for (size_t at = 0; at + sizes_.part <= sizes_.buffer; at += sizes_.part)
        (hit_parts_.size() < hits ? hit_parts_ : save_parts_).push_back(ring_.back().get() + at);
    }
  }
  if (threads_.empty()) {
    if (sizes_.threads == 0) sizes_.threads = std::min(4 * cards_, std::thread::hardware_concurrency() / 3);
    sizes_.threads = std::max(sizes_.threads, 2u);
    for (uint32_t i = 0; i < sizes_.threads; ++i)
      threads_.emplace_back([this] {
        common::keep_off_pinned(int(sizes_.threads));
        help();
      });
  }
}

void MQBCopier::save_beside(bool on) {
  const std::lock_guard lock(mu_);
  save_beside_ = on;
}
bool MQBCopier::save_beside() const {
  const std::lock_guard lock(mu_);
  return save_beside_;
}
void MQBCopier::restore_beside(bool on) {
  const std::lock_guard lock(mu_);
  restore_beside_ = on;
}

MQBCopier::Slot& MQBCopier::at(uint32_t slot) {
  if (slot >= slots_.size()) slots_.resize(slot + 1);
  return slots_[slot];
}

// A card's slices are its rows' list's: every piece that needs them runs there, in order, so nothing is waited for.
uint32_t MQBCopier::list_of(const Op& op, const CopyPiece& p) const {
  return uint32_t(size_t(p.card) * kKinds + size_t(!p.zero && far(p) ? Kind::Rows : op.kind));
}

// ---- restore --------------------------------------------------------------------------------------------------------

void MQBCopier::restore(uint32_t slot, std::span<const CopyPiece> pieces, const void* host, std::function<void()> after) {
#ifndef NDEBUG
  check_apart(pieces);
#endif
  auto op = std::make_unique<Op>();
  std::vector<CopyPiece> zeros;
  for (const CopyPiece& p : pieces) {
    if (p.zero && !p.plain()) throw std::logic_error("MQBCopier: a piece of zeros with a stride");
    (p.zero ? zeros : op->pieces).push_back(p);
  }
  op->slot = slot;
  op->host = static_cast<uint8_t*>(const_cast<void*>(host));   // a restore only reads it
  pack(*op);
  op->after = std::move(after);
  std::unique_lock lock(mu_);
  fill(std::move(op), zeros, lock);
}

void MQBCopier::restore_host(uint32_t slot, void* to, const void* host, size_t bytes) {
  auto op = std::make_unique<Op>();
  op->slot = slot;
  op->host = static_cast<uint8_t*>(const_cast<void*>(host));
  op->to = static_cast<uint8_t*>(to);
  op->bytes = bytes;
  std::unique_lock lock(mu_);
  fill(std::move(op), {}, lock);
}

void MQBCopier::fill(std::unique_ptr<Op> op, std::span<const CopyPiece> zeros, std::unique_lock<std::mutex>& lock) {
  begin();
  const uint32_t slot = op->slot;
  Slot& s = at(slot);
  s.filling = true;
  ++s.fills;
  if (op->after) s.after.push_back(std::move(op->after));
  ops_.push_back(std::move(op));
  Op& o = *ops_.back();
  work_.notify_all();   // the threads fill the first parts while this one appends the zeros
  if (!zeros.empty()) {
    ++o.on_host;
    to_cards({.op = &o, .pieces = {zeros.begin(), zeros.end()}}, lock);
  }
  if (o.over()) over(o);
  if (restore_beside_) return;
  done_.wait(lock, [&] { return at(slot).fills == 0; });
  filled(at(slot));
}

void MQBCopier::filled(Slot& s) {
  s.filling = false;
  const std::vector<std::function<void()>> after = std::exchange(s.after, {});
  if (s.error) std::rethrow_exception(std::exchange(s.error, nullptr));
  for (const auto& f : after) f();
}

bool MQBCopier::restored(uint32_t slot) {
  const std::lock_guard lock(mu_);
  Slot& s = at(slot);
  if (!s.filling) return true;
  advance();
  if (s.fills != 0) return false;
  filled(s);
  return true;
}

void MQBCopier::restore_wait(uint32_t slot) {
  std::unique_lock lock(mu_);
  if (!at(slot).filling) return;
  done_.wait(lock, [&] { return at(slot).fills == 0; });
  filled(at(slot));
}

bool MQBCopier::restoring(uint32_t slot) const {
  const std::lock_guard lock(mu_);
  return slot < slots_.size() && slots_[slot].filling;
}

void MQBCopier::restore_drop(uint32_t slot) {
  std::unique_lock lock(mu_);
  if (!at(slot).filling) return;
  const auto of_it = [&](const auto& op) { return !op->save && op->slot == slot; };
  for (const auto& op : ops_)
    if (of_it(op)) op->left = true;   // a part a thread fills now goes to no card
  done_.wait(lock, [&] { return std::ranges::none_of(ops_, [&](const auto& op) { return of_it(op) && op->appending != 0; }); });
  Slot& s = at(slot);
  std::vector<Op*> its;
  for (const auto& op : ops_)
    if (of_it(op)) its.push_back(op.get());
  land([&](const Part& p) { return !p.op->save && p.op->slot == slot; });
  std::erase_if(its, [&](const Op* o) { return std::ranges::none_of(ops_, [&](const auto& op) { return op.get() == o; }); });
  for (Op* op : its) {
    op->slot = kNoSlot;
    leave_out(*op);
  }
  s = {};
}

bool MQBCopier::dropped_over() const {
  const std::lock_guard lock(mu_);
  return std::ranges::none_of(ops_, [](const auto& op) { return !op->save && op->slot == kNoSlot; });
}

// ---- save -----------------------------------------------------------------------------------------------------------

void MQBCopier::save(uint32_t slot, bool state, std::span<const CopyPiece> pieces, void* host, std::function<void()> after) {
  put(slot, state ? What::State : What::Rows, pieces, host, {}, std::move(after));
}
void MQBCopier::save_image(uint32_t slot, std::span<const CopyPiece> pieces, void* host, std::function<void()> after) {
  put(slot, What::Image, pieces, host, {}, std::move(after));
}
void MQBCopier::save_host(uint32_t slot, std::vector<uint8_t> from, void* host) {
  put(slot, What::Rows, {}, host, std::move(from), {});
}

void MQBCopier::put(uint32_t slot, What what, std::span<const CopyPiece> pieces, void* host, std::vector<uint8_t> own,
                    std::function<void()> after) {
#ifndef NDEBUG
  check_apart(pieces);
#endif
  std::unique_lock lock(mu_);
  begin();
  auto op = std::make_unique<Op>();
  const bool rewritten = std::ranges::any_of(pieces, &CopyPiece::rewritten);
  const bool staged = std::ranges::any_of(pieces, [&](const CopyPiece& p) {
    return !p.zero && std::ranges::any_of(stagings_, [&](const auto& x) { return overlap(p.dev, p.dev_bytes(), x.first, x.second); });
  });
  op->save = true;
  op->number = ++saves_;
  op->slot = slot;
  op->state = what == What::State || rewritten;
  op->kind = what == What::Rows && !rewritten ? Kind::Rows : Kind::State;
  op->pieces.assign(pieces.begin(), pieces.end());
  op->host = static_cast<uint8_t*>(host);
  if (own.empty()) pack(*op);
  else op->bytes = own.size();
  op->own = std::move(own);
  op->after = std::move(after);
  const uint64_t number = op->number;
  const bool whole = what != What::Rows || rewritten || staged;   // what it reads is written over soon
  if (!any_save()) moved();
  if (whole && save_beside_ && parts_of(op->bytes) > save_parts_.size()) {
    leaves(number);
    return;
  }
  ops_.push_back(std::move(op));
  Op& o = *ops_.back();
  if (o.bytes == 0) {
    if (o.after) std::exchange(o.after, {})();
    over(o);
    return;
  }
  if (whole && save_beside_)
    while (!o.started() && start_part(o)) {
    }
  else advance();
  work_.notify_all();
  if (save_beside_) return;
  done_.wait(lock, [&] { return std::ranges::none_of(ops_, [&](const auto& x) { return x->save && x->number == number; }); });
  if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

bool MQBCopier::room(size_t bytes) {
  const std::lock_guard lock(mu_);
  begin();
  advance();
  return parts_of(bytes) <= save_parts_.size();
}

void MQBCopier::state_wait(uint32_t slot) {
  const std::lock_guard lock(mu_);
  land([&](const Part& p) { return p.op->save && p.op->state && p.op->slot == slot; });
}

uint8_t* MQBCopier::staging(void* base, size_t bytes) {
  const std::lock_guard lock(mu_);
  auto* const b = static_cast<uint8_t*>(base);
  if (std::ranges::none_of(stagings_, [&](const auto& x) { return x.first <= b && b + bytes <= x.first + x.second; }))
    stagings_.emplace_back(b, bytes);
  land([&](const Part& p) {
    return p.op->save && std::ranges::any_of(p.pieces, [&](const CopyPiece& x) {
      return !x.zero && overlap(x.dev, x.dev_bytes(), b, bytes);
    });
  });
  return b;
}

uint64_t MQBCopier::reads_ended() {
  const std::lock_guard lock(mu_);
  advance();
  for (const auto& op : ops_)
    if (op->save && op->own.empty() && (!op->started() || op->on_cards != 0)) return op->number - 1;
  return saves_;
}

bool MQBCopier::reads(uint64_t after, uint64_t upto) {
  const std::lock_guard lock(mu_);
  advance();
  return std::ranges::any_of(ops_, [&](const auto& op) {
    return op->save && op->own.empty() && op->number > after && op->number <= upto && (!op->started() || op->on_cards != 0);
  });
}

void MQBCopier::reads_wait() {
  const std::lock_guard lock(mu_);
  std::vector<Op*> waits;
  for (const auto& op : ops_)
    if (op->save && op->own.empty() && !op->started()) waits.push_back(op.get());
  for (Op* op : waits) leave_out(*op);
  land([](const Part& p) { return p.op->save; });
}

uint64_t MQBCopier::saves() const {
  const std::lock_guard lock(mu_);
  return saves_;
}

MQBCopier::Saves MQBCopier::ended(uint64_t after, uint64_t upto) {
  const std::lock_guard lock(mu_);
  advance();
  const auto in = [&](uint64_t n) { return n > after && n <= upto; };
  if (std::ranges::any_of(ops_, [&](const auto& op) { return op->save && in(op->number); })) return Saves::Run;
  for (const auto& [n, error] : failed_)
    if (in(n)) std::rethrow_exception(error);
  return after < let_go_ || std::ranges::any_of(left_, in) ? Saves::Left : Saves::Whole;
}

void MQBCopier::leaves(uint64_t number) {
  left_.push_back(number);
  if (left_.size() <= kKept) return;
  let_go_ = std::max(let_go_, left_.front());
  left_.pop_front();
}

bool MQBCopier::any_save() const {
  return std::ranges::any_of(ops_, &Op::save, [](const auto& op) -> const Op& { return *op; });
}

bool MQBCopier::saved() {
  const std::lock_guard lock(mu_);
  advance();
  if (any_save()) return false;
  if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
  return true;
}

void MQBCopier::save_wait() {
  std::unique_lock lock(mu_);
  done_.wait(lock, [&] { return !any_save(); });
  if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

bool MQBCopier::saving(uint32_t slot) const {
  const std::lock_guard lock(mu_);
  return std::ranges::any_of(ops_, [&](const auto& op) { return op->save && op->slot == slot; });
}

double MQBCopier::still() const {
  const std::lock_guard lock(mu_);
  return any_save() ? std::chrono::duration<double>(Clock::now() - moved_).count() : 0;
}

// ---- the parts ------------------------------------------------------------------------------------------------------

bool MQBCopier::start_part(Op& op) {
  if (save_parts_.empty()) return false;
  Part p{.op = &op, .ring = save_parts_.back(), .begin = op.next, .bytes = std::min(sizes_.part, op.bytes - op.next)};
  save_parts_.pop_back();
  for (const CopyPiece& x : op.pieces) cut(x, p.begin, p.begin + p.bytes, p.pieces);
  op.next += p.bytes;
  ++op.on_cards;
  fly(std::move(p));
  return true;
}

// A list at a time, so that several threads append to the cards at once. Never throws: a copy that cannot be appended is its
// operation's error, which whoever asks after that is told.
std::exception_ptr MQBCopier::append(Part& part) {
  const Op& op = *part.op;
  std::exception_ptr error;
  std::vector<std::pair<uint32_t, const CopyPiece*>> by;
  for (const CopyPiece& p : part.pieces)
    if (!p.zero || !op.save) by.emplace_back(list_of(op, p), &p);
  std::ranges::stable_sort(by, {}, [](const auto& x) { return x.first; });
  for (size_t i = 0; i < by.size();) {
    const uint32_t of = by[i].first;
    Own& o = own_.at(of);
    const std::lock_guard lock(o.mu);
    try {
      if (!o.list) o.list = lists_(uint32_t(of / kKinds), Kind(of % kKinds));
      o.list->mark_open();
      for (; i < by.size() && by[i].first == of; ++i) append_piece(*o.list, *by[i].second, part.ring, op.save);
    } catch (...) {
      error = std::current_exception();
    }
    while (i < by.size() && by[i].first == of) ++i;
    try {   // the copy the list held back for its mark is appended here, on a failure too
      if (o.list) part.marks.emplace_back(of, o.list->mark_close());
    } catch (...) {
      if (!error) error = std::current_exception();
    }
  }
  return error;
}

// A restore's part that its on_host counts: the lock is free while its copies are appended.
void MQBCopier::to_cards(Part part, std::unique_lock<std::mutex>& lock) {
  Op& op = *part.op;
  ++op.appending;
  lock.unlock();
  std::exception_ptr error = append(part);
  lock.lock();
  ++op.on_cards;
  --op.on_host;
  flies(std::move(part), std::move(error));
  if (op.error) op.left = true, op.next = op.bytes;
  if (--op.appending == 0) done_.notify_all();   // restore_drop waits for it
}

void MQBCopier::fly(Part part) {
  std::exception_ptr error = append(part);
  flies(std::move(part), std::move(error));
}

void MQBCopier::flies(Part part, std::exception_ptr error) {
  if (error && !part.op->error) part.op->error = std::move(error);
  flying_.push_back(std::move(part));
  work_.notify_one();   // a thread looks at the lists while copies run there
}

void MQBCopier::advance() {
  std::vector<uint8_t> behind(own_.size(), 0);   // the lists that have not come so far
  for (size_t i = 0; i < flying_.size();) {
    bool in = true;
    for (const auto& [l, mark] : flying_[i].marks) {
      if (!behind[l]) try {
          // a list of restores that is being appended to is asked next time; the others' answer somebody waits for
          std::unique_lock lock(own_[l].mu, std::defer_lock);
          if (Kind(l % kKinds) != Kind::Restore) lock.lock();
          if (!(lock || lock.try_lock()) || !own_[l].list->reached(mark)) behind[l] = 1;
        } catch (...) {
          if (!flying_[i].op->error) flying_[i].op->error = std::current_exception();
        }
      in = in && !behind[l];
    }
    if (!in) {
      ++i;
      continue;
    }
    Part p = std::move(flying_[i]);
    flying_.erase(flying_.begin() + ptrdiff_t(i));
    landed(std::move(p));
  }
  const size_t keeps = std::min(for_state_, parts_of(sizes_.saves) / 2);
  for (const auto& op : ops_) {
    if (!op->save || !op->own.empty()) continue;
    while (!op->started() && save_parts_.size() > keeps && start_part(*op)) {
    }
    if (!op->started()) break;
  }
}

void MQBCopier::landed(Part part) {
  Op& op = *part.op;
  --op.on_cards;
  if (!op.save) {
    if (part.ring) hit_parts_.push_back(part.ring);
    work_.notify_one();   // a part for the next bytes
  } else {
    moved();
    if (!op.left && !op.error) {
      ++op.on_host;
      landed_.push_back(std::move(part));
      work_.notify_one();
      return;
    }
    save_parts_.push_back(part.ring);
  }
  if (op.error) op.left = true, op.next = op.bytes;
  if (op.over()) over(op);
}

void MQBCopier::land(const std::function<bool(const Part&)>& which) {
  for (Part& p : flying_) {
    if (!which(p)) continue;
    for (const auto& [l, mark] : p.marks) {
      try {
        const std::lock_guard lock(own_[l].mu);
        own_[l].list->wait_mark(mark);
      } catch (...) {
        if (!p.op->error) p.op->error = std::current_exception();
      }
    }
  }
  advance();
}

void MQBCopier::leave_out(Op& op) {
  op.left = true;
  op.next = op.bytes;
  if (op.over()) over(op);
}

void MQBCopier::over(Op& op) {
  if (op.save) {
    if (op.error) {
      failed_.emplace_back(op.number, op.error);
      if (failed_.size() > kKept) {
        let_go_ = std::max(let_go_, failed_.front().first);
        failed_.pop_front();
      }
      if (!error_) error_ = op.error;
    } else if (op.left) {
      leaves(op.number);
    }
  } else if (op.slot != kNoSlot) {
    Slot& s = slots_[op.slot];
    --s.fills;
    if (op.error && !s.error) s.error = op.error;
  }
  std::erase_if(ops_, [&](const auto& x) { return x.get() == &op; });
  done_.notify_all();
}

// ---- the threads ----------------------------------------------------------------------------------------------------

void MQBCopier::help() {
  std::unique_lock lock(mu_);
  while (!stop_) {
    advance();
    if (Part part; next(part)) {
      work_.notify_one();   // another looks at the cards and at what is left meanwhile
      lock.unlock();
      carry(part);
      lock.lock();
      carried(std::move(part), lock);
      continue;
    }
    if (flying_.empty() || looking_) {
      work_.wait(lock);
      continue;
    }
    looking_ = true;
    work_.wait_for(lock, kLook);
    looking_ = false;
  }
}

// Restores first. The saves leave a thread to them: one that stands in the cache's memory holds no hit.
bool MQBCopier::next(Part& part) {
  for (const auto& x : ops_) {
    Op& op = *x;
    if (op.save || op.left || op.error) continue;
    while (!op.started()) {
      Part p{.op = &op, .begin = op.next, .bytes = std::min(sizes_.part, op.bytes - op.next)};
      if (op.to == nullptr) {
        for (const CopyPiece& c : op.pieces) cut(c, p.begin, p.begin + p.bytes, p.pieces);
        if (p.pieces.empty()) {   // bytes of the image no card needs
          op.next += p.bytes;
          continue;
        }
        if (hit_parts_.empty()) break;
        p.ring = hit_parts_.back();
        hit_parts_.pop_back();
      }
      op.next += p.bytes;
      ++op.on_host;
      part = std::move(p);
      return true;
    }
  }
  if (carrying_ + std::max(sizes_.threads / 4, 1u) >= sizes_.threads) return false;
  if (!landed_.empty()) {
    part = std::move(landed_.front());
    landed_.pop_front();
    ++carrying_;
    return true;
  }
  for (const auto& x : ops_) {
    Op& op = *x;
    if (!op.save || op.own.empty() || op.started()) continue;
    part = {.op = &op, .begin = op.next, .bytes = std::min(sizes_.part, op.bytes - op.next)};
    op.next += part.bytes;
    ++op.on_host;
    ++carrying_;
    return true;
  }
  return false;
}

void MQBCopier::carry(const Part& part) const {
  const Op& op = *part.op;
  if (!part.ring) {   // bytes that stay in host memory
    if (op.save) std::memcpy(op.host + part.begin, op.own.data() + part.begin, part.bytes);
    else std::memcpy(op.to + part.begin, op.host + part.begin, part.bytes);
    return;
  }
  // f(image, ring, n) for the part's bytes [at, at + n), a run of the image at a time
  const auto each = [&](size_t at, size_t n, auto&& f) {
    const size_t begin = part.begin + at, end = begin + n;
    auto r = std::ranges::upper_bound(op.runs, begin, {}, &Run::at) - 1;
    for (size_t a = begin; a < end; ++r) {
      const size_t b = std::min(end, r->at + r->bytes);
      f(op.host + r->from + (a - r->at), part.ring + (a - part.begin), b - a);
      a = b;
    }
  };
  if (!op.save) return each(0, part.bytes, [](const uint8_t* image, uint8_t* ring, size_t n) { std::memcpy(ring, image, n); });
  const auto store = [](uint8_t* image, const uint8_t* ring, size_t n) { std::memcpy(image, ring, n); };
  size_t covered = 0;
  for (const CopyPiece& p : part.pieces) covered += p.count * p.row_bytes;
  const auto rows = [&](const CopyPiece& p, auto&& f) {
    for (size_t r = 0; r < p.count; ++r) f(p.at + r * p.host_step(), p.row_bytes);
  };
  if (covered == part.bytes) each(0, part.bytes, store);
  else   // bytes between the pieces are not the save's to write
    for (const CopyPiece& p : part.pieces)
      if (!p.zero) rows(p, [&](size_t at, size_t n) { each(at, n, store); });
  for (const CopyPiece& p : part.pieces)   // never read on a card: zeros, so that an image is the same whatever lay there
    if (p.zero)
      rows(p, [&](size_t at, size_t n) {
        each(at, n, [](uint8_t* image, const uint8_t*, size_t m) { std::memset(image, 0, m); });
      });
}

void MQBCopier::carried(Part part, std::unique_lock<std::mutex>& lock) {
  Op& op = *part.op;
  if (op.save) {
    moved();
    --carrying_;
    if (part.ring) save_parts_.push_back(part.ring);
    if (op.started() && op.on_cards == 0 && op.on_host == 1 && !op.left && !op.error && op.after) {
      const std::function<void()> after = std::exchange(op.after, {});
      lock.unlock();
      std::exception_ptr error;
      try {
        after();
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      if (error && !op.error) op.error = error;
    }
    --op.on_host;
  } else {
    if (part.ring && (op.left || op.error)) {
      hit_parts_.push_back(part.ring);
      work_.notify_one();
    } else if (part.ring) {
      to_cards(std::move(part), lock);
      if (op.over()) over(op);
      return;
    }
    --op.on_host;
  }
  if (op.over()) over(op);
}

void MQBCopier::check_apart(std::span<const CopyPiece> pieces) {
  std::vector<const CopyPiece*> by;
  for (const CopyPiece& p : pieces) by.push_back(&p);
  std::ranges::sort(by, [](const CopyPiece* a, const CopyPiece* b) {
    return a->card != b->card ? a->card < b->card : a->dev < b->dev;
  });
  // Two strided pieces may interleave (the halves of a row on two cards do, in the image): their rows are not compared.
  for (size_t i = 1; i < by.size(); ++i)
    if (by[i - 1]->card == by[i]->card && by[i - 1]->dev + by[i - 1]->dev_bytes() > by[i]->dev &&
        !(by[i - 1]->count > 1 && by[i]->count > 1))
      throw std::logic_error("MQBCopier: two pieces of one call overlap on card " + std::to_string(by[i]->card));
}

}  // namespace mqb::mnemosyne
