// The chats' side of the KV memory (mqb_mnemosyne.h): the prefix cache per place on the cards, and the one call that
// gives a place away.
#include "mqb/mnemosyne/mqb_mnemosyne.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <iterator>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mqb/prefill/prefill_chunks.h"

namespace mqb::mnemosyne {
namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

// ---- PrefixSlots: prefix cache per slot ---------------------------------------------------------

PrefixSlots::PrefixSlots(PlaceEngine& engine, size_t budget_bytes, HostAlloc& alloc, const DiskConfig* disk,
                         bool recompute_answers)
    : engine_(engine),
      recompute_(recompute_answers),
      cache_(budget_bytes, engine.state_bytes(), PrefixCache::KvBytesFn([this](uint32_t n) {
               return engine_.kv_bytes(n);
             }),
             engine.block(), alloc, /*hash=*/{}, store_root(engine.kv_form(), engine.drafter_key()),
             engine.head_bytes(), engine.restore_grid()),
      slots_(engine.slots()) {
  engine_.saves_start();
  cache_.prompt_pass_only(recompute_);
  if (disk != nullptr) cache_.enable_disk(*disk);
}

uint32_t PrefixSlots::match(uint32_t slot, const std::vector<uint32_t>& prompt) {
  const Slot& s = slots_.at(slot);
  if (!s.valid) return 0;
  const size_t n = std::min(prompt.size(), s.resident.size());
  uint32_t lcp = 0;
  while (lcp < n && prompt[lcp] == s.resident[lcp]) ++lcp;
  return lcp;
}

SlotCacheIface::Known PrefixSlots::known(uint32_t slot, const std::vector<uint32_t>& prompt) {
  Known k;
  k.here = match(slot, prompt);
  for (uint32_t q = 0; q < slots_.size(); ++q) {   // donor_of's sessions
    const Slot& o = slots_[q];
    if (q == slot || !o.valid || o.filling) continue;
    if (engine_.copy_of(q) != engine_.copy_of(slot)) continue;   // pages never cross copies
    const size_t n = std::min({prompt.size(), o.resident.size(), recompute_ ? size_t(o.pass_end) : SIZE_MAX});
    uint32_t lcp = 0;
    while (lcp < n && prompt[lcp] == o.resident[lcp]) ++lcp;
    if (lcp > k.on_cards) {
      k.on_cards = lcp;
      k.donor = static_cast<int>(q);
    }
  }
  const PrefixCache::Restores r = cache_.restores(prompt);
  k.in_store = r.at;
  k.from_disk = r.from_disk;
  return k;
}

// Every pin of the store goes at once: none while copies to the store run, or a restore still reads its entries.
void PrefixSlots::release_plan() {
  if (open_.empty() && filling_ == 0 && !dropping_) cache_.release();
}

void PrefixSlots::filled(uint32_t slot) {
  Slot& s = slots_.at(slot);
  if (!s.filling) return;
  s.filling = false;
  --filling_;
  PrefixCache::Aside aside = std::exchange(s.aside, {});
  try {
    engine_.restore_wait(slot);
  } catch (...) {
    s.valid = false;
    cache_.free_aside(&aside);
    cache_.on_card(slot, {}, 0);
    release_plan();
    throw;
  }
  s.report.restore_ms = ms_since(s.fills);
  cache_.free_aside(&aside);
  release_plan();
}

bool PrefixSlots::filling(uint32_t slot, bool wait) {
  Slot& s = slots_.at(slot);
  if (!s.filling) return false;
  bool done = wait;
  try {
    done = done || engine_.restore_done(slot);
  } catch (...) {
    filled(slot);   // throws the copy's error
    throw;
  }
  if (done) filled(slot);
  return !done;
}

void PrefixSlots::asked(Slot& s, const std::vector<uint32_t>& prompt) {
  const size_t ids = std::hash<std::string_view>{}(
      {reinterpret_cast<const char*>(prompt.data()), prompt.size() * sizeof(uint32_t)});
  const auto known = std::ranges::find(seen_, ids);
  s.again = known != seen_.end();
  if (s.again) seen_.erase(known);
  seen_.push_front(ids);
  if (seen_.size() > kSeen) seen_.pop_back();
  s.whole = false;
  s.system_at = 0;
  s.system_first = false;
  s.kept_at.clear();
  // an evicted session's entries are held no longer once it comes back (plan() pinned what it restores).
  for (auto it = held_.begin(); it != held_.end();) {
    const bool back = it->ids.size() <= prompt.size() && std::equal(it->ids.begin(), it->ids.end(), prompt.begin());
    if (!back) {
      ++it;
      continue;
    }
    cache_.unkeep(it->handle);
    it = held_.erase(it);
  }
}

uint32_t PrefixSlots::begin(uint32_t slot, const std::vector<uint32_t>& prompt, bool whole, bool beside) {
  filled(slot);
  // Copies that still run stay beside the steps: their rows are kept on the cards until they are read (MQBMnemosyne), and
  // the store's entries stay reserved. A prompt that would restore from them waits before it begins (coming).
  settle_ended();
  Slot& s = slots_.at(slot);
  s.report = {};
  // another chat takes the place: this one's may come back (after leaving() its last pages may be gone from the card)
  if (!std::exchange(s.left, false) && s.valid && match(slot, prompt) < turn_from(slot)) {
    to_store(slot);
  }
  forgo(s);   // the state goes on from here, or goes
  const auto t_plan = std::chrono::steady_clock::now();
  const auto make_plan = [&] {
    // a resident prompt alone (no id fed) off the grid is not continued: the prompt restores its grid snapshot instead;
    // recompute_answers: neither is a session decode wrote into, and only its prompt-pass rows count as on the card
    const bool on_grid = s.resident.size() % engine_.restore_grid() == 0;
    PrefixCache::Plan plan =
        recompute_ && s.decoded
            ? cache_.plan(prompt, std::vector<uint32_t>(s.resident.begin(), s.resident.begin() + s.pass_end), s.valid,
                          whole, false)
            : cache_.plan(prompt, s.resident, s.valid, whole, recompute_ ? on_grid : s.decoded || on_grid);
    // A drafter's row at a position may pair it with the id behind it: where the two texts part at the end of the rows
    // kept, the last of them is the old text's, and the prompt pass from a point further on does not write it again
    if (const uint32_t common = match(slot, prompt);
        plan.kind == PrefixCache::Plan::Restore && plan.restart > common && common != 0 && plan.kv_from == common) {
      release_plan();
      plan = cache_.plan(prompt, std::vector<uint32_t>(s.resident.begin(), s.resident.begin() + common - 1), true,
                         whole, false);
    }
    return plan;
  };
  const PrefixCache::Plan plan = make_plan();
  asked(s, prompt);
  if (plan.kind != PrefixCache::Plan::Continue) ++s.session;   // another session takes the place
  s.report.kind = plan.kind;
  s.report.restart = plan.restart;
  s.report.disk_entries = plan.disk_entries;
  s.report.disk_bytes = plan.disk_bytes;
  s.report.disk_ms = plan.disk_ms;
  s.report.plan_ms = ms_since(t_plan);
  const auto t_restore = std::chrono::steady_clock::now();
  if (plan.disk_entries != 0)
    std::print(stderr, "prefix: slot {:d} read {:d} entries ({:.1f} MB) back from disk in {:.1f} ms\n", slot,
               plan.disk_entries, plan.disk_bytes / 1e6, plan.disk_ms);
  s.valid = false;
  bool fills = false;   // the copies from host memory run on beside the other slots' steps
  try {
    if (plan.kind == PrefixCache::Plan::Cold) {
      engine_.reset(slot);
    } else if (plan.kind == PrefixCache::Plan::Restore) {
      // the rows on the card the prompt goes on from. Before the state's copies start: what the place waits for here
      // is an earlier restore of its own, never the copies of this one behind another place's on the card's list
      engine_.keep_pages(slot, std::min(plan.restart, plan.kv_from));
      fills = beside;
      engine_.restore_beside(slot, beside);
      engine_.load_state(slot, plan.state, plan.restart);
      // a whole block another slot's session holds on this card is shared (its page mapped, read-only
      // until one of them writes there) instead of copied in from host memory. The donor's ids must also agree on the
      // id after the block when the restore goes past it - the MTP head's KV row at the block's last position pairs
      // it with that id.
      uint32_t shared = 0, donor = 0;
      for (const auto& run : plan.kv) {
        const uint32_t blk = cache_.block();
        if (run.begin % blk == 0 && run.end - run.begin == blk) {
          const int d = donor_of(slot, prompt, run.end < plan.restart ? run.end + 1 : run.end);
          if (d >= 0 && engine_.share_page(slot, run.begin / blk, uint32_t(d))) {
            ++shared;
            donor = uint32_t(d);
            continue;
          }
        }
        engine_.load_kv(slot, run.begin, run.end, run.host);
        s.report.kv_bytes += engine_.kv_bytes(run.end - run.begin);
      }
      if (shared != 0)
        std::print(stderr, "prefix: slot {:d} shares {:d} KV pages with slot {:d} (no copy from host memory)\n", slot,
                   shared, donor);
      if (plan.head) engine_.load_head(slot, plan.head);   // the prompt's end: no pass
      engine_.restore_beside(slot, false);
    }
  } catch (...) {
    if (fills) {   // copies may still read the store's entries
      engine_.restore_beside(slot, false);
      drop_restore(slot);
    }
    cache_.on_card(slot, {}, 0);   // its pages are cut and its state is part written: the next prompt starts from none
    release_plan();
    throw;
  }
  if (fills) {
    s.filling = true;
    s.fills = t_restore;
    ++filling_;
  }
  release_plan();
  s.report.restore_ms = ms_since(t_restore);
  s.resident.assign(prompt.begin(), prompt.begin() + plan.restart);
  s.prompt = prompt;
  s.valid = true;
  s.decoded = false;
  s.pass_end = plan.restart;
  cache_.on_card(slot, s.resident, plan.restart);
  return plan.restart;
}

SlotCacheIface::Shared PrefixSlots::shared(uint32_t from, const std::vector<uint32_t>& prompt, uint32_t same) {
  const std::vector<uint32_t>& read = slots_.at(from).prompt;
  const uint32_t g = cache_.grid();
  same = uint32_t(std::mismatch(read.begin() + same, read.end(), prompt.begin() + same, prompt.end()).first - read.begin());
  return {.same = same, .at = same != 0 ? (same - 1) / g * g : 0};
}

void PrefixSlots::go_on(uint32_t slot, const std::vector<uint32_t>& prompt, uint32_t from, uint32_t at) {
  filled(slot);
  settle_ended();
  Slot& s = slots_.at(slot);
  s.report = {};
  s.left = false;
  forgo(s);
  asked(s, prompt);
  ++s.session;
  s.valid = false;
  const auto t0 = std::chrono::steady_clock::now();
  engine_.take_start(slot, from, at);
  s.report.kind = PrefixCache::Plan::Restore;
  s.report.restart = at;
  s.report.restore_ms = ms_since(t0);
  s.resident.assign(prompt.begin(), prompt.begin() + at);
  s.prompt = prompt;
  s.valid = true;
  s.decoded = false;
  s.pass_end = at;
  cache_.on_card(slot, s.resident, at);
}

uint32_t PrefixSlots::system_point(uint32_t slot, uint32_t system, uint32_t pass_end, bool first) {
  Slot& s = slots_.at(slot);
  const uint32_t at = prefill::system_end_point(system, cache_.block(), cache_.grid());
  const uint32_t has = uint32_t(s.resident.size());
  const bool again = cache_.used(s.prompt, at, /*other=*/has <= at);   // an earlier chat had this system prompt and these tools
  s.system_at = again || first ? prefill::system_point(at, has, pass_end, cache_.block(), cache_.grid()) : 0;
  s.system_first = s.system_at != 0 && !again;
  return s.system_at;
}

void* PrefixSlots::prompt_end(uint32_t slot, bool alone) {
  Slot& s = slots_.at(slot);
  const size_t bytes = engine_.head_bytes();
  s.whole = bytes != 0 && s.valid && (alone || s.again);
  if (!s.whole) return nullptr;
  s.head.resize(bytes);
  return s.head.data();
}

// a slot other than `slot` whose resident session holds prompt[0:upto] (-1: none).
int PrefixSlots::donor_of(uint32_t slot, const std::vector<uint32_t>& prompt, uint32_t upto) const {
  for (uint32_t q = 0; q < slots_.size(); ++q) {
    const Slot& k = slots_[q];
    // recompute_answers: a page the prompt pass wrote, not decode
    if (q == slot || !k.valid || k.filling || k.resident.size() < upto || prompt.size() < upto ||
        (recompute_ && k.pass_end < upto))
      continue;
    if (engine_.copy_of(q) != engine_.copy_of(slot)) continue;   // pages never cross copies
    if (std::equal(prompt.begin(), prompt.begin() + upto, k.resident.begin())) return int(q);
  }
  return -1;
}

void PrefixSlots::prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) {
  Slot& s = slots_.at(slot);
  if (!s.valid) return;
  s.resident.assign(s.prompt.begin(), s.prompt.begin() + end);
  s.pass_end = end;
  const uint32_t g = cache_.grid();
  // a block end, the grid point, the end of the system prompt and tools, --prefix-split-last's prompt end (len - 1,
  // restored there wherever it sits), and the prompt's end with its head image (prompt_end); without one a prompt end
  // off the grid is never a restore point, so it is not stored
  const bool split_end = last && end != s.prompt.size(), head = s.whole && end == s.prompt.size();
  if (end % cache_.block() == 0 || end == prefill::restore_grid_point(pass_end, g) || end == s.system_at || split_end || head ||
      std::ranges::contains(s.kept_at, end))
    store(slot, end, split_end && !recompute_, /*request_end=*/false, head);
}

void PrefixSlots::passing(uint32_t slot, uint32_t end, uint32_t pass_end) {
  passing_ = true;
  try {
    prefilled(slot, end, false, pass_end);
  } catch (...) {
    passing_ = false;
    throw;
  }
  passing_ = false;
}

void PrefixSlots::fed(uint32_t slot, uint32_t id) {
  Slot& s = slots_.at(slot);
  if (s.valid) {
    s.resident.push_back(id);
    s.decoded = true;
  }
}

void PrefixSlots::end(uint32_t slot) {
  filled(slot);
  Slot& s = slots_.at(slot);
  if (std::exchange(s.system_first, false)) cache_.spare(s.prompt, s.system_at);
  if (!s.valid) return;
  const uint32_t pos = engine_.pos(slot);   // the engine's pos is the truth
  if (s.resident.size() > pos) s.resident.resize(pos);
  if (s.resident.size() != pos) {
    std::print(stderr, "prefix cache: slot {:d}'s request end not stored: the cache saw {:d} ids, the slot holds {:d}\n",
               slot, s.resident.size(), pos);
    s.valid = false;
    return;
  }
  if (recompute_ && s.decoded) return;   // the prompt pass's snapshots are stored already; decode's rows never are
  store(slot, pos, s.decoded, /*request_end=*/true);
  if (s.owed == 0 && (open_.empty() || open_.back().copies.slot != slot)) stored(slot, pos);   // else close() says it
}

void PrefixSlots::settle() {
  try {
    if (!open_.empty() || !last_.empty()) engine_.save_wait();
  } catch (const std::exception&) {   // settle_ended() says it
  }
  settle_ended();
}

bool PrefixSlots::settling() {
  return !open_.empty() || !last_.empty() || dropping_ ||
         std::ranges::any_of(parked_, [&](const auto& p) { return run(p.second.copies); }) ||
         std::ranges::any_of(slots_, [](const Slot& s) { return s.owed != 0; });
}

void PrefixSlots::settle_ended() {
  // In their order: an entry may stand on the blocks of one stored before it.
  while (!open_.empty()) {
    const Copies& c = open_.front().copies;
    bool whole = false;
    try {
      const PlaceEngine::Saves now = engine_.saves_ended(c.slot, c.after, c.upto);
      if (now == PlaceEngine::Saves::Run) break;
      whole = now == PlaceEngine::Saves::Whole && !open_.front().failed;
      if (!whole) leave_out();
    } catch (const std::exception& e) {
      std::print(stderr, "prefix cache: a snapshot was not stored: {}\n", e.what());
      if (slots_[c.slot].session == open_.front().session) slots_[c.slot].valid = false;   // (another chat's session stays)
    }
    Open o = std::move(open_.front());
    open_.pop_front();
    close(std::move(o), whole);
  }
  if (dropping_ && engine_.restores_dropped()) {
    dropping_ = false;
    release_plan();
  }
  if (!dropping_)
    std::erase_if(last_, [&](Last& l) {
      if (run(l.copies)) return false;
      cache_.free_aside(&l.aside);
      return true;
    });
  for (uint32_t slot = 0; slot < slots_.size(); ++slot) late(slot);
  say_left();
}

void PrefixSlots::close(Open o, bool whole) {
  whole ? cache_.commit(o.entries, /*past_queue=*/!o.request_end) : cache_.discard(o.entries);
  if (whole && o.keep) keep(o.ids, o.end);
  release_plan();
  if (whole && o.request_end && slots_[o.copies.slot].session == o.session) stored(o.copies.slot, o.end);
}

void PrefixSlots::leave_out() {
  if (left_++ == 0) since_ = std::chrono::steady_clock::now();
  ++left_all_;
}

// The state owed is not saved any more.
void PrefixSlots::forgo(Slot& s) {
  if (std::exchange(s.owed, 0) != 0) leave_out();
}

// One line for all of a while: they come many at a time.
void PrefixSlots::say_left() {
  if (left_ == 0 || std::chrono::steady_clock::now() - since_ < std::chrono::seconds(2)) return;
  std::print(stderr, "prefix cache: {:d} snapshots left out, the host memory took the copies before them too slowly; their chats "
                     "restore at an earlier point\n", std::exchange(left_, 0u));
}

bool PrefixSlots::run(const Copies& c) {
  try {
    return engine_.saves_ended(c.slot, c.after, c.upto) == PlaceEngine::Saves::Run;
  } catch (const std::exception&) {   // ended, whatever became of them
    return false;
  }
}

void PrefixSlots::late(uint32_t slot) {
  Slot& s = slots_[slot];
  if (s.owed == 0) return;
  if (!s.valid || s.filling || s.resident.size() != s.owed || engine_.pos(slot) != s.owed) {
    s.owed = 0;
    return;
  }
  if (!engine_.save_room(slot)) return;
  const uint32_t end = std::exchange(s.owed, 0);
  try {
    store(slot, end, s.decoded, /*request_end=*/true);
  } catch (const std::exception& e) {
    std::print(stderr, "prefix cache: slot {:d}'s request end was not stored: {}\n", slot, e.what());
  }
}

// `ids`' entries up to `end` are held (PrefixCache::keep) as an evicted session's.
void PrefixSlots::keep(const std::vector<uint32_t>& ids, uint32_t end, uint32_t* restore_at) {
  if (const uint64_t h = cache_.keep(ids, end, restore_at); h != 0) held_.push_back({ids, h});
  if (held_.size() > slots_.size()) {   // bounded: as many held sessions as slots, the oldest let go first
    cache_.unkeep(held_.front().handle);
    held_.pop_front();
  }
}

void PrefixSlots::stored(uint32_t slot, uint32_t pos) const {
  const Slot& s = slots_.at(slot);
  if (!s.valid || s.resident.size() < pos) return;
  bool snap = false;
  const uint32_t blocks = cache_.holds(s.resident, pos, &snap);
  if (!snap)   // a store that did not fit (or no store at all): say so, a later turn will prefill again
    std::print(stderr, "prefix cache: slot {:d}'s request end ({:d} ids) not stored: {:d} of its {:d} blocks and no "
                       "snapshot; the store has {:d} entries, {:.2f} of {:.2f} GB\n",
               slot, pos, blocks, pos / cache_.block(), cache_.entries(), cache_.bytes_used() / 1e9,
               cache_.budget() / 1e9);
}

void PrefixSlots::fail(uint32_t slot) {
  Slot& s = slots_.at(slot);
  if (std::exchange(s.filling, false)) {   // nobody waits for the rest of its restore
    --filling_;
    drop_restore(slot);
    if (s.aside.state) last_.push_back({std::exchange(s.aside, {}), {.slot = slot}});
    release_plan();
  }
  s.valid = false;
  s.owed = 0;
  cache_.on_card(slot, {}, 0);
}

uint32_t PrefixSlots::evict(uint32_t slot, uint32_t upto) {
  filled(slot);
  settle_ended();   // the entries of copies that have ended may make room; the others run on
  Slot& s = slots_.at(slot);
  uint32_t restore_at = 0;
  to_store(slot);   // it may come back
  // Given up for a request that continues only resident[0:upto): that request restores at once (begin pins what it
  // restores) and nothing past upto is ever restored by a prompt that ends before it (a recurrent state does not
  // rewind) - held, the session's end would only push out the snapshots other prompts restore from.
  if (s.valid && upto >= s.resident.size()) {
    bool snap = false;
    const uint32_t blocks = cache_.holds(s.resident, uint32_t(s.resident.size()), &snap);
    // a prompt whose reading stopped between two snapshots goes on from the last one
    const uint32_t end = snap || s.decoded ? uint32_t(s.resident.size()) : cache_.restores(s.resident).at;
    const auto open = std::ranges::find_if(open_.rbegin(), open_.rend(), [&](const Open& o) {
      return o.copies.slot == slot && o.session == s.session && o.request_end && o.end == s.resident.size() && o.entries.state && !o.failed;
    });
    if (open != open_.rend()) {   // still on its way there: held once it has come
      open->keep = true;
      restore_at = open->end;
    } else {
      keep(s.resident, end, &restore_at);
    }
    if (restore_at == 0) {   // what the store has of it instead
      std::print(stderr, "prefix cache: slot {:d}'s session ({:d} ids): {:d} of its {:d} blocks stored, no snapshot at "
                         "its end; the store has {:d} entries, {:.2f} of {:.2f} GB\n",
                 slot, s.resident.size(), blocks, s.resident.size() / cache_.block(), cache_.entries(),
                 cache_.bytes_used() / 1e9, cache_.budget() / 1e9);
    }
  }
  s.valid = false;
  forgo(s);
  ++s.session;
  cache_.on_card(slot, {}, 0);
  return restore_at;
}

// A request of another chat, one that is not the session's next turn (turn_from), takes the slot: the session may
// come back.
void PrefixSlots::leaving(uint32_t slot, uint32_t upto) {
  filled(slot);
  settle_ended();   // the entries of copies that have ended may make room
  if (upto < turn_from(slot)) to_store(slot);
  slots_.at(slot).left = true;
}

bool PrefixSlots::vacating(uint32_t slot, uint32_t upto) {
  settle_ended();
  // the place's own copies alone: another chat's may run on, also those that were started before
  const auto reads = [&] {
    return std::ranges::any_of(open_, [&](const Open& o) {
      return o.copies.slot == slot && engine_.saves_read(slot, o.copies.after, o.copies.upto);
    });
  };
  if (!reads() && slots_.at(slot).valid && upto < turn_from(slot)) to_store(slot);
  return (reads() || (slots_[slot].owed != 0 && upto < turn_from(slot))) && moves(slot);
}

bool PrefixSlots::coming(uint32_t slot, const std::vector<uint32_t>& prompt) {
  settle_ended();
  uint32_t reach = 0;
  bool moving = false;
  for (const Open& o : open_) {
    const Slot& from = slots_[o.copies.slot];
    const std::vector<uint32_t>& line = from.session == o.session ? from.resident : o.ids;
    const size_t n = std::min({line.size(), prompt.size(), size_t(o.end)});
    uint32_t lcp = 0;
    while (lcp < n && prompt[lcp] == line[lcp]) ++lcp;
    if (lcp < o.end || o.end <= reach || !o.entries.state) continue;   // it restores at its end alone
    reach = o.end;
    moving = moves(o.copies.slot);
  }
  if (!moving) return false;
  const uint32_t here = match(slot, prompt);
  const uint32_t has = std::max(here == held(slot) ? here : 0, cache_.restores(prompt).at);
  return reach >= uint64_t(has) + cache_.block() / 4;   // what a system prompt's end is worth a point for (prefill::system_point)
}

PrefixSlots::~PrefixSlots() {
  for (uint32_t slot = 0; slot < slots_.size(); ++slot) fail(slot);
  for (auto& [handle, p] : parked_) last_.push_back({std::move(p.aside), p.copies});
  while (dropping_ && !engine_.restores_dropped()) std::this_thread::sleep_for(std::chrono::microseconds(200));
  settle();
}

bool PrefixSlots::park_waits(uint32_t slot) {
  return !slots_.at(slot).filling && !engine_.save_room(slot) && moves(slot);
}

uint64_t PrefixSlots::park(uint32_t slot) {
  settle_ended();
  Slot& s = slots_.at(slot);
  Away p;
  p.pos = engine_.pos(slot);   // the engine's pos is the truth
  if (unparking(slot)) {       // what it is made of is still there
    s.filling = false;
    --filling_;
    drop_restore(slot);
    p.aside = std::exchange(s.aside, {});
    p.copies.slot = slot;
  } else {
    if (cache_.aside_bytes(p.pos) > cache_.budget() || !engine_.save_room(slot)) return 0;
    while (!cache_.set_aside(p.pos, &p.aside)) {   // the idle sessions held (evict) make room, the oldest first
      if (held_.empty()) return 0;
      cache_.unkeep(held_.front().handle);
      held_.pop_front();
    }
    p.copies = {.slot = slot, .after = engine_.saves(slot)};
    try {
      engine_.save_state(slot, p.aside.state);
      for (const PrefixCache::Piece& k : p.aside.kv) engine_.save_kv(slot, k.begin, k.end, k.host);
    } catch (...) {   // copies may run: their memory is free once they have ended
      p.copies.upto = engine_.saves(slot);
      last_.push_back({std::move(p.aside), p.copies});
      throw;
    }
    p.copies.upto = engine_.saves(slot);
  }
  p.slot = std::move(s);
  s = {};
  cache_.on_card(slot, {}, 0);
  if (p.slot.resident.size() > p.pos) p.slot.resident.resize(p.pos);
  if (p.slot.resident.size() != p.pos) p.slot.valid = false;
  parked_.emplace(++next_park_, std::move(p));
  release_plan();
  return next_park_;
}

SlotCacheIface::Parked PrefixSlots::parked(uint64_t handle) {
  const Copies& c = parked_.at(handle).copies;
  try {
    switch (engine_.saves_ended(c.slot, c.after, c.upto)) {
      case PlaceEngine::Saves::Run: return Parked::Coming;
      case PlaceEngine::Saves::Whole: return Parked::Whole;
      case PlaceEngine::Saves::Left: break;
    }
  } catch (const std::exception& e) {
    std::print(stderr, "prefix cache: a paused request's session was not saved: {}\n", e.what());
  }
  return Parked::Lost;
}

// Of a session whose copies have ended (parked). Its memory is free once the slot is filled.
void PrefixSlots::unpark(uint32_t slot, uint64_t handle) {
  filled(slot);
  settle_ended();
  Away p = std::move(parked_.extract(handle).mapped());
  Slot& s = slots_.at(slot);
  s.valid = false;
  s.owed = 0;
  engine_.restore_beside(slot, true);
  try {
    engine_.reset(slot);
    engine_.load_state(slot, p.aside.state, p.pos);
    for (const PrefixCache::Piece& k : p.aside.kv) engine_.load_kv(slot, k.begin, k.end, k.host);
  } catch (...) {
    engine_.restore_beside(slot, false);
    drop_restore(slot);
    last_.push_back({std::move(p.aside), {.slot = slot}});
    throw;
  }
  engine_.restore_beside(slot, false);
  const uint64_t session = s.session + 1;
  s = std::move(p.slot);
  s.session = session;
  s.aside = std::move(p.aside);
  s.filling = true;
  s.fills = std::chrono::steady_clock::now();
  ++filling_;
}

void PrefixSlots::drop_restore(uint32_t slot) {
  engine_.restore_drop(slot);
  dropping_ = true;
}

void PrefixSlots::drop(uint64_t handle) {
  const auto it = parked_.find(handle);
  if (it == parked_.end()) return;
  last_.push_back({std::move(it->second.aside), it->second.copies});
  parked_.erase(it);
  settle_ended();
}

void PrefixSlots::ease() {
  if (!cache_.ease() || held_.empty()) return;
  cache_.unkeep(held_.front().handle);   // the idle session held longest: the next look may drop it
  held_.pop_front();
}

uint32_t PrefixSlots::held(uint32_t slot) {
  const Slot& s = slots_.at(slot);
  return s.valid ? static_cast<uint32_t>(s.resident.size()) : 0;
}

uint32_t PrefixSlots::turn_from(uint32_t slot) {
  const Slot& s = slots_.at(slot);
  if (!s.valid) return 0;
  const uint32_t at = uint32_t(prefill::restore_grid_point(s.pass_end, engine_.restore_grid()));
  return std::min(at != 0 ? at : s.pass_end, uint32_t(s.resident.size()));
}

// Where a full store took the memory of the session's blocks while the card held their rows (PrefixCache::on_card),
// nothing of it restores once the card holds them no more: the rows go to the store first. The copies run beside the
// next steps: the engine keeps the rows they read as they are until the cards have read them (their pages are handed out after
// that), and a request that needs the place or the pages waits in the queue meanwhile (vacating).
void PrefixSlots::to_store(uint32_t slot) {
  Slot& s = slots_.at(slot);
  // recompute_answers: the prompt pass's rows alone
  const uint32_t end = recompute_ && s.decoded ? s.pass_end : uint32_t(s.resident.size());
  if (!s.valid || !cache_.hollow_line(s.resident, end)) return;
  try {
    store(slot, end, s.decoded, /*request_end=*/true, /*head=*/false, /*fill=*/true);
  } catch (const std::exception& e) {
    std::print(stderr, "prefix cache: slot {:d}'s rows did not go to the store before its session left the card: {}\n",
               slot, e.what());
  }
}

void PrefixSlots::store(uint32_t slot, uint32_t end, bool anywhere, bool request_end, bool head, bool fill) {
  Slot& s = slots_.at(slot);
  const auto t0 = std::chrono::steady_clock::now();
  Open o{.end = end, .request_end = request_end, .session = s.session, .copies = {.slot = slot, .after = engine_.saves(slot)}};
  const auto on_its_way = [&] {
    o.copies.upto = engine_.saves(slot);
    // a request end's line is kept: the session may have left the place when the next prompt asks
    if (request_end) o.ids.assign(s.resident.begin(), s.resident.begin() + end);
    open_.push_back(std::move(o));
  };
  try {
    bool rows_only = end < s.resident.size();   // the state is the session's end's
    if (!rows_only && !engine_.save_room(slot)) {
      bool there = false;
      (void)cache_.holds(s.resident, end, &there);
      if (!there) {   // the rows alone, and the state of a request's end once it finds room while the card has it
        rows_only = true;
        if (request_end) s.owed = end;
        else leave_out();
      }
    }
    o.entries = cache_.reserve(s.resident, end, end % cache_.block() == 0, head, anywhere, fill, rows_only);
    PrefixCache::Slot& r = o.entries;
    if (fill && !r.kv.empty())
      std::print(stderr, "prefix cache: slot {:d}'s session leaves the card: the rows of {:d} blocks ({:.1f} MB) go to "
                         "the store first\n", slot, r.kv.size(), r.kv.size() * engine_.kv_bytes(cache_.block()) / 1e6);
    cache_.on_card(slot, s.resident, end);   // the card holds these rows
    if (!r.empty()) {
      if (r.state) passing_ ? engine_.save_snapshot(slot, end, r.state) : engine_.save_state(slot, r.state);
      if (r.head) engine_.save_head(slot, std::move(s.head), r.head);
      for (const auto& p : r.kv) engine_.save_kv(slot, p.begin, p.end, p.host);
      on_its_way();
    }
  } catch (...) {   // copies of this one may run: nothing is freed before they end
    o.failed = true;
    s.valid = false;
    if (!o.entries.empty()) on_its_way();
    release_plan();
    throw;
  }
  release_plan();   // with copies open close() does
  s.report.store_ms += ms_since(t0);
}

// ---- a place given away ---------------------------------------------------------------------

GivenAway give_away(PlaceEngine& engine, SlotCacheIface* cache, uint32_t slot, uint32_t continues, bool grant,
                    bool rows_stay) {
  if (grant && cache) {
    cache->leaving(slot, continues);
    if (continues >= cache->held(slot)) return {};                                   // the session's next turn
    if (rows_stay && continues != 0) {   // cut behind what it continues
      engine.keep_pages(slot, continues);
      return {};
    }
  }
  // the cache first: it may copy the session's rows before they go. The slot's next grant plans anew.
  GivenAway g{true, cache ? cache->evict(slot, continues) : 0};
  engine.reset(slot);
  return g;
}

}  // namespace mqb::mnemosyne
