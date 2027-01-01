// The crossing between the cards and the module of the small test family's kernels (small_kernels.h).
#include "model/small_family/small_kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>

#include "l0/kernel.h"
#include "mqb/fiber/ubers_meer_mailbox.h"

namespace small {
namespace {
constexpr uint32_t kGivenUp = UINT32_MAX;   // in the round's place: the reader's bound of polls has passed
std::atomic<uint32_t> to_lose{0};
// A landing holds two rounds in turn: a card sends one while another may still read the one before, and the one after
// only once it has read what that card sent behind reading it.
uint8_t* turn(uint8_t* landing, uint32_t round) { return landing + round % 2 * (4 * size_t(kMaxRows + 1)); }

// send(partial, landing of another card, that card's place in the counters): the rows, then the round behind them
bool send_rows(const ze_null::Launch& l) {
  const uint32_t round = get<uint32_t>(l.ptr(2)) + 1;
  uint8_t* const at = turn(l.ptr(1), round);
  const bool lost = to_lose != 0 && --to_lose == 0;
  if (!lost) put(at, get<std::array<uint32_t, kMaxRows>>(l.ptr(0)));
  put(at + 4 * kMaxRows, lost ? kGivenUp : round);
  put(l.ptr(2), round);
  return true;
}
// take(partial, landing, the sending card's place in the counters, the card's failure words): waits for the round,
// then adds the rows; a reader that has polled long enough says so and ends
bool take_rows(const ze_null::Launch& l) {
  const uint32_t round = get<uint32_t>(l.ptr(2)) + 1;
  uint8_t* const at = turn(l.ptr(1), round);
  const uint32_t there = get<uint32_t>(at + 4 * kMaxRows);
  if (there == kGivenUp) return put(l.ptr(3) + 4 * mqb::fiber::tp::kStatus, uint32_t(mqb::fiber::tp::kTimeout)), true;
  if (there != round) return false;
  auto sum = get<std::array<uint32_t, kMaxRows>>(l.ptr(0));
  const auto sent = get<std::array<uint32_t, kMaxRows>>(at);
  for (uint32_t i = 0; i < kMaxRows; ++i) sum[i] += sent[i];
  put(l.ptr(0), sum);
  put(l.ptr(2), round);
  return true;
}
// The same two over a box of words that are each their own flag, as kernels/cards/mail.h crosses: an empty place is 0, the
// reader waits for a word in every place and empties them, and no round stands with them. A reader whose card holds a
// failure waits for nothing.
constexpr uint64_t kWord = uint64_t(1) << 32, kLate = uint64_t(1) << 33;   // a row's bits behind it; in a place: given up
using Words = std::array<uint64_t, kMaxRows>;
uint8_t* box_turn(uint8_t* landing, uint32_t round) { return landing + round % 2 * sizeof(Words); }
std::atomic<bool> reader_first{false};
std::atomic<uint32_t> to_slow{0}, slow_ms{0};
Pause slow;
bool send_words(const ze_null::Launch& l) {
  if (l.card == 0 && to_slow != 0) {
    if (!slow.over(l, slow_ms)) return false;
    --to_slow;
  }
  const uint32_t round = get<uint32_t>(l.ptr(2)) + 1;
  uint8_t* const at = box_turn(l.ptr(1), round);
  if (reader_first && std::ranges::any_of(get<Words>(at), [](uint64_t w) { return w != 0; })) return false;
  const bool lost = to_lose != 0 && --to_lose == 0;
  const auto rows = get<std::array<uint32_t, kMaxRows>>(l.ptr(0));
  Words words;
  for (uint32_t i = 0; i < kMaxRows; ++i) words[i] = lost ? kLate : kWord | rows[i];
  put(at, words);
  put(l.ptr(2), round);
  return true;
}
bool take_words(const ze_null::Launch& l) {
  const uint32_t round = get<uint32_t>(l.ptr(2)) + 1;
  uint8_t *const at = box_turn(l.ptr(1), round), *const status = l.ptr(3) + 4 * mqb::fiber::tp::kStatus;
  const Words words = get<Words>(at);
  const bool failed = get<uint32_t>(status) != mqb::fiber::tp::kOk;
  if (!failed && std::ranges::contains(words, uint64_t(0))) return false;
  if (!failed && std::ranges::contains(words, kLate)) put(status, uint32_t(mqb::fiber::tp::kTimeout));
  auto sum = get<std::array<uint32_t, kMaxRows>>(l.ptr(0));
  for (uint32_t i = 0; i < kMaxRows; ++i) sum[i] += uint32_t(words[i]);
  put(l.ptr(0), sum);
  put(at, Words{});
  put(l.ptr(2), round);
  return true;
}
void launch(l0::Module& m, l0::CmdList& into, const char* entry, void* partial, void* landing, void* counter,
            void* state) {
  l0::Kernel k = m.kernel(entry);
  k.group_size(16);
  k.arg_ptr(0, partial);
  k.arg_ptr(1, landing);
  k.arg_ptr(2, counter);
  if (state) k.arg_ptr(3, state);
  into.launch(k, 1);
}
}  // namespace

// The counters: one a card at the other end, in the order of the landings.
void send(l0::Module& m, l0::CmdList& into, void* partial, const model::CardSeat::Landing& l) {
  for (uint32_t k = 0; k < l.out.size(); ++k)
    launch(m, into, "small_send", partial, l.out[k], static_cast<uint8_t*>(l.send_ctr) + 4 * k, nullptr);
}
void take(l0::Module& m, l0::CmdList& into, void* partial, const model::CardSeat::Landing& l) {
  for (uint32_t k = 0; k < l.in.size(); ++k)
    launch(m, into, "small_take", partial, l.in[k], static_cast<uint8_t*>(l.take_ctr) + 4 * k, l.state);
}
void lose_send(uint32_t nth) {
  reader_first = false;   // a reader that has given up empties its box before the words come
  to_lose = nth;
}
uint32_t sends_to_lose() { return to_lose; }
void slow_sends(uint32_t n, uint32_t ms) { slow_ms = ms, to_slow = n; }
uint32_t sends_to_slow() { return to_slow; }
bool Pause::over(const ze_null::Launch& l, uint32_t ms) {
  uint32_t none = 0;
  if (at_.compare_exchange_strong(none, 1))
    std::thread([this, ms, p = l.ptr(0)] {
      std::this_thread::sleep_for(std::chrono::milliseconds(ms));
      at_ = 2;
      uint8_t same = 0;   // a write has every list that stands asked again
      ze_null::read(p, &same, 1);
      ze_null::write(p, &same, 1);
    }).detach();
  uint32_t done = 2;
  return at_.compare_exchange_strong(done, 0);
}
void crossing_kernels(bool words) {
  ze_null::kernel("small_send", words ? send_words : send_rows);
  ze_null::kernel("small_take", words ? take_words : take_rows);
}
void leave_words(void* landing) {
  reader_first = true;
  Words old;
  old.fill(kWord | 0x5EEDu);
  for (uint32_t turn : {0u, 1u}) put(box_turn(static_cast<uint8_t*>(landing), turn), old);
}

std::string module_file() {
  const auto dir = std::filesystem::temp_directory_path() / "small_family";
  std::filesystem::create_directories(dir);
  for (const char* file : {"small.bin", "support_scratch_reserve.bin"})   // the second: what a context loads before the first
    if (!std::filesystem::exists(dir / file)) std::ofstream(dir / file) << "small family";
  return (dir / "small.bin").string();
}

}  // namespace small
