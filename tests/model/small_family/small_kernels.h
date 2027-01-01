#pragma once
// What the small test family and its drafter compute with, and how their kernels in host code reach card memory: the
// model's arithmetic, one value at a time, the rows that cross between the cards, and the module that
// names the kernels.
#include <array>
#include <atomic>
#include <cstdint>
#include <span>
#include <string>

#include "l0/cmdlist.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/model_family.h"
#include "model/small_family/small_family.h"

namespace small {

// --- the arithmetic ------------------------------------------------------------------------------------------------

constexpr uint32_t embed(uint32_t id) { return id * 0x9E3779B1u + 0x7F4A7C15u; }
// A K/V row's part of one head. Its low six bits are the row's id in another form, so that a row names its id on every
// card and at both widths.
constexpr uint32_t key_of(uint32_t x, uint32_t head, uint32_t width) {
  const uint32_t k = ((x >> 3) * (2 * head + 3) ^ (x >> 17)) << 6 | ((x + 5 * head) & 63u);
  return width == 1 ? k & 0xFFu : k;
}
constexpr uint32_t id_of(uint32_t key, uint32_t head) {
  uint32_t id = 0;
  while (((embed(id) + 5 * head) ^ key) & 63u) ++id;
  return id;
}
static_assert(id_of(key_of(embed(17), 3, 1), 3) == 17 && id_of(key_of(embed(63), 0, 4), 0) == 63);
constexpr uint32_t attend(uint32_t key, uint32_t pos, uint32_t head) { return key * (2 * pos + 1 + head); }
constexpr uint32_t head_state(uint32_t g, uint32_t x, uint32_t head) { return g * 3 + x + head; }
constexpr uint32_t recur(uint32_t s, uint32_t x) { return s * 5 + x; }
constexpr float logit(uint32_t x, uint32_t s, uint32_t id) {
  uint32_t v = (x ^ s * 0x85EBCA6Bu) + id * 0xC2B2AE35u;
  v = (v ^ v >> 15) * 0x27D4EB2Fu;
  return float((v ^ v >> 13) >> 8);
}
constexpr uint32_t width_of(model::KvForm kv) { return kv == model::KvForm::Int8 ? 1 : 4; }
// The routed experts over a row's embedding x, layers of them beside each other: two of a layer's sixteen by x and the layer's
// word, and one more for every row, each a sum over an inner width that lies on the cards as small_experts.h says.
constexpr uint32_t kExpertLayers = 5, kExperts = 16, kChosen = 2, kSlots = kChosen + 1, kInner = 4;
constexpr uint32_t word_of(uint32_t layer) { return layer * 0x51ED270Bu; }
constexpr uint32_t up_of(uint32_t layer, uint32_t e, uint32_t i) { return ((layer * kSlots * kExperts + e) * 0x9E3779B1u + i * 0x85EBCA6Bu) | 1u; }
constexpr uint32_t down_of(uint32_t layer, uint32_t e, uint32_t i) { return (layer * kSlots * kExperts + e) * 0xC2B2AE35u ^ i * 0x27D4EB2Fu; }
constexpr std::array<uint32_t, kChosen> chosen_by(uint32_t x, uint32_t word) {
  const uint32_t a = (x + word) >> 7 & 15;
  return {a, (a + 1 + ((x + word) >> 13) % 15) & 15};
}
constexpr uint32_t experts_of(uint32_t x) {
  uint32_t sum = 0;
  for (uint32_t l = 0; l < kExpertLayers; ++l)
    for (const uint32_t e : {chosen_by(x, word_of(l))[0], chosen_by(x, word_of(l))[1], kExperts})
      for (uint32_t i = 0; i < kInner; ++i) sum += (x * up_of(l, e, i)) ^ down_of(l, e, i);
  return sum;
}
// What a row is off by where a prompt's int8 pass multiplies `kinds` in int8.
constexpr uint32_t int8_part(uint32_t x, model::Forms<model::ProductKind> kinds) {
  return (kinds.has(model::ProductKind::MixerIn) ? (x >> 9 & 3) + 1 : 0) + (kinds.has(model::ProductKind::Experts) ? (x >> 11 & 3) + 5 : 0);
}
struct Hidden {   // behind the last id of a history: what the head reads, and what the first layer read
  uint32_t x = 0, s = 0, in = 0;
};
class Walk {   // the model over a history, a row at a time
 public:
  explicit Walk(uint32_t width, uint32_t read = 0, model::Forms<model::ProductKind> kinds = {}) : width_(width), read_(read), kinds_(kinds) {}
  const Hidden& next(uint32_t id) {
    out_.in = embed(id);
    out_.x = out_.in + experts_of(out_.in);
    for (uint32_t h = 0; h < kHeads; ++h) {
      sum_[h] += attend(key_of(out_.in, h, width_), at_, h);
      g_[h] = head_state(g_[h], out_.in, h);
      out_.x += sum_[h] + g_[h];
    }
    if (at_ < read_) out_.x += int8_part(out_.in, kinds_);
    out_.s = recur(out_.s, out_.x);
    ++at_;
    return out_;
  }
  const Hidden& now() const { return out_; }

 private:
  uint32_t width_, read_, at_ = 0;
  model::Forms<model::ProductKind> kinds_;
  Hidden out_{};
  std::array<uint32_t, kHeads> g_{}, sum_{};
};
inline Hidden hidden_of(std::span<const uint32_t> history, uint32_t width, uint32_t read = 0, model::Forms<model::ProductKind> kinds = {}) {
  Walk w(width, read, kinds);
  for (uint32_t id : history) w.next(id);
  return w.now();
}
using Tap = std::array<uint32_t, 2>;   // a row's two slots

// --- card memory from a kernel ---------------------------------------------------------------------------------------

template <class T>
T get(const uint8_t* p) {
  T v;
  ze_null::read(p, &v, sizeof v);
  return v;
}
template <class T>
void put(uint8_t* p, const T& v) {
  ze_null::write(p, &v, sizeof v);
}

// --- the crossing ----------------------------------------------------------------------------------------------------

// The rows of `partial` ([kMaxRows] words) to every other card, and theirs added to it, over landing `l`: a launch a
// card each way. A card that sends to nobody (one card) records nothing.
void send(l0::Module& m, l0::CmdList& into, void* partial, const model::CardSeat::Landing& l);
void take(l0::Module& m, l0::CmdList& into, void* partial, const model::CardSeat::Landing& l);
void crossing_kernels(bool words);   // gives the stand-in driver the two; `words`: Options::word_boxes
// Old words in both turns of a landing of Options::word_boxes, while nothing runs. From then on a card sends into a box once
// it is empty: a reader is there before the sender, which is the order an old word harms.
void leave_words(void* landing);
// Whether `ms` milliseconds have passed since a launch first asked, for a kernel that lets its list stand so long.
class Pause {
 public:
  bool over(const ze_null::Launch& l, uint32_t ms);

 private:
  std::atomic<uint32_t> at_{0};   // 0: nobody asked; 1: it runs; 2: it is over
};

std::string module_file();   // the file of the kernels' module: the stand-in compiles nothing, any bytes are a binary

}  // namespace small
