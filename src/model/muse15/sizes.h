#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "model/muse15/muse15.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/mnemosyne/pool_rows.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/prefill_chunks.h"
#include "mqb/serve/second_forms.h"

// Muse Glimmer 1.5's measures that more than one of its parts reads: the rings, the global layers' key blocks and
// pages, the prompt pass's rows and the bf16 weight copies. Host only.
namespace model::muse {

inline constexpr uint32_t kRing = 8192;
inline constexpr uint32_t kRingKeep = 2047;       // sliding window 2048 includes the query -> 2047 past keys kept
inline constexpr uint32_t kSlidingTgt = 34;
inline constexpr uint32_t kFullTgt = 128;         // a global row's most key blocks (attention/step_fp32.cl's TGT) ...
inline constexpr uint32_t kFullBlockMin = 128;    // ... and its shortest block, in keys (BLK_MIN)
inline constexpr uint32_t kPrefillChunk = 4096;
// Whether a unit's partial sums cross between the `cards` sharing the copy as int8 rows: the model's settings for the
// pass, or B70_TP_I8_SUMS (int8 rows need the build's pack and sum of the model's rows).
inline bool tp_sums_int8(uint32_t cards, bool pf_w4a8) {
  return mqb::fiber::UbersMeerFiber::sums_int8(model::kMuse15.prompt.exchange, cards, pf_w4a8);
}
inline constexpr uint32_t kDflashM = 16;
inline constexpr uint32_t kDflashRing = 2048;
// The layers whose outputs its drafter reads.
inline constexpr std::span<const uint32_t> kTaps = model::kMuse15.taps(model::DrafterKind::DFlash2);

// A step's mailbox for the all-reduce of 16 rows: 2 slots x 16 rows x hidden fp32, and its (hidden / 256 x 16) counters.
inline constexpr size_t tp_mail_bytes(uint32_t hidden) { return size_t(2) * kDflashM * hidden * 4; }
inline constexpr size_t tp_ctr_bytes(uint32_t hidden) { return size_t(hidden / 256) * kDflashM * 4; }

// The most rows a prompt call reads behind a snapshot point inside it, the grid point near the prompt's end.
inline constexpr uint32_t kSnapRows = mqb::prefill::kRestoreGrid + mqb::prefill::kGridMargin;

// l0-int8 without --deterministic: a chunk of at most this many rows, 4,096 positions deep or more, reads the global
// layers' keys in spans cut from its own length and depth, so its rows round as no wider chunk's do. The settings'
// value for the number of cards (prompt.cut, the int8 pass's `whole`), which the cut holds a run together by.
inline constexpr uint32_t split_rows(uint32_t tp_world) { return model::kMuse15.prompt.cut.at(tp_world).l0_int8.whole; }
static_assert(std::ranges::all_of(model::kMuse15.cards(), [](uint32_t cards) {
                const model::KeySpans* const spans = model::kMuse15.prompt.key_spans ? model::kMuse15.prompt.key_spans->find(cards) : nullptr;
                return !spans || spans->rows == split_rows(cards);
              }), "a run that reads in spans rounds by its rows: the cut must keep every such run whole");
// `l0` chunks of up to this many rows (the settings' prompt.direct_rows) multiply straight from the packed weights;
// longer ones unpack each weight to bf16 first, the same bits.
inline constexpr uint32_t direct_rows(uint32_t tp_world) { return mqb::prefill::direct_rows(model::kMuse15, tp_world); }

// A prompt chunk's post-adds (the sum of the cards' partials, the post norm, the residual add, the next norm and its
// activation) are split by rows between the cards that share the copy, by the model's settings
// (UbersMeerFiber::of): the cuts on the 256-row tiles of the products that read the output, so each card's rows
// are whole tiles of a launch of their own, from a 64-byte aligned first row. A shorter chunk takes the packed-weight
// products at up to direct_rows(): every card runs its every row.
static_assert(std::ranges::all_of(std::array{false, true}, [](bool int8_pass) {
  const model::RowRange* const on = model::kMuse15.prompt.row_split.at(2).rows(int8_pass);
  return !on || on->min_rows > direct_rows(2);
}));

inline size_t max_linear_kn(const model::Muse15Desc& d, uint32_t tp_world = 1) {
  size_t m = 0;
  for (model::MuseLinearId id : d.layer_linears()) {
    const model::MuseLinear w = d.linear(id);
    m = std::max(m, size_t(w.K) * w.N / tp_world);
  }
  return m;
}

// Under --prefill-backend l0 a pool of more pages than this starts with these and grows by segments of kPoolSeg pages
// (mqb::mnemosyne::ElasticKv): until requests need them, the segments hold bf16 copies of weights for the prompt pass.
inline constexpr uint32_t kPoolBase = 256, kPoolSeg = 32;

// --prefill-backend l0 keeps bf16 copies of whole linears where a card has room (a linear without one is unpacked again
// on every chunk), worth it in layer order.
inline mqb::serve::SecondForms copies_of(const model::Muse15Desc& d, uint32_t cards) {
  mqb::serve::SecondForms out;   // [layer][linear]
  for (uint32_t l = 0; l < d.layers; ++l)
    for (model::MuseLinearId id : d.layer_linears()) out.bytes.push_back(size_t(d.linear(id).K) * d.linear(id).N / cards * 2);
  return out;
}

// What a position leaves in the global layers on a card: K and V as packed 4-bit codes, and the scales and offsets of both.
inline std::vector<mqb::mnemosyne::PoolLayers> pool_layers(const model::Muse15Desc& d, uint32_t cards) {
  using mqb::mnemosyne::RowOf;
  const size_t values = d.kv_n() / cards, codes = values / 2, scales = values / d.kv_group * 8;
  return {{.layers = d.global_before(d.layers), .tensors = {{RowOf::K, codes}, {RowOf::V, codes}, {RowOf::KScales, scales}}}};
}
// A page's bytes on a card.
inline size_t page_bytes(const model::Muse15Desc& d, uint32_t cards = 1) {
  return mqb::mnemosyne::PoolRows(mqb::mnemosyne::kKvPage, pool_layers(d, cards)).bytes();
}

}  // namespace model::muse
