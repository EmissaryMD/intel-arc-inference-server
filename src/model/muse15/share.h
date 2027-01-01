#pragma once
// Card r's share of Muse Glimmer 1.5, as the parts of its plug-in hold it: its widths, its memory by what it is for, its
// kernels, its weights and the K/V pool with what the pool can borrow. The decode lists (record.cc), the prompt units
// (prompt.cc) and the table of the weights (tensors.h) work on these.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/event.h"
#include "l0/memory.h"
#include "l0/virtual_memory.h"
#include "model/model_family.h"
#include "model/muse15/muse15.h"
#include "model/muse15/sizes.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/buffers.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/prompt_product.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/loader/line.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "mqb/speculation/chat_pieces.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::muse {

// The copy and this card's widths of it.
struct Dims {
  Muse15Desc d;
  mqb::engine::Seat at;
  uint32_t requests = 1, max_len = 0;
  mqb::blocks::PromptForms forms{};   // what the prompt pass multiplies in which form
  bool deterministic = true;
  bool taps = false;            // a block drafter reads the model's rows

  uint32_t q_heads() const { return d.q_heads / at.cards; }
  uint32_t kv_heads() const { return d.kv_heads / at.cards; }
  uint32_t q_n() const { return q_heads() * d.head_dim; }
  uint32_t kv_n() const { return kv_heads() * d.head_dim; }
  uint32_t qkvg_n() const { return 2 * q_n() + 2 * kv_n(); }
  uint32_t inter() const { return d.inter / at.cards; }
  uint32_t vocab() const { return d.vocab / at.cards; }
  uint32_t argmax_groups() const { return (vocab() + 1023u) / 1024u; }
  size_t ring_row() const { return size_t(kv_n()) * 2; }             // a sliding layer's K or V of a position
  uint32_t table_pages() const { return mqb::mnemosyne::kv_pages(max_len); }   // a request's part of the page table
  uint32_t kv_stride() const { return table_pages() * mqb::mnemosyne::kKvPage; }
  // The binaries' names at these widths. A share no build has kernels for is refused by the first name that is missing.
  std::string shared() const { return at.cards > 1 ? "_TP" : ""; }
  std::string heads() const { return "_Q" + std::to_string(q_heads()) + "KV" + std::to_string(kv_heads()); }
};

// This card's memory and kernels.
class Device : public mqb::blocks::KernelSet {
 public:
  Device(l0::Context& ctx, const Dims& dims)
      : KernelSet(ctx, dims.at.cards), now(l0::CmdList::immediate(ctx)) {}

  std::unique_ptr<l0::Mem> make(size_t bytes) const { return std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes); }
  std::unique_ptr<l0::Mem> host(size_t bytes) const {
    auto m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, std::max<size_t>(bytes, 64));
    std::fill_n(m->as<uint8_t>(), m->size(), uint8_t(0));
    return m;
  }

  l0::CmdList now;   // synchronous: fills and tables, the zeros of lent pages
};

// This card's buffers (mqb/blocks/buffers.h).
template <class T>
struct StepOf {   // the decode lists' scratch, one for all of them: rows of the widest list, the attention's partials of 16
  T h{}, x_data{}, x_scales{}, x_sums{};   // the residual; the rows the linears read (Scratch::x)
  T part{}, qv{}, g{}, attn_acc{}, attn_ms{}, attn_out{}, logits{}, argmax_part{}, sw_amax{}, post_a{}, post_ssa{},
      post_ssh{}, post_mh{}, post_mn{};
  T ctrl{}, tree{};   // two Controls; lists of draft trees: their rows' table
};
template <class T>
struct LaneOf {   // of a chunk of the prompt pass in flight
  T ctrl{}, ids{}, h{}, xq{}, part{}, q{}, g{}, attn{};
  T xq_i8{}, xs{}, xsum{};   // the activations as int8 rows, their scales, their group sums, where products read them so
  T peer{}, wire{};          // several cards: the others' partial sums; int8 sums: this card's packed
};
template <class T>
struct PromptOf {        // what every lane reads
  T wide_k{}, wide_v{};    // a global layer's K and V of one request in bf16
  T silu{}, sigmoid{};     // their values of every bf16 word
  T unpacked{};            // a linear's bf16 weights where products read them unpacked and it has no copy
  T last_rows{};           // [requests][hidden]: the activation row a request's head reads
};
struct Sizes {
  size_t page_table = 0;
  size_t ring = 0;                // a sliding layer's K or V of every request
  StepOf<size_t> step{};
  LaneOf<size_t> lane{};
  uint32_t lanes = 1;
  PromptOf<size_t> prompt{};
  FamilyCard::Memory all{};       // the share's
};
// `loaded`: the bytes of the weights' table on the card (tensors.h); `rows`: the widest list's, `trees`: some take trees;
// `pages`: the pool's.
Sizes sizes(const Dims& s, size_t loaded, uint32_t rows, bool trees, uint32_t pages);

// A linear's bf16 copy for long prompt chunks, where it has one: in memory of its own, or in the pool's segments while
// none of them is lent.
struct WeightCopy {
  std::unique_ptr<l0::Mem> own;
  void* lent = nullptr;
  uint32_t lent_last = 0;   // the last segment it reaches into
  bool lent_out = false;    // the pool has a segment of it
  bool ready = false;       // it holds the weights
  void* place() const { return own ? own->ptr() : lent_out ? nullptr : lent; }
};
using mqb::loader::Slot;
using mqb::blocks::Buffer;
// A packed 4-bit linear as the shared layers bind it.
inline mqb::blocks::Matrix packed4(const Slot& w) {
  return {.form = mqb::blocks::Matrix::Form::Packed4, .K = w.K, .N = w.N, .data = w.ptr(), .scales = w.scales(),
          .offsets = w.offsets()};
}
struct Layer {
  Slot qkvg, o, gate_up, down;       // packed 4-bit linears: q|k|v|g, o_proj, gate|up, down (tensors.h)
  Slot norms;                        // fp32 [4][hidden]
  std::array<WeightCopy, 4> copies;  // of the linears, in that order
  std::unique_ptr<l0::Mem> k, v;     // sliding: bf16 [requests][ring][kv heads][128]
  // global: the pool's packed 4-bit K and V, u32 [pages][page][kv heads][16], and the {scale, offset} of both, packed f16,
  // u32 [pages][page][kv heads][8]
  mqb::blocks::CacheRows pool{};
  mqb::blocks::CacheRows rows() const { return k ? mqb::blocks::CacheRows{k->ptr(), v->ptr()} : pool; }
};
struct Weights {
  std::vector<Layer> layers;
  Slot head, emb, final_norm, rope;

  void* norm(const Muse15Desc& d, uint32_t l, uint32_t j) const {
    return mqb::blocks::norm_row(layers[l].norms, d.hidden, j);
  }
  // The norm that opens layer `l`; behind the last layer the final one.
  void* norm_in(const Muse15Desc& d, uint32_t l) const { return l < d.layers ? norm(d, l, 0) : final_norm.ptr(); }
  mqb::speculation::CardRows ring(const Dims& s, uint32_t l, bool v) const {
    return {(v ? layers[l].v : layers[l].k)->as<uint8_t>(), s.ring_row()};
  }
  void* ring_of(const Dims& s, uint32_t l, bool v, uint32_t request) const {
    return ring(s, l, v).base + size_t(request) * kRing * s.ring_row();
  }
  // Every sliding layer's tensors in image order.
  std::vector<mqb::speculation::CardRows> rings(const Dims& s) const;
};

using mqb::blocks::Launch;

// The rows the linears of a step read, in every list.
inline constexpr mqb::blocks::Rows::Form kRowsForm =
    mqb::blocks::Rows::form_of(kMuse15.linear_inputs, mqb::blocks::Matrix::Form::Packed4);
// The decode lists' scratch as their launches take it.
struct Scratch : StepOf<void*> {
  mqb::blocks::Rows x{.form = kRowsForm};
};
// The residual rows bf16 [rows][hidden] at `h` of `rows` ids, by a step's or a prompt's `binary`.
void embed_rows(Device& dev, const Launch& launch, const Weights& w, const std::string& binary, const void* ids, void* h,
                uint32_t rows);
// The writer of a layer's rows into its ring or the pool, by a step's or a prompt's `binary`: q|k|v|g's one slice, turned
// by the rotary table; over the pool's packed rows the scales they are kept with go in the table's place.
mqb::blocks::AttentionWriter writer(const Dims& s, std::string binary);
// lm_head's partials of `rows` (1, 2, 4, 8 or 16) rows into this card's columns of the capped logits, and each
// row's best id with its value into the Control at `ctrl`.
void head_rows(Device& dev, const Launch& launch, const Dims& s, const void* part, void* logits, void* argmax_part,
               void* ctrl, uint32_t rows);
// The residual rows bf16 [rows][hidden] at `h` behind the `slot`-th tapped layer into rows `row0` on of a drafter's
// taps [..][slots][hidden], which tap_rows_of() names.
inline mqb::speculation::TapRows tap_rows_of(const Dims& s) {
  return {.layers = kTaps, .slots = uint32_t(kTaps.size()), .hidden = s.d.hidden};
}
void tap_rows(Device& dev, const Launch& launch, const Dims& s, const void* h, void* taps, uint32_t slot,
              uint32_t row0, uint32_t rows);

}  // namespace model::muse
