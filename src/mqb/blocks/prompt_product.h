#pragma once
// A product of a prompt's chunk, once for every model: rows of activations times a weight, in bf16 or in int8. A model's walk names
// the kind of the product (model::ProductKind), its weight, the rows and what it ends in, and reads the same in every pass.
// What follows from the settings (prompt.int8_products, int8_bf16_rows, direct_rows) and from the weight's own form is decided here:
//   Way       which kernels multiply, over which form of the weight
//   Operand   the rows the product reads. The step in front writes them: it names the binaries it has (Endings), the operand
//             picks one and gives the launch its last arguments
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "model/settings.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch.h"
#include "mqb/blocks/linear.h"
#include "mqb/prefill/pass.h"

namespace mqb::blocks {

// The kernels of a step whose rows a product reads: the one that leaves them in bf16, and the one that leaves them in the int8 form
// the product takes. `groups`: its work-groups a row.
struct Ending {
  std::string binary{};
  const char* entry = nullptr;
  uint32_t groups = 1;
};
struct Endings {
  Ending bf16{}, int8{};
};

// The rows of a chunk that a product reads.
struct Operand {
  enum class Form : uint8_t {
    Bf16,      // `bf16`: bf16 [rows][K]
    Rotated,   // `values`: int8 [rows][K in whole blocks], the rows turned as the weight is; `scales`: fp32, one a row
    Groups,    // `values`: int8 [rows][K]; `scales`: fp32, one a row; `sums`: fp32 [K / 256][rows], of the codes of each 256 inputs
  };
  static constexpr uint32_t kGroup = 256, kGroupRows = 128;   // Groups: its sums stand in whole tiles of rows
  // The memory of either form, for the rows from the first of the chunk on. `signs`: Rotated in blocks of kRotation, the rotation's.
  struct Places {
    void *bf16 = nullptr, *values = nullptr, *scales = nullptr, *sums = nullptr;
    const void* signs = nullptr;
  };
  Form form = Form::Bf16;
  uint32_t K = 0;
  Places at{};
  uint32_t block = kRotation;   // Rotated: the inputs turned together

  // The rows from row `r` on.
  Operand from(uint32_t r) const {
    const auto on = [&](void* p, size_t row) -> void* { return p ? static_cast<std::byte*>(p) + r * row : nullptr; };
    const Bytes row = bytes(form, 1, K, block);
    return {form, K, {on(at.bf16, size_t(K) * 2), on(at.values, row.values), on(at.scales, row.scales), on(at.sums, row.sums), at.signs}, block};
  }
  // The places of the form, from row `r` on; those of the others are null.
  Places written(uint32_t r = 0) const {
    const Places p = from(r).at;
    return form == Form::Bf16 ? Places{.bf16 = p.bf16} : Places{.values = p.values, .scales = p.scales, .sums = p.sums, .signs = p.signs};
  }
  const Ending& of(const Endings& step) const { return form == Form::Bf16 ? step.bf16 : step.int8; }
  // The last arguments of a launch that writes `rows` rows.
  void out(ArgList& a, uint32_t rows) const {
    switch (form) {
      case Form::Bf16: a.ptr(at.bf16); return;
      case Form::Rotated:
        if (block == kRotation) a.ptr(at.signs);
        a.ptr(at.values).ptr(at.scales);
        return;
      case Form::Groups: a.ptr(at.values).ptr(at.scales).ptr(at.sums).num(round_up(rows, kGroupRows)); return;
    }
  }

  // The bytes of `rows` rows in the form's own places; a form has none in the others'.
  struct Bytes {
    size_t bf16 = 0, values = 0, scales = 0, sums = 0;
  };
  static constexpr Bytes bytes(Form form, size_t rows, uint32_t K, uint32_t block = kRotation) {
    switch (form) {
      case Form::Bf16: return {.bf16 = rows * K * 2};
      case Form::Rotated: return {.values = rows * round_up(K, block), .scales = rows * 4};
      case Form::Groups: return {.values = rows * K, .scales = rows * 4, .sums = rows * (K / kGroup) * 4};
    }
    return {};
  }
  // What crosses to a card that reads another one's rows: the places, a row's bytes in each, and the rows its tiles are made of.
  enum class Place : uint8_t { Bf16, Values, Scales, Sums };
  struct Crosses {
    Place place;
    size_t row_bytes;
    uint32_t tile = 1;
  };
  static std::vector<Crosses> crosses(Form form, uint32_t K) {
    const Bytes row = bytes(form, 1, K);
    switch (form) {
      case Form::Bf16: return {{Place::Bf16, row.bf16}};
      case Form::Rotated: return {{Place::Values, row.values}, {Place::Scales, row.scales}};
      case Form::Groups: return {{Place::Values, row.values}, {Place::Scales, row.scales}, {Place::Sums, row.sums, kGroupRows}};
    }
    return {};
  }
};

// What a prompt pass multiplies in which form on so many cards, as its model's settings say.
struct PromptForms {
  const model::Settings* settings = nullptr;
  uint32_t cards = 1;
  prefill::Pass pass = prefill::Pass::L0;
  // A chunk of any rows is multiplied as a long one is: a row's bits do not depend on its chunk. Else the settings'
  // int8_bf16_rows hold.
  bool every_chunk = false;
  model::Forms<model::ProductKind> kinds{};   // in int8

  static PromptForms of(const model::Settings& s, uint32_t cards, prefill::Pass pass, bool every_chunk = false) {
    return {&s, cards, pass, every_chunk, s.prompt.int8_kinds(pass == prefill::Pass::L0Int8, cards)};
  }
  bool int8_pass() const { return pass == prefill::Pass::L0Int8; }

  // Whether chunks of a kind are multiplied in int8, those that are long enough; and a chunk of `rows`.
  bool int8(model::ProductKind kind) const { return kinds.has(kind); }
  bool int8(model::ProductKind kind, uint32_t rows) const {
    const auto& bf16 = settings->prompt.int8_bf16_rows;
    return int8(kind) && (every_chunk || !bf16 || rows > bf16->at(cards).rows);
  }
  // Whether a chunk of `rows` rows takes the products of a kind straight from the weight as it lies, in bf16.
  bool direct(model::ProductKind kind, uint32_t rows) const {
    const auto& most = settings->prompt.direct_rows;
    return !int8(kind, rows) && most && rows <= most->at(cards).rows;
  }
  // Whether some chunk of a kind reads its weights unpacked to bf16, which a card may keep a copy of.
  bool unpacks(model::ProductKind kind) const {
    const auto& bf16 = settings->prompt.int8_bf16_rows;
    if (!int8(kind)) return true;
    return !every_chunk && bf16 && !direct(kind, bf16->at(cards).rows);
  }
  // The form a kind's rows have in front of a weight in form `w`: in its long chunks, and in one of `rows`.
  Operand::Form rows_of(model::ProductKind kind, Matrix::Form w) const { return int8(kind) ? codes(w) : Operand::Form::Bf16; }
  Operand::Form rows_of(model::ProductKind kind, Matrix::Form w, uint32_t rows) const {
    return int8(kind, rows) ? codes(w) : Operand::Form::Bf16;
  }
  static Operand::Form codes(Matrix::Form w) { return w == Matrix::Form::Packed4 ? Operand::Form::Groups : Operand::Form::Rotated; }
  // Whether a product ends in what stands behind it in this pass, a feed-forward's first in its activation, or one whose rows are added
  // to another's in that sum: the bytes are those of a launch of its own behind the product.
  bool ends_within(DenseProduct::End end = DenseProduct::End::SquaredRelu) const {
    if (end == DenseProduct::End::Added) return settings->prompt.sum_in_product && settings->prompt.sum_in_product->at(cards).on(int8_pass());
    return settings->prompt.activation_in_product.at(cards).on(int8_pass());
  }
  // The pass may read a row's keys another way in a short chunk than in a long one: it is an approximation, and nothing asked for
  // the same bits in every chunk.
  bool approximates() const { return int8_pass() && !every_chunk; }
};

// How a model's products are multiplied, where there is more than one way to the same bytes, and what they leave.
struct ProductFacts {
  DenseProduct dense{};      // over bf16 columns: the order of its tiles, and in Dense weights its sums and short chunks
  Sums turned = Sums::F32;   // what a product over turned rows leaves: its sums, or the residual with them added
  Sums gated = Sums::Bf16;   // ... and what an activation in it is stored as: fp32 where the next product turns and rounds it
  std::string quantiser{};   // the build that turns and rounds rows (RotatedRows)
  bool grouped = false;      // over turned rows: more than eight tiles of columns in groups of rows (Int8Product)
  void* split = nullptr;     // ... and the room for sums over slices of the inputs
  uint32_t pitch = 0;        // the values from a row of the output to the next; 0: its columns
  bool any_form = false;       // the weight is read by the binaries for any number of rows (RowsLinear): unpacked by them, or as it lies
                               // where it is no whole tiles of 256 columns
  bool gate_unpacks = false;   // over an int4 weight: a product that ends in an activation reads it unpacked in short chunks too
};

// What a product over an int4 weight reads of the card beside it: the weight a slab of columns at a time, or slabs made at the load.
struct Int4Slabs {
  void* slab = nullptr;         // room for one slab, in the form the product reads
  const void* made = nullptr;   // every slab, one behind the other (null: none)
  uint32_t columns = kernels::linear::kPfSlabWidth;
  // over turned rows: the rotation, one over each column's scale, the scales
  const void *sign_bits = nullptr, *inverse = nullptr, *scales = nullptr;
};

// One product over a chunk's rows.
struct PromptProduct {
  enum class Way : uint8_t {
    Direct,     // bf16 rows times the weight as it lies
    Unpacked,   // bf16 rows times the weight unpacked
    Codes,      // int8 rows times the packed codes as they lie
    Dense,      // bf16 rows times a weight that lies in bf16 columns
    Turned,     // turned int8 rows times int8 words
    Slabs,        // bf16 rows times a weight whose columns are unpacked, or an int4 one as it lies in a short chunk
    Lying,        // bf16 rows times a weight as it lies, in fp32 sums
    TurnedSlabs,  // turned int8 rows times an int4 weight, turned with them
  };
  Matrix w{};
  Operand x{};
  Way way = Way::Direct;
  ProductFacts facts{};
  std::optional<Gate> gate{};   // the activation it ends in, half as many columns
  uint32_t direct_most = 0;     // Slabs: up to so many rows read the weight as it lies
  Int4Slabs slabs{};            // Slabs, TurnedSlabs
  bool rounds = false;          // over turned rows: `x` is still to be made, from the rows at x.at.bf16 (makes_rows)
  bool f32 = false;             // ... which are fp32

  // The product of `kind` with `w` over a chunk of `rows` rows at `at`. No kind: one that no pass has in int8.
  static PromptProduct of(const PromptForms& forms, std::optional<model::ProductKind> kind, const Matrix& w, uint32_t rows, const Operand::Places& at,
                          const ProductFacts& facts) {
    PromptProduct p{.w = w, .facts = facts};
    p.facts.dense.K = w.K;
    const bool int8 = kind && forms.int8(*kind, rows);
    const bool narrow = facts.any_form && w.N % DenseProduct::kTile != 0;
    if (const auto& most = forms.settings->prompt.direct_rows) p.direct_most = most->at(forms.cards).rows;
    switch (w.form) {
      case Matrix::Form::Packed4: p.way = int8 ? Way::Codes : rows <= p.direct_most ? Way::Direct : Way::Unpacked; break;
      case Matrix::Form::Dense: p.way = Way::Dense; break;
      case Matrix::Form::Words: p.way = Way::Turned; break;
      case Matrix::Form::Int4:
        if (w.K % 64 != 0 || w.N % 16 != 0 || (w.layout != 0 && w.layout != 1 && w.layout != 4) || (w.layout != 1 && !w.scales))
          throw std::logic_error("blocks::PromptProduct: an int4 weight that is no whole groups and tiles, in another layout or without its scales");
        p.way = int8 ? Way::TurnedSlabs : narrow ? Way::Lying : Way::Slabs;
        break;
      case Matrix::Form::Bf16:
      case Matrix::Form::Fp8:
        if (!facts.any_form) throw std::logic_error("blocks::PromptProduct: a weight in tiles that no binary unpacks");
        p.way = narrow ? Way::Lying : Way::Slabs;
        break;
      default: throw std::logic_error("blocks::PromptProduct: a weight in a form that no prompt product reads");
    }
    if (int8 != (p.way == Way::Codes || p.over_turned()))
      throw std::logic_error("blocks::PromptProduct: the weight does not lie in the form its kind is multiplied in");
    p.x = {int8 ? PromptForms::codes(w.form) : Operand::Form::Bf16, w.K, at, w.form == Matrix::Form::Words && w.hadamard ? w.hadamard : kRotation};
    return p;
  }

  bool over_turned() const { return way == Way::Turned || way == Way::TurnedSlabs; }
  uint32_t columns() const { return gate ? w.N / 2 : w.N; }
  // What it leaves: [rows][columns()] of these.
  Sums leaves() const {
    if (over_turned()) return gate ? facts.gated : facts.turned;
    if (way == Way::Lying) return Sums::F32;
    return !gate && (way == Way::Dense || way == Way::Slabs) ? facts.dense.out : Sums::Bf16;
  }
  // The rows of a chunk that an activation in it computes itself; longer ones read it from a table.
  uint32_t without_table() const { return way == Way::Dense || way == Way::Slabs ? facts.dense.small_most : 0; }
  // Slabs: whether a chunk of `rows` rows needs room to unpack the weight.
  bool unpacks_slabs(uint32_t rows) const { return way == Way::Slabs && !slabs.made && !linear().direct(rows); }
  // The step in front has no kernel that leaves int8 rows: a product over them makes them itself of the bf16 rows, or of fp32 rows in
  // their place.
  void makes_rows(bool from_f32 = false) { rounds = over_turned(), f32 = rounds && from_f32; }
  // The rows a step with these kernels leaves in front of it: its own, or bf16 ones where the step has no kernel for int8 rows.
  Operand behind(const Endings& step) {
    if (x.form == Operand::Form::Bf16 || !step.int8.binary.empty()) return x;
    makes_rows();
    return {.K = x.K, .at = x.at};
  }
  // The binary and entry that multiply `rows` rows; `room`: the rows the output has memory for.
  Binding binding(uint32_t rows, uint32_t room) const {
    switch (way) {
      case Way::Direct: return packed(rows).bind(rows);
      case Way::Unpacked: return ended().bind(rows, room, w.N);
      case Way::Codes: return packed(rows).bind(rows);
      case Way::Dense: return ended().bind(rows, room, lies());
      case Way::Turned: return turned().bind(rows, w.N);
      default: throw std::logic_error("blocks::PromptProduct: more than one launch");
    }
    return {};
  }
  // Ends in `end` where the settings say so, the product can, and the build has both it and the `next` step's launch, which then reads
  // the activation; else it leaves its sums.
  void ends_in(KernelSet& kernels, const PromptForms& forms, const Gate& end, uint32_t rows, const Ending& next) {
    if (way == Way::Direct || !forms.ends_within()) return;
    gate = end;
    const Binding one = binding(rows, rows);
    if (!kernels.holds(one.binary, one.entry) || !kernels.holds(next.binary, next.entry)) gate.reset();
  }

  // The same for an end that takes fp32 sums: the squared ReLU, or the sum with `add`, bf16. It has whole tiles of rows alone. Whether
  // it does.
  bool ends_in(KernelSet& kernels, const PromptForms& forms, DenseProduct::End end, const void* add, uint32_t rows, uint32_t room) {
    if (way != Way::Slabs || !forms.ends_within(end) || !linear().whole_tiles(rows, room) ||
        !kernels.holds(DenseProduct::ending(end), "linear_prompt_bf16"))
      return false;
    facts.dense.out = Sums::Bf16, facts.dense.end = end, facts.dense.add = static_cast<const float*>(add);
    return true;
  }

  // Over the rows `first` of the chunk, then `between`, then over `second`: each launch reads and writes its rows alone, in whole
  // tiles of its own; a direct product takes the chunk's `rows` in one. `out`: [room][columns()]. `unpacked()`: the weight as
  // bf16, asked for once and by that way alone.
  template <class Kernel, class Launch, class Unpacked, class Rows, class Between>
  void record(Kernel&& kernel, Launch&& launch, Unpacked&& unpacked, uint32_t rows, uint32_t room, std::span<const Rows> first,
              std::span<const Rows> second, void* out, Between&& between) const {
    if (way == Way::Direct) {
      packed(rows).record(kernel, launch, rows, x.at.bf16, out);
      between();
      return;
    }
    const void* const weights = way == Way::Unpacked ? unpacked() : w.data;
    const auto over = [&](const Rows& r) {
      const Operand from = x.from(r.first);
      const uint32_t pitch = facts.pitch ? facts.pitch : columns();
      void* const to = static_cast<std::byte*>(out) + size_t(r.first) * pitch * (leaves() == Sums::F32 ? 4 : 2);
      if (way == Way::Codes) return packed(r.count).record_int8(kernel, launch, r.count, from.at.values, from.at.scales, from.at.sums, to);
      if (way == Way::Slabs)
        return linear().record(kernel, launch, [&](void* at, uint32_t n0, uint32_t n) {
                                 if (facts.any_form) RowsLinear{w}.unpack(kernel, launch, at, n0, n);
                                 else unpack_int4(kernel, launch, w, at, n0, n, facts.dense.order == DenseProduct::Order::Columns);
                               }, r.count, room - r.first, from.at.bf16, to, pitch);
      if (way == Way::Lying) return RowsLinear{w}.record(kernel, launch, r.count, from.at.bf16, to, facts.dense.in_pitch);
      if (!over_turned()) return ended().record(kernel, launch, r.count, room - r.first, from.at.bf16, weights, lies(), to, pitch);
      const uint32_t whole = std::min(round_up(r.count, DenseProduct::kTile), room - r.first);
      if (rounds)
        RotatedRows{.K = w.K, .f32 = f32, .block = x.block, .binary = facts.quantiser}.record(kernel, launch, whole, from.at.bf16, from.at.signs, from.at.values,
                                                                                  from.at.scales);
      if (way == Way::TurnedSlabs)   // the residual's kernel stores the rows that are there
        return PromptInt8{.weight = {w, slabs.sign_bits, slabs.inverse}, .scales = slabs.scales, .out = leaves(), .gate = gate, .columns = slabs.columns,
                          .slab = slabs.slab, .unpacked = slabs.made}
            .record(kernel, launch, leaves() == Sums::Residual ? r.count : whole, from.at.values, from.at.scales, to, pitch);
      turned().record(kernel, launch, whole, from.at.values, from.at.scales, w.data, lies(), w.scales, w.N, to, pitch);
    };
    for (const Rows& r : first) over(r);
    between();
    for (const Rows& r : second) over(r);
  }
  // Over the whole chunk, a weight that lies as it is multiplied.
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, uint32_t room, void* out) const {
    struct Rows {
      uint32_t first, count;
    };
    const Rows whole{0, rows};
    record(kernel, launch, [&]() -> const void* { throw std::logic_error("blocks::PromptProduct: nobody unpacks this weight"); }, rows, room,
           std::span<const Rows>(&whole, 1), std::span<const Rows>(), out, [] {});
  }

 private:
  uint32_t lies() const { return w.of ? w.of : w.N; }   // the columns of a row of the weight in memory
  DenseProduct ended() const {
    DenseProduct p = facts.dense;
    p.gate = gate;
    if (gate) p.out = Sums::Bf16;
    return p;
  }
  PromptLinear linear() const {
    return {.w = w, .product = ended(), .direct_most = gate && facts.gate_unpacks ? 0 : direct_most, .columns = slabs.columns, .slab = slabs.slab,
            .unpacked = slabs.made};
  }
  Int8Product turned() const {
    return {.K = round_up(w.K, x.block), .N = w.N, .out = leaves(), .gate = gate,
            .row_groups = facts.grouped && w.N / kernels::linear::kPfGemmI8WgN > 8, .split = facts.split};
  }
  PromptPacked4 packed(uint32_t rows) const {
    if (way == Way::Codes)
      return {.w = w, .build = {"linear_prompt_int8_int4_offset_RG8", "linear_prompt_int8_int4_offset", 512}, .rows_a_group = 128,
              .columns = 256, .gate = gate};
    // calls of 256 rows, the size read beside running answers, may have a binary of their own
    const std::string bin = "linear_prompt_int4_offset_A8_B1_S4";
    return {.w = w, .build = {round_up(rows, 64) == 256 ? kernels::variant_for("rows256", bin) : bin, "linear_prompt_int4_offset", 64},
            .rows_a_group = 64, .columns = 64};
  }
};

}  // namespace mqb::blocks
