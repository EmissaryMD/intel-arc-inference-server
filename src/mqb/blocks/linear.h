#pragma once
// A linear layer, once for every model: rows of activations times one weight, in a step of a few rows (StepLinear) and
// in a prompt's chunk (PromptLinear, PromptPacked4, and PromptInt8 for the int8 pass). A model gives the weight as it lies on the
// card, the rows, the buffers, and the two calls of mqb/blocks/launch.h; which binary, work-group and grid run is chosen
// here. A linear whose binary does more than the product (a norm in front, a send behind) takes bind() and gives the
// binary's name and its further arguments itself.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/linear/int4_offset.h"
#include "kernels/xe_cores.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch.h"
#include "mqb/blocks/settings.h"

namespace mqb::blocks {

// A weight on the card: N outputs of K inputs each.
struct Matrix {
  // Int4: groups of 64 inputs with a scale each, in the kernels' layout 0 (scales apart), 1 (scales among the words) or
  // 4 (int8 values, scales apart). Int8: a scale an output. Bf16: tiles of 16 outputs. Packed4: 4-bit codes in groups
  // of 256 inputs with a scale and an offset each, a weight (code + offset) * scale: codes u32 [K / 8][of], scales and
  // offsets f16 [K / 256][of]. Dense: bf16 [K][of]. Fp8: tiles of 16 outputs in E4M3, a power of two for 32 inputs. Words: int8,
  // four inputs a u32 word [K / 4][of], a scale an output, over whole blocks of turned inputs (`hadamard`).
  enum class Form : uint8_t { Int4, Int8, Bf16, Packed4, Dense, Fp8, Words };
  Form form = Form::Int4;
  uint32_t K = 0, N = 0;
  const void* data = nullptr;
  const void* scales = nullptr;   // null: none apart from the data
  uint32_t slices = 1;            // Int4: the partial sums an output its consumer in a step adds up
  uint32_t layout = 0;            // Int4
  const void* offsets = nullptr;  // Packed4
  // Packed4: the N outputs lie at `first` of a weight of `of` outputs (0: they are all). Dense, Words: the columns of a row in memory
  // (0: N).
  uint32_t first = 0, of = 0;
  // The weight is stored for rows that are turned in blocks of so many inputs (HadamardRows; Words: RotatedRows); 0: for the rows as
  // they are.
  uint32_t hadamard = 0;
};

// Rows in front of a weight that is stored as W R: x R, whose product with it is x's with W. R is, for each block of 128
// inputs, Hadamard's matrix (Sylvester's order) over the root of 128, its own inverse. Any number of rows; bf16 in and out.
struct HadamardRows {
  static constexpr uint32_t kBlock = 128;   // a sub-group's (kernels/experts/rotate_int3.cl)
  static std::string binary(uint32_t K) { return "experts_rotate_int3_x_D" + std::to_string(K); }
  // The rows `w` multiplies: `x` itself where it is stored for them, else `to`, bf16 [rows][K], which this fills. One call
  // serves every weight over the same rows.
  template <class Kernel, class Launch>
  static const void* record(Kernel&& kernel, Launch&& launch, uint32_t rows, const Matrix& w, const void* x, void* to) {
    if (w.hadamard == 0) return x;
    if (w.hadamard != kBlock || w.K % kBlock != 0)
      throw std::logic_error("blocks::HadamardRows: " + std::to_string(w.K) + " inputs in blocks of " + std::to_string(w.hadamard));
    run(kernel, launch, Binding{binary(w.K), "experts_rotate_int3_x", 16, w.K / kBlock, rows}, x, to);
    return to;
  }
};

// The rows of activations a step's linear reads, as the launch in front of it writes them.
//   Bf16  `data` bf16 [rows][K]
//   Int8  a row under one scale s, its largest |x| / 127 rounded to fp16 (at least 2^-24):
//         `data`    int8 [rows][K]              its codes q = clamp(rint(x / s), -127, 127)
//         `scales`  fp32 [stride]               its s
//         `sums`    fp32 [K / 256][stride]      the sum of its codes over each 256 inputs, a group's rows side by side
//         The stride is one number whatever the rows of a list, so the rows from any row on are the same three buffers from
//         there on: lists that run some launches on a part of their rows hand each part its own place. A reader takes 16
//         values at a time from a row that is a multiple of 8, so both buffers go on for kBehind values, whose contents
//         no result depends on.
struct Rows {
  enum class Form : uint8_t { Bf16, Int8 };
  static constexpr uint32_t kGroup = 256, kStride = 32, kBehind = 16;
  // The form of every step's rows, the plain step's and each list's: by the activations the model was trained on (its
  // settings' linear_inputs) and by its weights' packing, and by nothing a list, a request or a card could differ in.
  static constexpr Form form_of(std::optional<LinearInputs> trained, Matrix::Form weights) {
    return trained == LinearInputs::Int8 && weights == Matrix::Form::Packed4 ? Form::Int8 : Form::Bf16;
  }
  Form form = Form::Bf16;
  void* data = nullptr;
  void *scales = nullptr, *sums = nullptr;   // Int8
  uint32_t stride = kStride;                 // Int8: the most rows a list has

  static constexpr size_t data_bytes(Form f, uint32_t rows, uint32_t K) { return size_t(rows) * K * (f == Form::Int8 ? 1 : 2); }
  static constexpr size_t scales_bytes(Form f) { return f == Form::Int8 ? (kStride + kBehind) * sizeof(float) : 0; }
  static constexpr size_t sums_bytes(Form f, uint32_t K) {
    return f == Form::Int8 ? (size_t(K / kGroup) * kStride + kBehind) * sizeof(float) : 0;
  }
  // The rows from row `r` on, of K values each.
  Rows from(uint32_t r, uint32_t K) const {
    const auto at = [](void* p, size_t bytes) -> void* { return p ? static_cast<uint8_t*>(p) + bytes : nullptr; };
    const size_t beside = size_t(r) * sizeof(float);
    return {form, at(data, data_bytes(form, r, K)), at(scales, beside), at(sums, beside), stride};
  }
  // The last arguments of a launch that writes them: the rows; and the scales, the sums and the stride.
  void out(ArgList& a) const {
    a.ptr(data);
    if (form == Form::Int8) a.ptr(scales).ptr(sums).num(stride);
  }
};

// --- a step --------------------------------------------------------------------------------------------------------

// A linear over any number of rows in one binary, whose bits a row keeps in every list (kernels/linear/rows_tiles.cl): Bf16,
// Fp8, Int8 and Int4 in layout 1. Each work-group reads its outputs' weights again for every eight rows: a chunk of many rows
// takes PromptLinear, over the columns unpack() leaves.
struct RowsLinear {
  static constexpr uint32_t kLanes = 128;
  Matrix w{};

  std::string binary() const {
    switch (w.form) {
      case Matrix::Form::Bf16: return "linear_rows_tiles_bf16";
      case Matrix::Form::Fp8: return "linear_rows_tiles_fp8";
      case Matrix::Form::Int8: return "linear_rows_tiles_int8";
      case Matrix::Form::Int4:
        if (w.layout == 1) return "linear_rows_tiles_int4";
        [[fallthrough]];
      default: throw std::logic_error("blocks::RowsLinear: a weight in a form that has no binary for any number of rows");
    }
  }
  // The forms of the entry a build may hold say in their names what they are launched for: `_N512` up to so many columns, `_R16`
  // sixteen rows a work-group where it is eight, for more rows than eight over more columns. The bits are the same.
  static constexpr uint32_t kFewColumns = 512, kGroup = 8;
  Binding bind(uint32_t rows) const {
    const bool few = w.N <= kFewColumns;
    std::string form = binary() + (few ? "_N512" : "_R16");
    const bool there = (few || rows > kGroup) && KernelSet::built(form);
    const uint32_t each = there && !few ? 2 * kGroup : kGroup;
    return {there ? std::move(form) : binary(), "linear_rows_tiles", kLanes, w.N / 16, round_up(rows, each) / each};
  }
  // `x`: bf16 [rows][K], a row `pitch` values behind the one before (0: K). `out`: fp32 [rows][N].
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* x, void* out, uint32_t pitch = 0) const {
    run(kernel, launch, bind(rows), w.data, x, out, rows, w.K, w.N,
        w.scales, pitch != 0 ? pitch : w.K);
  }
  // Outputs [n0, n0 + n) as bf16 [K][n]; every form but Int8.
  template <class Kernel, class Launch>
  void unpack(Kernel&& kernel, Launch&& launch, void* to, uint32_t n0, uint32_t n) const {
    run(kernel, launch, Binding{binary(), "linear_rows_unpack", 16, n / 16, w.K / 16}, w.data, to, n0, n, w.K);
  }
};

struct StepLinear {
  // Bf16: rows in groups on the grid's first dimension, for lists of many rows over few outputs. 0: one group of all.
  struct Groups {
    uint32_t rows = 0;
    const char* build = "";   // the grouped binaries' suffix behind the name of `rows` rows
  };

  Matrix w{};
  // The integer forms take the row lists' kernel (linear_rows), which reads the weight once for all rows, wherever the weight is
  // built for the rows, one row included: a row keeps its bits in every list. True: the one-row kernel (linear_step_int4,
  // linear_step_int8) at every row count, which sums in another order: for rows whose bits no other list has to give.
  bool one_row = false;
  uint32_t input_split = 1;               // Int8's one-row kernel: the parts of K it sums side by side
  kernels::linear::GemvBf16Tiling tiling{0, 0};   // Bf16; no columns: gemv_bf16_tiling's
  Groups groups{};                        // Bf16
  uint32_t columns = 0;                   // Bf16: the outputs somebody reads (0: all N), in whole tiles
  uint32_t at_once = 0;                   // Bf16: the most rows a launch (0: all)
  // Packed4: the inputs summed in 3 parts a sub-group column, else in 4. The parts are added in another order, so a
  // row's last bits follow the split and nothing else.
  bool three = false;
  bool tiles = false;                     // Int8 and Bf16: RowsLinear's one binary at every row count
  bool pairs = false;                     // Packed4: launches of 17 to 32 rows are faster at two column tiles a sub-group; the same bits

  // The row lists' tuning this many rows take, or null: the one-row kernel.
  const kernels::linear::SmallMTuning* tuning(uint32_t rows) const {
    if ((w.form != Matrix::Form::Int4 && w.form != Matrix::Form::Int8) || one_row) return nullptr;
    const uint32_t s = w.form == Matrix::Form::Int8 ? 1 : w.slices, layout = w.form == Matrix::Form::Int8 ? 2 : w.layout;
    return rows == 1 ? kernels::linear::pool_plain_tuning(w.K, w.N, s, layout)
                     : kernels::linear::small_m_tuning(w.K, w.N, s, layout);
  }
  // The partial sums an output that `rows` rows leave: fp32 [slices][rows][N].
  uint32_t slices(uint32_t rows) const {
    if (w.form != Matrix::Form::Int4) return 1;
    const kernels::linear::SmallMTuning* const t = tuning(rows);
    return t ? kernels::linear::gemm_sm_out_s(*t) : w.slices;
  }

  // Whether a launch takes its row count as an argument; else its binary computes exactly the rows it is built for.
  bool any_rows() const { return tiles || w.form == Matrix::Form::Packed4 || w.form == Matrix::Form::Dense; }

  Binding bind(uint32_t rows) const {
    if (w.form == Matrix::Form::Bf16) return bind_bf16(rows);
    if (w.form == Matrix::Form::Packed4) return bind_packed4(rows);
    if (w.form == Matrix::Form::Dense)
      return {kernels::linear::kDenseRowsVariant, kernels::linear::kDenseRowsEntry, 64, w.N / 16, 1};
    if (const kernels::linear::SmallMTuning* const t = tuning(rows))
      return {kernels::linear::gemm_sm_variant(rows, *t), kernels::linear::gemm_sm_entry(rows, *t),
          kernels::linear::gemm_sm_wg_size(rows, *t),
              w.N / kernels::linear::gemm_sm_cols(rows, *t), kernels::linear::gemm_sm_grid_y(*t)};
    if (w.form == Matrix::Form::Int8)
      return {kernels::linear::gemv_i8w_variant(rows, w.K, w.N) + (input_split > 1 && rows == 1 ? "_KS" : ""),
          "linear_step_int8",
              kernels::linear::kGemvI8wCols * input_split, w.N / kernels::linear::kGemvI8wCols, 1};
    return {kernels::linear::gemv_variant(rows, w.K, w.N, w.slices, w.layout), "linear_step_int4",
            kernels::linear::gemv_wg_size(w.K, w.N, w.slices, w.layout, rows), w.N / 64, w.slices};
  }

  // `x`: the rows, bf16 [rows][K]. `out`: fp32 [slices(rows)][rows][N].
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* x, void* out) const {
    if (tiles) return RowsLinear{w}.record(kernel, launch, rows, x, out);
    if (w.form == Matrix::Form::Int4 || w.form == Matrix::Form::Int8) return as(kernel, launch, bind(rows), x, out);
    const uint32_t most = w.form == Matrix::Form::Packed4 ? kernels::linear::packed4_rows()
                          : w.form == Matrix::Form::Dense ? kernels::linear::kDenseRows
                          : groups.rows || !at_once       ? rows
                                                          : at_once;
    for (uint32_t r = 0; r < rows; r += most) {
      const uint32_t n = std::min(most, rows - r);
      const void* const from = static_cast<const uint8_t*>(x) + size_t(r) * w.K * 2;
      void* const to = static_cast<uint8_t*>(out) + size_t(r) * w.N * 4;
      const Binding b = bind(n);
      if (w.form == Matrix::Form::Packed4)
        run(kernel, launch, b, from, w.data, w.scales, w.offsets, to, n, w.K, w.N, w.first, w.of ? w.of : w.N);
      else if (w.form == Matrix::Form::Dense)
        run(kernel, launch, b, from, w.data, to, n, w.K, w.N);
      else
        run(kernel, launch, b, w.data, from, to);
    }
  }
  // The most rows of that form that a launch over a packed 4-bit weight takes.
  static uint32_t packed4_most(Rows::Form f) {
    return f == Rows::Form::Int8 ? kernels::linear::packed4_codes_rows() : kernels::linear::packed4_rows();
  }
  // The rows in the form they have: int8 codes over a Packed4 weight as it lies, bf16 rows over any. The codes' products
  // have one split of the inputs for every shape (`three` and `pairs` are the bf16 rows').
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, const Rows& x, void* out) const {
    if (x.form == Rows::Form::Bf16) return record(kernel, launch, rows, static_cast<const void*>(x.data), out);
    if (w.form != Matrix::Form::Packed4)
      throw std::logic_error("blocks::StepLinear: int8 rows times a weight that is no packed 4-bit one");
    for (uint32_t r = 0; r < rows; r += packed4_most(x.form)) {
      const uint32_t n = std::min(packed4_most(x.form), rows - r), most = kernels::linear::packed4_codes_binary(n);
      const Rows from = x.from(r, w.K);
      void* const to = static_cast<uint8_t*>(out) + size_t(r) * w.N * 4;
      const Binding b{kernels::linear::packed4_codes_variant(most, w.K, w.N), kernels::linear::kPacked4CodesEntry, 0, w.N / 16, 1};
      run(kernel, launch, b, from.data, from.scales, from.sums, w.data, w.scales, w.offsets, to, n, w.K, w.N,
          w.first, w.of ? w.of : w.N, from.stride);
    }
  }
  // An integer form in the binding a caller made of bind()'s: `more` are the binary's arguments behind the four.
  template <class Kernel, class Launch, class... More>
  void as(Kernel&& kernel, Launch&& launch, const Binding& b, const void* x, void* out, const More&... more) const {
    run(kernel, launch, b, w.data, w.scales ? w.scales : w.data, x, out, more...);
  }

 private:
  Binding bind_bf16(uint32_t rows) const {
    const kernels::linear::GemvBf16Tiling t = tiling.cols ? tiling : kernels::linear::gemv_bf16_tiling(w.N);
    const uint32_t tiles = round_up(columns ? columns : w.N, t.cols) / t.cols, lanes = t.cols * t.ksplit;
    if (groups.rows)
      return {kernels::linear::gemv_bf16_variant(groups.rows, w.K, w.N, t) + groups.build, "linear_step_bf16", lanes,
              rows / groups.rows, tiles};
    return {kernels::linear::gemv_bf16_variant(rows, w.K, w.N, t), "linear_step_bf16", lanes, tiles, 1};
  }
  Binding bind_packed4(uint32_t rows) const {
    const bool paired = pairs && kernels::linear::packed4_pairs(rows, w.N, three);
    return {kernels::linear::packed4_variant(rows, three, paired), kernels::linear::kPacked4Entry, 0, w.N / (paired ? 32 : 16),
            1};
  }
};

// The activation between a step's two feed-forward products: gate || up's partial sums folded, bf16 silu(gate) x up,
// [rows][outputs] (kernels/residual/step.cl). The rows, the outputs and the sums' slices are built in.
struct StepSilu {
  static constexpr uint32_t kChunk = 256;
  std::string binary{};
  uint32_t outputs = 0;
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* partials, void* to, uint32_t rows) const {
    run(kernel, launch, Binding{binary, "residual_step_silu_mul", kChunk, round_up(outputs, kChunk) / kChunk, rows}, partials, to);
  }
};

// --- a prompt ------------------------------------------------------------------------------------------------------

// What a prompt's product leaves: its sums, or the rows of the activation it ends in (Gate).
enum class Sums : uint8_t {
  F32,
  Bf16,
  Residual,   // added to the bf16 rows that lie there (the int8 pass)
};

// The activation of a gated feed-forward layer, made in the store of its gate || up product: act(gate) x up, half as many
// columns as the sums. act is read from a table by the gate's sum as a bf16 word. A binary has the other two facts built in.
struct Gate {
  // How gate and up lie in the weight's columns: in atoms of 16 in turn, or all of gate's, then up's. Halves are taken in
  // one launch over all columns.
  enum class Lie : uint8_t { Turns, Halves };
  const void* table = nullptr;   // act of every bf16 word, [65536]; null: the short chunks' tiles compute it themselves
  bool f32 = false;              // its values: fp32, or bf16
  Lie lie = Lie::Turns;

  // The product's binary that ends in it. `turns`: the one for a bf16 table and turns (empty: there is none); `plain`: the
  // one that leaves the sums.
  std::string binary(const std::string& turns, const std::string& plain) const {
    if (lie == Lie::Halves && f32) return "silu_tab_" + plain;
    if (lie == Lie::Turns && !f32 && !turns.empty()) return turns;
    throw std::logic_error("no prompt product ends in such an activation: " + plain);
  }
};
// Column n's place in a row of the output.
inline void* column(void* out, Sums s, bool gated, uint32_t n) {
  return static_cast<uint8_t*>(out) + size_t(gated ? n / 2 : n) * (s == Sums::F32 ? 4 : 2);
}

// Rows times a dense bf16 matrix, [K][columns]: a linear's columns unpacked. The products write whole tiles of rows:
// what lies behind the last row and below `room` rows of the output is computed and never read.
struct DenseProduct {
  // How the work-groups of a large chunk walk its 256 x 256 tiles; every order leaves the same bytes.
  enum class Order : uint8_t { Rows, Columns, RowGroups };
  // What Bf16 sums become before they are stored: rounded; or what a launch over the fp32 sums makes of them, the same bits
  // (kernels/residual/streams.cl): the squared ReLU, rounded to E4M3 for 32 columns, or the sum with `add`.
  enum class End : uint8_t { Rounded, SquaredRelu, Added };
  static constexpr uint32_t kTile = 256;

  uint32_t K = 0;
  Sums out = Sums::F32;
  Order order = Order::Rows;
  uint32_t small_most = kernels::linear::kPfSmallMaxRows;   // up to so many rows take the short chunks' tiles
  std::optional<Gate> gate{};                       // the product ends in this activation
  const float* column_scales = nullptr;             // F32: multiplied in, one a column (null: the matrix holds them)
  const char* narrow = nullptr;   // the binary of the short chunks' 64-column tile; null: every slab is whole tiles of 128
  uint32_t in_pitch = 0;          // the values from a row of `x` to the next; 0: K
  End end = End::Rounded;
  const float* add = nullptr;     // Added: another product's F32 rows, from the slab's first column on, at the output's pitch

  static std::string ending(End e) {
    const std::string bf16 = kernels::linear::pf_gemm_bf16c_variant();
    return e == End::SquaredRelu ? "relu2_" + bf16 : e == End::Added ? "sum_" + bf16 : bf16;
  }
  // Whether the short chunks' tiles leave what this product does.
  bool tiled() const { return gate ? gate->lie == Gate::Lie::Turns : out != Sums::Bf16; }
  // The short chunks' tile for `n` columns: kernels::linear::pf_small_tile's, or the 16-row one where the binaries or the rows'
  // room ask for it. Null: the 256-row tile.
  const kernels::linear::PfSmallTile* small(uint32_t rows, uint32_t room, uint32_t n) const {
    static constexpr kernels::linear::PfSmallTile k16{2, 2, 4}, k16Narrow{2, 2, 2};
    if (!tiled() || (rows > small_most && n % kTile == 0)) return nullptr;
    if (n % k16.cols() != 0) return &k16Narrow;
    const kernels::linear::PfSmallTile* const t = kernels::linear::pf_small_tile(rows);
    return !t || column_scales || round_up(rows, t->rows()) > room ? &k16 : t;
  }
  Binding bind(uint32_t rows, uint32_t room, uint32_t n) const {
    const char* const scaled = column_scales ? "_CS" : "";
    if (const kernels::linear::PfSmallTile* const t = small(rows, room, n))
      return {(t->sn == 2 ? std::string(narrow) : kernels::linear::pf_gemm_small_variant(t->na, t->nb, t->sn,
                                                                                                   gate.has_value())) + scaled,
              "linear_prompt_bf16_short", 16 * t->sn, n / t->cols(), round_up(rows, t->rows()) / t->rows()};
    const bool columns_first = order == Order::Columns;
    const std::string bf16 = kernels::linear::pf_gemm_bf16c_variant(columns_first);
    const std::string name = gate                ? gate->binary(kernels::linear::pf_gemm_silu_variant(columns_first), bf16)
                             : end != End::Rounded ? ending(end)
                             : out == Sums::Bf16 ? bf16
                                                 : kernels::linear::pf_gemm_variant(false, columns_first);
    return {name + (order == Order::RowGroups ? "_RG8" : "") + scaled, "linear_prompt_bf16", 512, round_up(rows, kTile) / kTile,
            n / kTile};
  }
  // `x`: bf16 [rows][K]. `slab`: bf16 [K][n]. `to`: the rows' first column of the slab, at `pitch` elements a row.
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, uint32_t room, const void* x, const void* slab,
              uint32_t n, void* to, uint32_t pitch) const {
    const Binding b = bind(rows, room, n);
    const uint32_t from = in_pitch != 0 ? in_pitch : K;
    if (const kernels::linear::PfSmallTile* const t = small(rows, room, n)) {
      const uint32_t M = round_up(rows, t->rows());
      if (column_scales) return run(kernel, launch, b, x, slab, to, M, K, n, from, n, pitch, column_scales);
      return run(kernel, launch, b, x, slab, to, M, K, n, from, n, pitch);
    }
    const uint32_t M = round_up(rows, kTile);
    const uint64_t none = 0;   // a batch of one: no strides
    const void* const last = gate ? gate->table : column_scales ? column_scales : add;
    if (last) return run(kernel, launch, b, x, slab, to, M, K, n, from, n, pitch, none, none, none, last);
    run(kernel, launch, b, x, slab, to, M, K, n, from, n, pitch, none, none, none);
  }
};

// A chunk's rows times a weight, over bf16 columns. An int4 weight of a short chunk is read as it is; every other is
// unpacked, `columns` of it at a time, or lies unpacked for the session.
struct PromptLinear {
  Matrix w{};
  DenseProduct product{};                         // K is the weight's
  uint32_t direct_most = 0;                       // Int4: up to so many rows read the weight as it is (the settings' prompt.direct_rows)
  uint32_t columns = kernels::linear::kPfSlabWidth;       // a slab's
  void* slab = nullptr;                           // room for one slab, bf16 [K][columns]
  const void* unpacked = nullptr;                 // every slab, one behind the other (null: none)

  // The tile that reads the int4 weight as it is, or null.
  const kernels::linear::PfSmallTile* direct(uint32_t rows) const {
    if (w.form != Matrix::Form::Int4 || w.layout > 1 || rows > direct_most || !product.tiled()) return nullptr;
    const kernels::linear::PfSmallTile* const t = kernels::linear::pf_q4_tile(rows, product.gate.has_value());
    return t && w.N % t->cols() == 0 ? t : nullptr;
  }
  // The columns of the slab that begins at n0: what is left of N in whole tiles of 256, or as it is where a narrower
  // tile reads it.
  uint32_t width(uint32_t n0) const {
    const uint32_t left = w.N - n0;
    return left >= columns ? columns : product.narrow ? left : round_up(left, DenseProduct::kTile);
  }

  // Whether whole tiles of 256 rows take these: the smaller ones leave their sums as they are.
  bool whole_tiles(uint32_t rows, uint32_t room) const {
    if (direct(rows)) return false;
    for (uint32_t n0 = 0; n0 < w.N; n0 += columns)
      if (product.small(rows, room, width(n0))) return false;
    return true;
  }

  // `unpack(to, n0, n)` appends what writes columns [n0, n0 + n) of the weight to `to`, bf16 [K][n].
  template <class Kernel, class Launch, class Unpack>
  void record(Kernel&& kernel, Launch&& launch, Unpack&& unpack, uint32_t rows, uint32_t room, const void* x, void* out,
              uint32_t pitch) const {
    if (const kernels::linear::PfSmallTile* const t = direct(rows)) {
      const bool silu = product.gate.has_value(), shared_gate = silu && t->nb == 1;
      const uint32_t M = round_up(rows, t->rows());
      const Binding b{shared_gate ? kernels::linear::pf_gemm_q4_slm_variant(t->na, t->sn)
                                  : kernels::linear::pf_gemm_q4_variant(t->na, t->nb, t->sn, w.layout, silu),
                      "linear_prompt_int4", 16 * t->sn, w.N / t->cols(), M / t->rows()};
      return run(kernel, launch, b, x, w.data, w.scales, out, M, w.K, w.N, w.K, pitch);
    }
    DenseProduct p = product;
    p.K = w.K;
    for (uint32_t n0 = 0; n0 < w.N; n0 += columns) {
      const uint32_t n = width(n0);
      const void* from = slab;
      if (unpacked) from = static_cast<const uint8_t*>(unpacked) + size_t(n0) * w.K * 2;
      else unpack(slab, n0, n);
      if (product.column_scales) p.column_scales = product.column_scales + n0;
      if (product.add) p.add = product.add + n0;
      p.record(kernel, launch, rows, room, x, from, n, column(out, p.out, p.gate.has_value(), n0), pitch);
    }
  }
};

// The int4 weight's columns [n0, n0 + n) as bf16 [K][n]. `block_store`: whole slabs of 1,024, the same values by 2D block stores.
template <class Kernel, class Launch>
void unpack_int4(Kernel&& kernel, Launch&& launch, const Matrix& w, void* to, uint32_t n0, uint32_t n, bool block_store) {
  if (kernels::linear::pf_int4_slab_tail(w.N))   // its last slab is narrower
    return run(kernel, launch, Binding{kernels::linear::pf_int4_slab_variant(w.K, w.N, block_store, w.layout), "linear_unpack_int4", 0, n / 16, w.K / 64},
               w.data, w.scales, to, n0, n);
  run(kernel, launch,
      Binding{kernels::linear::pf_dequant_slab_variant(w.K, w.N, w.layout, block_store), "linear_unpack_int4_1024", 16,
              kernels::linear::kPfSlabWidth / 16, w.K / 64},
      w.data, w.scales, to, n0);
}

// A chunk's rows times a weight of packed 4-bit codes (Matrix::Form::Packed4): over the codes as they lie, for bf16 rows
// or int8 rows with a scale and the sums of their groups, or over the weight unpacked (DenseProduct). `binary`, `entry`
// and `lanes` are the build's, a work-group `rows_a_group` rows and `columns` outputs.
struct PromptPacked4 {
  Matrix w{};
  Binding build{};
  uint32_t rows_a_group = 0, columns = 0;
  std::optional<Gate> gate{};   // the product ends in this activation: [rows][N / 2], its table the last argument

  Binding bind(uint32_t rows) const {
    return {gate ? gate->binary("", build.binary) : build.binary, build.entry, build.lanes, padded(rows) / rows_a_group,
            w.N / columns};
  }
  // `x`: bf16 [rows][K]. `out`: [rows][N] in the build's form. Whole tiles of rows.
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* x, void* out) const {
    product(kernel, launch, rows, x, w.data, w.scales, w.offsets, out, padded(rows), w.K, w.N, w.K, pitch());
  }
  template <class Kernel, class Launch>
  void record_int8(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* values, const void* scales,
                   const void* sums, void* out) const {
    product(kernel, launch, rows, values, scales, sums, w.data, w.scales, w.offsets, out, padded(rows), w.K, w.N, pitch());
  }
  // The whole weight as bf16 [K][N]; `build` is the unpacker's.
  template <class Kernel, class Launch>
  void unpack(Kernel&& kernel, Launch&& launch, void* to) const {
    run(kernel, launch, Binding{build.binary, build.entry, build.lanes, w.N / 256, w.K / 8}, w.data, w.scales, w.offsets,
        to, w.K, w.N);
  }

 private:
  uint32_t padded(uint32_t rows) const { return round_up(rows, rows_a_group); }
  uint32_t pitch() const { return gate ? w.N / 2 : w.N; }
  template <class Kernel, class Launch, class... Args>
  void product(Kernel&& kernel, Launch&& launch, uint32_t rows, const Args&... args) const {
    if (gate) return run(kernel, launch, bind(rows), args..., gate->table);
    run(kernel, launch, bind(rows), args...);
  }
};

// --- a prompt, the int8 pass ---------------------------------------------------------------------------------------
// Rows and weight are multiplied by the same rotation of their inputs, blocks of 1,024 of them, and quantised to int8
// behind it: the product is the same, and no single input sets a row's scale.

inline constexpr uint32_t kRotation = 1024;
inline constexpr uint32_t rotated(uint32_t K) { return round_up(K, kRotation); }

// The rows' half: int8 [rows][rotated(K)] and a scale a row, of bf16 or `f32` rows.
struct RotatedRows {
  static constexpr uint32_t kShort = 256;   // the other block there are kernels for, whose rotation has its signs built in
  uint32_t K = 0;
  bool f32 = false;
  uint32_t block = kRotation;
  std::string binary{};         // blocks of 1,024: another build of the kernel (empty: the K's)
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* x, const void* signs, void* values,
              void* scales) const {
    if (block == kShort)
      return run(kernel, launch,
                 Binding{"linear_prompt_int8_rot256_K" + std::to_string(K) + (f32 ? "_F32" : ""), "linear_prompt_int8_rot256_quant",
                         16 * K / kShort, rows, 1},
                 x, values, scales);
    if (!binary.empty())
      return run(kernel, launch, Binding{binary, "linear_prompt_int8_quant", rotated(K) / kRotation * 16, rows, 1}, x, signs, values, scales, K);
    run(kernel, launch,
        Binding{kernels::fp32_form(kernels::linear::pf_quant_had_variant(K), f32), "linear_prompt_int8_quant",
            rotated(K) / kRotation * 16,
                rows, 1},
        x, signs, values, scales, K);
  }
};

// The weight's half: columns [n0, n0 + n) of an int4 weight as int8 [rotated(K) / 4][n] words of four inputs.
struct RotatedColumns {
  Matrix w{};
  const void* sign_bits = nullptr;   // the rotation's
  const void* inverse = nullptr;     // one over each column's scale
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, void* to, uint32_t n0, uint32_t n) const {
    run(kernel, launch,
        Binding{kernels::linear::pf_requant_rot_variant(w.layout, w.K != rotated(w.K)), "linear_prompt_int8_requant",
            256, n / 16,
                rotated(w.K) / kRotation},
        w.data, w.scales, sign_bits, inverse, to, n0, w.N, w.K, n);
  }
};

// Rotated rows times rotated columns.
struct Int8Product {
  uint32_t K = 0, N = 0;              // the rotated inputs, and the linear's whole outputs
  Sums out = Sums::F32;
  std::optional<Gate> gate{};         // the product ends in this activation
  bool row_groups = false;            // work-groups of 128 rows, 8 of them before the next columns
  void* split = nullptr;              // room for kSplitBytes: few outputs of many inputs are summed over slices of the inputs

  static constexpr size_t kSplitBytes = size_t(kernels::kBuiltXeCores) * 128 * 256 * 4;   // a 128 x 256 tile a core, int32
  // The slices of the inputs, one a core where the product alone leaves cores idle; 1: it is one launch.
  uint32_t slices(uint32_t rows, uint32_t n) const {
    const Binding b = bind(rows, n);
    const uint32_t groups = b.x * b.y;
    return split && !gate && tile(rows) == 128 && K >= 8192 && groups < kernels::kBuiltXeCores ? kernels::kBuiltXeCores / groups : 1;
  }
  // The rows of a work-group.
  uint32_t tile(uint32_t rows) const { return row_groups ? 128 : kernels::linear::pf_gemm_i8_wg_m(K, N, round_up(rows, 256)); }
  // `rows`: those the output has room for; the kernel stores no others.
  Binding bind(uint32_t rows, uint32_t n) const {
    const std::string sums = out == Sums::Bf16 ? "linear_prompt_int8_B16"
                                               : kernels::linear::pf_gemm_i8_variant(false, out == Sums::Residual);
    std::string name = gate ? gate->binary(kernels::fp32_form(kernels::linear::pf_gemm_i8_variant(true), out == Sums::F32), sums)
                            : sums;
    const uint32_t tile = this->tile(rows);
    if (row_groups) name = kernels::linear::pf_gemm_i8_m128_rg8_variant(name);
    else if (tile == 128) name = kernels::linear::pf_gemm_i8_m128_variant(name);
    return {name, "linear_prompt_int8", tile / 32 * 4 * 16, round_up(rows, tile) / tile,
            round_up(n, kernels::linear::kPfGemmI8WgN) / kernels::linear::kPfGemmI8WgN};
  }
  // `words`: [K / 4][n] at `words_pitch` columns a row; `scales`: one an output, from the first of the n on.
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* values, const void* row_scales,
              const void* words, uint32_t words_pitch, const void* scales, uint32_t n, void* to, uint32_t pitch) const {
    Binding b = bind(rows, n);
    if (gate)
      return run(kernel, launch, b, values, row_scales, words, scales, to, rows, K, n, K / 2, words_pitch, pitch,
                 gate->table);
    if (const uint32_t z = slices(rows, n); z > 1) {   // int32 sums are exact in any order: the same bytes
      b.binary = "linear_prompt_int8_M128_SK", b.z = z;
      run(kernel, launch, b, values, row_scales, words, scales, split, rows, K, n, K / 2, words_pitch, n);
      return run(kernel, launch,
                 Binding{out == Sums::Bf16 ? "linear_prompt_int8_skred_B16" : "linear_prompt_int8_skred", "linear_prompt_int8_skred", 256, n / 256, rows},
                 split, row_scales, scales, to, rows, n, pitch, z);
    }
    run(kernel, launch, b, values, row_scales, words, scales, to, rows, K, n, K / 2, words_pitch, pitch);
  }
};

// A chunk's rotated rows times an int4 weight, `columns` of it rotated at a time, or rotated for the session.
struct PromptInt8 {
  RotatedColumns weight{};
  const void* scales = nullptr;     // one an output
  Sums out = Sums::F32;
  std::optional<Gate> gate{};
  uint32_t columns = kernels::linear::kPfSlabWidth;
  void* slab = nullptr;             // room for one slab, int8 [rotated(K)][columns]
  const void* unpacked = nullptr;   // every slab, one behind the other (null: none)

  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* values, const void* row_scales, void* to,
              uint32_t pitch) const {
    const Matrix& w = weight.w;
    const Int8Product p{.K = rotated(w.K), .N = w.N, .out = out, .gate = gate};
    for (uint32_t n0 = 0; n0 < w.N; n0 += columns) {
      const uint32_t left = w.N - n0, n = left >= columns ? columns : round_up(left, kernels::linear::kPfGemmI8WgN);
      const void* words = slab;
      if (unpacked) words = static_cast<const uint8_t*>(unpacked) + size_t(p.K) * n0;
      else weight.record(kernel, launch, slab, n0, n);
      p.record(kernel, launch, rows, values, row_scales, words, n, static_cast<const float*>(scales) + n0, n,
               column(to, out, gate.has_value(), n0), pitch);
    }
  }
};

}  // namespace mqb::blocks
