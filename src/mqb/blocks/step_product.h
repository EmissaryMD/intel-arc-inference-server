#pragma once
// A product of a decode list, once for every model: the rows of a step, a verify or a draft times a weight. A model states what is
// true of the weight (Matrix, StepFacts) and where its sums cross to the other card (StepCrossing), a list what is true of its rows
// (StepRows). What follows is decided here:
//   the kernel     the row lists' one, by which a row has the same bits in every list; the one-row kernel where no other list computes
//                  these rows; rows in groups for a bf16 weight; or the one binary for any number of rows
//   the norm       whether the launch takes the norm in front of it in, and does the activation behind it too
//   the crossing   whether the launch sends its sums to the other card itself, or one behind it does
// A step's feed-forward (StepFeedForward) is two of them around an activation.
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "kernels/linear/kernels.h"
#include "mqb/blocks/launch.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/streams.h"

namespace mqb::blocks {

// What a model states of a weight, where its lists' rows could be multiplied in more than one way.
struct StepFacts {
  static constexpr uint32_t kEveryList = UINT32_MAX;
  // An integer weight's one-row kernel, which sums in another order than the row lists': for lists of up to so many rows, `always` or
  // where the rows are the list's alone (StepRows::alone).
  struct OneRow {
    uint32_t always = 0, alone = 0;
    uint32_t input_split = 1;   // Int8: the parts of K it sums side by side
  };
  // A bf16 weight's rows in groups of `rows` in lists of `from` rows on that are whole groups; the bits are the same. 0: never.
  struct Groups {
    uint32_t from = 0, rows = 0;
    const char* build = "";   // the grouped binaries' suffix
  };
  OneRow one_row{};
  Groups groups{};
  kernels::linear::GemvBf16Tiling tiling{0, 0};   // Bf16: another tiling than its shape's
  uint32_t columns = 0;                           // Bf16: the outputs somebody reads (0: all N)
  uint32_t at_once = 0;                           // Bf16: the most rows its binaries are built for (0: every list's)
  bool any_rows = false;                          // one binary at every number of rows (RowsLinear)
  uint32_t in_pitch = 0;                          // ... the values from a row of `x` to the next; 0: K
};

// A list's rows. `alone`: no other list computes them, so nobody compares their bits: a single draft's, a prompt's last.
struct StepRows {
  uint32_t rows = 1;
  bool alone = false;
};

// The norm in front of a product, for the launch that takes it in: the residual, its sums of squares in `groups` a row, the norm's
// weights, and the bf16 rows it leaves there: the normed ones, or the activation's.
struct StepNorm {
  const void *resid = nullptr, *squares = nullptr, *weights = nullptr;
  void* rows = nullptr;
  uint32_t groups = 0;
};

// Where a product's sums cross to the other card: out of the product's own launch, where the weight has a build that sends, or by a launch
// behind it (`behind`, over the sums, `out`, `counter` and `own`, where this card's part of what crosses stays).
struct StepCrossing {
  void *out = nullptr, *counter = nullptr, *own = nullptr;
  Binding behind{};
};

struct StepProduct {
  Matrix w{};
  StepFacts facts{};
  StepRows list{};
  std::optional<StepCrossing> crossing{};

  // Whether its rows run in groups.
  bool grouped() const {
    return w.form == Matrix::Form::Bf16 && facts.groups.from != 0 && list.rows >= facts.groups.from && list.rows % facts.groups.rows == 0;
  }
  // Whether its own launch sends its sums.
  bool sends() const { return crossing && crossing->behind.binary.empty(); }
  // Whether the weight has a build that takes the norm in front of it in, and whether that one does the activation too.
  bool takes_norm() const {
    const kernels::linear::SmallMTuning* const t = int4();
    return t && kernels::linear::gemm_sm_norm_x(list.rows, *t);
  }
  bool activates() const { return takes_norm() && kernels::linear::gemm_sm_silu_out(list.rows, *int4()); }
  // The partial sums an output it leaves: fp32 [slices()][rows][N].
  uint32_t slices() const { return facts.any_rows ? 1 : linear().slices(list.rows); }

  // Its binary, work-group and grid; over a weight whose rows take several launches the first one's.
  Binding bind(uint32_t norm_groups = 0) const {
    if (facts.any_rows) return RowsLinear{w}.bind(list.rows);
    const StepLinear l = linear();
    Binding b = l.bind(facts.at_once ? std::min(list.rows, facts.at_once) : list.rows);
    if (norm_groups) b.binary = kernels::linear::gemm_sm_norm_x_variant(list.rows, *int4(), norm_groups);
    else if (sends()) b.binary += "_tp";
    return b;
  }

  // What it left: so many slices of sums, or the rows of the activation behind it at StepNorm::rows.
  struct Left {
    uint32_t slices = 1;
    bool activated = false;
  };
  // `x`: the rows, bf16 [rows][K]. `out`: the sums. `norm`: the norm the launch in front left to a product that takes it in.
  template <class Kernel, class Launch>
  Left record(Kernel&& kernel, Launch&& launch, const void* x, void* out, const StepNorm* norm = nullptr) const {
    if (norm) return normed(kernel, launch, *norm, out);
    if (facts.any_rows) {
      RowsLinear{w}.record(kernel, launch, list.rows, x, out, facts.in_pitch);
      return {};
    }
    const StepLinear l = linear();
    if (!sends()) l.record(kernel, launch, list.rows, x, out);
    else l.as(kernel, launch, bind(), x, out, crossing->out, crossing->counter);
    if (crossing && !sends()) run(kernel, launch, crossing->behind, out, crossing->out, crossing->counter, crossing->own);
    return {l.slices(list.rows)};
  }
  // The rows in the form they have (Rows).
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const Rows& x, void* out) const {
    linear().record(kernel, launch, list.rows, x, out);
  }

 private:
  StepLinear linear() const {
    StepLinear l{.w = w, .tiling = facts.tiling, .columns = facts.columns, .at_once = facts.at_once};
    l.one_row = list.rows <= facts.one_row.always || (list.alone && list.rows <= facts.one_row.alone);
    l.input_split = facts.one_row.input_split;
    if (grouped()) l.groups = {facts.groups.rows, facts.groups.build};
    return l;
  }
  // The row lists' tuning of an int4 weight, or null.
  const kernels::linear::SmallMTuning* int4() const {
    return w.form == Matrix::Form::Int4 && !facts.any_rows ? linear().tuning(list.rows) : nullptr;
  }
  template <class Kernel, class Launch>
  Left normed(Kernel&& kernel, Launch&& launch, const StepNorm& n, void* out) const {
    const StepLinear l = linear();
    const Binding b = bind(n.groups);
    const bool active = activates();
    void* const to = active ? n.rows : out;
    if (kernels::linear::gemm_sm_norm_x_out(*int4())) l.as(kernel, launch, b, n.resid, to, n.squares, n.weights, n.rows);
    else l.as(kernel, launch, b, n.resid, to, n.squares, n.weights);
    return {l.slices(list.rows), active};
  }
};

// A step's feed-forward: the first product, the activation of its sums into bf16 rows, the second product over those. The
// activation: silu(gate) x up over sums in slices, or the squared ReLU of each.
struct StepFeedForward {
  using Activation = std::variant<StepSilu, Streams>;
  StepProduct up{}, down{};
  Activation activation{};
  void *sums = nullptr, *rows = nullptr;   // the first product's, the activation's

  // `x`: its rows; `norm`: the norm the first product takes in. `out`: the second one's sums.
  template <class Kernel, class Launch>
  StepProduct::Left record(Kernel&& kernel, Launch&& launch, const void* x, void* out, const StepNorm* norm = nullptr) const {
    if (!up.record(kernel, launch, x, sums, norm).activated) {
      if (const StepSilu* const silu = std::get_if<StepSilu>(&activation)) silu->record(kernel, launch, sums, rows, up.list.rows);
      else std::get<Streams>(activation).squared_relu(kernel, launch, up.list.rows, up.w.N, sums, rows);
    }
    return down.record(kernel, launch, rows, out);
  }
};

}  // namespace mqb::blocks
