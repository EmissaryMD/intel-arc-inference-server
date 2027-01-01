#pragma once
// The mixer of a gated delta net layer, once for every model: a causal convolution over the last positions, a state of
// one 128 x 128 matrix a value head that every position reads and rewrites, and the output's gate. The products around
// it (q || k || v || z in front, a || b beside it, the output's behind) are the linear layer's (mqb/blocks/linear.h). A
// block holds launches: a model gives its shape, its weights and buffers, and the two calls of mqb/blocks/launch.h.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <system_error>

#include "kernels/delta/kernels.h"
#include "kernels/kernels.h"
#include "kernels/residual/kernels.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/launch.h"

namespace mqb::blocks {

// The heads of the layer on this card. The convolution runs over the rows of q, k and v together.
struct DeltaHeads {
  static constexpr uint32_t kWidth = 128;
  uint32_t k = 16, v = 48;   // q has k's count
  uint32_t channels() const { return (2 * k + v) * kWidth; }
};

// --- a step --------------------------------------------------------------------------------------------------------

struct StepDelta {
  static constexpr uint32_t kLanes = 256;
  std::string binary{};    // kernels/delta/step.cl's build: the heads, the rows and how it keeps their states
  uint32_t v_heads = 0;
  uint32_t pieces = 4;     // the work-groups a head's 128 state columns run over

  // `qkvz`, `ab`: the products' fp32 rows. `weights`: the layer's small block. `ring`, `state`: the request's, in place.
  // `out`: fp32 [rows][v heads x 128]. `more`: what the build reads behind these (its kept rows, a row table).
  template <class Kernel, class Launch, class... More>
  void record(Kernel&& kernel, Launch&& launch, const void* control, const void* qkvz, const void* ab,
              const void* weights, const void* ring, const void* state, const void* out, const More&... more) const {
    run(kernel, launch, Binding{binary, "delta_step", kLanes, v_heads, pieces}, control, qkvz, ab, weights, ring, state,
        out, more...);
  }
  // The same with `more` made as the list is recorded, and over `runs` requests' runs of rows at once (the grid's third
  // dimension).
  template <class Kernel, class Launch>
  void record_runs(Kernel&& kernel, Launch&& launch, const void* control, const void* qkvz, const void* ab,
                   const void* weights, const void* ring, const void* state, const void* out, std::span<const Arg> more,
                   uint32_t runs) const {
    ArgList a;
    a.ptr(control).ptr(qkvz).ptr(ab).ptr(weights).ptr(ring).ptr(state).ptr(out).more(more);
    run_list(kernel, launch, {binary, "delta_step", kLanes, v_heads, pieces, runs}, a.all());
  }
};

// The gate over a step's rows: the state's output normed, times the gate of z, bf16 [rows][v heads x 128].
struct StepDeltaGate {
  std::string binary{};   // the heads, the rows and the gate's function are built in (kernels/residual/step.cl)
  uint32_t v_heads = 0, lanes = 128;

  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* qkvz, const void* state_out, const void* norm, void* to,
              uint32_t rows) const {
    run(kernel, launch, Binding{binary, "residual_step_gated_head", lanes, v_heads, rows}, qkvz, state_out, norm, to);
  }
};

// A layer's rows in a decode list, for every model with the net. Where something drafts, the rows a request kept of its last step
// wait beside its state: they go into it first, then the list's rows run from it and wait in turn, so that the state holds no row
// that may be dropped. Where nothing drafts the rows go into the state at once.
struct StepDeltaLayer {
  static constexpr uint32_t kMost = 16;       // the rows of one request that a launch steps; more go in a chain of launches
  static constexpr uint32_t kTogether = 8;    // the rows of a table's list that a launch steps by itself; past them one prepares every row's words
  static constexpr uint32_t kTableRows = 32;  // ... for a table of so many rows
  static constexpr uint32_t kLeast = 4;       // the rows the builds over requests side by side begin at

  DeltaHeads heads{};
  uint32_t layers = 1;               // of the net whose waiting rows a request keeps in a row: the next step's lie so many behind
  bool silu = true;                  // the gate's function; else a sigmoid
  const void* weights = nullptr;     // the layer's small block
  const void* norm = nullptr;        // the output's, in it
  // The list's rows: the products' (q || k || v || z, a || b), fp32 at so many columns a row, and the state's output.
  const float *sums = nullptr, *gates = nullptr;
  uint32_t sum_columns = 0, gate_columns = 0;
  float* out = nullptr;

  // A request's words and its memory of this layer. `waiting` null: nothing drafts.
  struct Request {
    const void* words = nullptr;
    const void *ring = nullptr, *state = nullptr, *waiting = nullptr;
  };
  // Draft trees: memory for the states a branch goes back to, and the rows' places in their trees (null: in the words).
  struct Tree {
    const void *states = nullptr, *rows = nullptr;
    void behind(ArgList& a) const {
      if (states) a.ptr(states);
      if (rows) a.ptr(rows);
    }
  };
  // Between the launches of a chain: the state and the convolution's rows.
  struct Chain {
    const void *state = nullptr, *rows = nullptr;
  };

  // `rows` rows of one request.
  template <class Kernel, class Launch>
  void step(Kernel&& kernel, Launch&& launch, uint32_t rows, const Request& q, const Tree& tree = {}, const Chain& chain = {}) const {
    ArgList more;
    if (!q.waiting) return go(kernel, launch, kernels::delta::gdn_step_variant(rows, heads.k, heads.v), kPieces, q, more);
    more.ptr(q.waiting);
    if (rows > kMost) {
      more.ptr(chain.state).ptr(chain.rows);
      for (uint32_t r = 0; r < rows; r += kMost)
        go(kernel, launch, kernels::delta::gdn_step_chain_variant(r, layers, heads.k, heads.v), kPieces, q, more, r);
      return;
    }
    tree.behind(more);
    go(kernel, launch, form(kernels::delta::gdn_step_defer_variant(rows, layers, heads.k, heads.v), tree), waiting_pieces(), q, more);
  }

  // Several requests' rows, each of which a table names the request of. Every request's memory of the layer lies at one stride
  // behind `states`, `rings` and `waiting`; `first` is the first one's. `words`: room for the rows' prepared words.
  struct Table {
    const void *rows = nullptr, *states = nullptr, *rings = nullptr, *waiting = nullptr, *words = nullptr;
    Tree tree{};
  };
  template <class Kernel, class Launch>
  void step(Kernel&& kernel, Launch&& launch, uint32_t rows, uint32_t requests, const Request& first, const Table& t) const {
    const bool prepared = rows > kTogether;
    if (prepared) {
      ArgList a;
      a.ptr(first.words).ptr(sums).ptr(gates).ptr(weights).ptr(first.ring).ptr(t.rings).ptr(t.rows).ptr(t.words);
      if (t.tree.rows) a.ptr(t.tree.rows);
      run_list(kernel, launch, {form(kernels::delta::gdn_rows_prep_variant(layers, heads.k, heads.v), t.tree), "delta_rows_prep",
                                StepDelta::kLanes, heads.k, kTableRows}, a.all());
    }
    ArgList more;
    more.ptr(t.states).ptr(t.rings).ptr(t.rows);
    if (t.waiting) more.ptr(t.waiting);
    if (prepared) more.ptr(t.words);
    t.tree.behind(more);
    go(kernel, launch,
       form(prepared    ? kernels::delta::gdn_step_rows_wide_variant(layers, heads.k, heads.v)
            : t.waiting ? kernels::delta::gdn_step_rows_defer_variant(rows, layers, heads.k, heads.v)
                        : kernels::delta::gdn_step_rows_variant(rows, layers, heads.k, heads.v), t.tree),
       t.waiting ? waiting_pieces() : kPieces, first, more, 0, prepared ? requests : 1);
  }

  // Several requests' rows side by side in one launch, each request's memory an argument of its own: `requests`, the first
  // `n` of which hold rows, filled up to the places a build has. `each`: the most rows of one. `behind`: where each one's rows lie.
  template <class Kernel, class Launch>
  void step(Kernel&& kernel, Launch&& launch, std::span<const Request> requests, uint32_t n, uint32_t each, const ArgList& behind,
            const Tree& tree) const {
    const uint32_t rows = std::max(kLeast, each);
    ArgList more;
    more.ptr(requests[0].waiting);
    for (const Request& q : requests.subspan(1)) more.ptr(q.words).ptr(q.ring).ptr(q.state).ptr(q.waiting);
    more.more(behind.all());
    tree.behind(more);
    go(kernel, launch, form(kernels::delta::gdn_step_defer_runs_variant(rows, n, layers, heads.k, heads.v), tree),
       DeltaHeads::kWidth / kernels::delta::gdn_runs_cols(rows, n), requests[0], more, 0, n);
  }

  // The state's output normed, times the gate of z: bf16 [rows][v heads x 128].
  template <class Kernel, class Launch>
  void gate(Kernel&& kernel, Launch&& launch, uint32_t rows, void* to) const {
    StepDeltaGate{kernels::residual::prep_gated_head_variant(rows, heads.k, heads.v) + (silu ? "" : "_SIG"), heads.v}
        .record(kernel, launch, sums, out, norm, to, rows);
  }

 private:
  static constexpr uint32_t kPieces = DeltaHeads::kWidth / 32;   // a head's state where no row waits, 32 columns a work-group
  uint32_t waiting_pieces() const { return DeltaHeads::kWidth / kernels::delta::gdn_defer_cols(heads.v, layers); }
  static std::string form(std::string build, const Tree& tree) { return tree.states ? build + "_TREE" : build; }
  // One launch over the rows from `r` on, of `q`'s state or over `runs` requests'.
  template <class Kernel, class Launch>
  void go(Kernel&& kernel, Launch&& launch, const std::string& build, uint32_t pieces, const Request& q, const ArgList& more,
          uint32_t r = 0, uint32_t runs = 1) const {
    StepDelta{build, heads.v, pieces}.record_runs(kernel, launch, q.words, sums + size_t(r) * sum_columns, gates + size_t(r) * gate_columns,
                                                  weights, q.ring, q.state, out + size_t(r) * heads.v * DeltaHeads::kWidth, more.all(), runs);
  }
};

// --- a prompt ------------------------------------------------------------------------------------------------------

// Consecutive rows of one layer, 64 at a time against the state (the WY form): six launches a call, on the state and the
// convolution ring a step reads and in a step's layouts, so a step goes on behind the last row. The convolution reads three
// rows in front of a call. The first call's come out of the ring by a launch of their own; a call that continues the one
// before finds them in front of its products' rows, and has a launch less where the build holds the front that reads them
// there. Where it holds the front that has the gate's work in it, every call has one launch for the two.
struct PromptDelta {
  static constexpr uint32_t kRows = 64;        // of a piece whose rows the scan takes at once
  static constexpr uint32_t kLaunches = 6;     // a call's at most, the first of a record()
  static constexpr uint32_t kBefore = 3;       // the rows in front of a call that its convolution reads

  // Rows of the products, and where the gated rows go: bf16 `y`, or (the int8 pass) rotated and quantised as the
  // output's product reads them, `values` int8 [n][v heads x 128] and a scale a row.
  struct Call {
    uint32_t pos = 0, n = 0;
    const void* qkvz = nullptr;
    const void* ab = nullptr;
    void* y = nullptr;
    void *values = nullptr, *scales = nullptr;
  };
  // What a call leaves for its own later launches; one set serves every call of a record().
  struct Scratch {
    void *seed = nullptr, *rows = nullptr, *gates = nullptr, *beta = nullptr;   // the ring's last rows; q, k, v; a, b
    void *w = nullptr, *u = nullptr, *a2 = nullptr, *out = nullptr;             // the pieces' factors; the state's output
  };
  // ... in bytes, for calls of at most `n` rows, a multiple of kRows
  struct ScratchBytes {
    size_t seed = 0, rows = 0, gates = 0, beta = 0, w = 0, u = 0, a2 = 0, out = 0;
  };
  static constexpr ScratchBytes scratch_bytes(DeltaHeads h, size_t n) {
    const size_t channels = h.channels(), v = h.v;
    return {.seed = 3 * channels * 2, .rows = n * channels * 2, .gates = n * v * 4, .beta = n * v * 4, .w = n * v * 128 * 2,
            .u = n * v * 128 * 2, .a2 = n / kRows * v * kRows * kRows * 4, .out = n * v * 128 * 4};
  }

  DeltaHeads heads{};
  std::string front{}, intra{}, head{};   // the binaries that differ by the rows' form and the gate's function
  bool words = false;                     // the products' rows are bf16 words, not fp32
  uint32_t ab_pitch = 128;                // of a || b's fp32 rows; past 128 the gate's binary is built for it
  const void* weights = nullptr;          // the layer's small block
  const void* norm = nullptr;             // the output's, in it
  void *state = nullptr, *ring = nullptr;
  const void* signs = nullptr;            // the rotation's, for `values`
  Scratch s{};

  // Whether `c` goes on behind `before`, so that the rows in front of it are the products' of that call, still in place.
  bool continues(const Call& before, const Call& c) const {
    const size_t row = size_t(heads.channels() + heads.v * DeltaHeads::kWidth) * (words ? 2 : 4);
    return before.n >= kBefore && c.pos == before.pos + before.n &&
           c.qkvz == static_cast<const uint8_t*>(before.qkvz) + before.n * row;
  }
  // The front that takes the rows in front of a call from the products: `front`'s arguments, then how many of them it
  // reads there, 0 for none. Empty where the build holds none, and then every call has a launch that lifts them out of the ring.
  std::string chained() const { return built(front + "_CH"); }
  // The same with the gate's work in the launch: those arguments, then a || b, the gates and beta. Empty: two launches.
  std::string gated_front() const {
    return built(front + "_CHG" + (ab_pitch == 128 ? std::string() : "_AB" + std::to_string(ab_pitch)));
  }
  // `name` where the build holds the binary, else empty.
  static std::string built(std::string name) {
    std::error_code error;
    return std::filesystem::exists(kernels::variant_path(kernels::kernel_dir(), name), error) ? name : std::string();
  }

  // `together(shared, launches)` runs launches that do not depend on each other side by side; `shared`: a buffer several
  // of them read, or null. The next call's seed reads the ring this call's front wrote and may overwrite the seed rows
  // from then on; its front and gate may overwrite q, k, v and the gates once this call's scan, their last reader, is
  // done: so those three run beside this call's intra and head, which touch none of what they write.
  template <class Kernel, class Launch, class Together>
  void record(Kernel&& kernel, Launch&& launch, Together&& together, std::span<const Call> calls) const {
    if (calls.empty()) return;
    const auto go = [&](std::string binary, const char* entry, uint32_t x, uint32_t y, const auto&... args) {
      run(kernel, launch, Binding{std::move(binary), entry, 0, x, y}, args...);
    };
    const std::string conv = kernels::delta::pf_gdn_conv_variant(heads.k, heads.v);
    const uint32_t channel_groups = heads.channels() / 256;
    const auto pieces = [](const Call& c) { return round_up(c.n, kRows) / kRows; };
    const std::string both = gated_front(), chain = both.empty() ? chained() : std::string();
    const auto behind = [&](size_t i) {
      return !(both.empty() && chain.empty()) && i > 0 && continues(calls[i - 1], calls[i]);
    };
    // the ring's three rows in front of the call
    const auto seed = [&](const Call& c) { go(conv, "delta_prompt_seed", channel_groups, 1, ring, s.seed, c.pos); };
    // the convolution with its SiLU, q and k normed; the ring takes the last rows
    const auto convolve = [&](size_t i) {
      const Call& c = calls[i];
      const uint32_t groups = round_up(c.n, 32) / 32;
      if (chain.empty())
        go(front, "delta_prompt_front", channel_groups, groups, c.qkvz, s.seed, weights, s.rows, ring, c.pos, c.n);
      else
        go(chain, "delta_prompt_front", channel_groups, groups, c.qkvz, s.seed, weights, s.rows, ring, c.pos, c.n,
           behind(i) ? kBefore : 0u);
    };
    // a and b to the heads' scalars, the decay summed within each piece
    const auto gate = [&](const Call& c) {
      go(ab_pitch == 128 ? conv : kernels::delta::pf_gdn_gate_gemm_variant(heads.k, heads.v, ab_pitch),
          "delta_prompt_gate", heads.v,
         pieces(c), c.ab, weights, s.gates, s.beta, c.n);
    };
    // the two for call `i`, side by side or in one launch: the front's work-groups of 32 rows, the gate's beside them, eight
    // heads a column and half of these a row
    const auto open = [&](size_t i) {
      const Call& c = calls[i];
      if (both.empty()) return convolve(i), gate(c);
      go(both, "delta_prompt_front_gate", channel_groups + heads.v / 8, 2 * pieces(c), c.qkvz, s.seed, weights, s.rows, ring,
         c.pos, c.n, behind(i) ? kBefore : 0u, c.ab, s.gates, s.beta);
    };
    // what a piece's rows are to each other, solved: its factors for the scan
    const auto within = [&](const Call& c) {
      go(intra, "delta_prompt_intra", heads.v, pieces(c), s.rows, s.gates, s.beta, s.w, s.u, s.a2, c.n);
    };
    // piece after piece through the state, the only launch that writes it. 24 heads run 16 of its columns a work-group:
    // at 32 their 96 work-groups leave a part of the card idle
    const auto scan = [&](const Call& c) {
      const bool narrow = heads.v == 24;
      go(kernels::delta::pf_gdn_scan_variant(heads.k, heads.v) + (narrow ? "_OB_V16" : "_OB"),
          "delta_prompt_scan_dpas_split",
         heads.v, narrow ? 8 : 4, s.rows, s.w, s.u, s.a2, s.gates, state, s.out, c.n);
    };
    const auto gated = [&](const Call& c) {
      if (c.values) go(head, "delta_prompt_head_quant", 1, c.n, c.qkvz, s.out, norm, signs, c.values, c.scales);
      else go(head, "delta_prompt_head_sg", heads.v / 8, c.n, c.qkvz, s.out, norm, c.y, c.n);
    };

    // A group holds launches of one register count only (the scan's may differ): between two counts the card drains, and
    // nothing overlaps.
    seed(calls[0]);
    together(weights, [&] { open(0); });
    for (size_t i = 0; i < calls.size(); ++i) {
      const Call* const next = i + 1 < calls.size() ? &calls[i + 1] : nullptr;
      together(nullptr, [&] {
        within(calls[i]);
        if (next && !behind(i + 1)) seed(*next);
      });
      scan(calls[i]);
      together(weights, [&] {
        gated(calls[i]);
        if (next) open(i + 1);
      });
    }
  }
};

}  // namespace mqb::blocks
