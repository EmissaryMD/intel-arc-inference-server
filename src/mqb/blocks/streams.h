#pragma once
// A residual of three parallel streams and a plain one (kernels/residual/streams.cl), for any number of rows: what a
// sublayer writes and what the next ones read, in one launch.
#include <cstdint>
#include <string>

#include "mqb/blocks/ended_product.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/blocks/launch.h"
#include "mqb/blocks/linear.h"

namespace mqb::blocks {

struct Streams {
  static constexpr uint32_t kLanes = 256;
  uint32_t hidden = 0;
  std::string binary() const { return "residual_streams_D" + std::to_string(hidden); }

  // The rows of `table` with these numbers (null: in order) into every stream.
  struct Start {
    const void *table = nullptr, *ids = nullptr;
  };
  // The update: this card's fp32 parts, and the other card's through a mailbox; or both cards' as bf16 rows that lie there.
  // `gain`, `keep`: a value a stream. Null: nothing is written.
  struct Write {
    const void *gain = nullptr, *keep = nullptr;
    const void *part = nullptr, *more = nullptr;
    const ExpertMail* mail = nullptr;
    const void *own = nullptr, *peer = nullptr;
  };
  // A weighted sum of the streams through an RMSNorm: as bf16 rows, and rounded to E4M3 for 32 columns.
  struct Read {
    const void *mix = nullptr, *norm = nullptr;
    void *raw = nullptr, *fp8 = nullptr;
  };

  // `streams`: bf16 [rows][3][hidden].
  template <class Kernel, class Launch>
  void step(Kernel&& kernel, Launch&& launch, uint32_t rows, void* streams, const Start& start, const Write& w, const Read& a,
            const Read& b) const {
    const ExpertMail none{};
    const ExpertMail& m = w.mail ? *w.mail : none;
    run(kernel, launch, at("residual_streams_step", rows), streams, start.table, start.ids, w.part, w.more, m.out, m.in, m.state, m.spins,
        w.own, w.peer, w.gain, w.keep, a.mix, a.norm, a.raw, a.fp8, b.mix, b.norm, b.raw, b.fp8);
  }
  // The squared ReLU of fp32 rows [rows][n], as the second product reads it.
  template <class Kernel, class Launch>
  void squared_relu(Kernel&& kernel, Launch&& launch, uint32_t rows, uint32_t n, const void* x, void* y) const {
    run(kernel, launch, Binding{binary(), "residual_streams_relu2", 128, n / 256, rows}, x, y, n);
  }
  // The LayerNorm in front of a selection's query product, rounded for it. `weights`: the weights, then the biases.
  template <class Kernel, class Launch>
  void index_norm(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* x, const void* weights, void* y) const {
    run(kernel, launch, at("residual_streams_index_norm", rows), x, weights, static_cast<const float*>(weights) + hidden, y);
  }

  // The plain residual: a base row (`start`) and bf16(part + more) behind it, each where given, into `sum`; `a` and `b` read
  // the sum before it is rounded (their `mix` is unread). `pitch`: the values from a row of theirs to the next; `places`: the
  // rows of a.raw.
  struct Plain {
    Start start{};
    const void *part = nullptr, *more = nullptr;
    void* sum = nullptr;
    Read a{}, b{};
    uint32_t pitch = 0;
    const void* places = nullptr;
  };
  template <class Kernel, class Launch>
  void plain(Kernel&& kernel, Launch&& launch, uint32_t rows, const Plain& p) const {
    run(kernel, launch, at("residual_streams_plain", rows), p.start.table, p.start.ids, p.part, p.more, p.sum, p.pitch ? p.pitch : hidden,
        p.a.norm, p.a.raw, p.places, p.a.fp8, p.b.norm, p.b.raw);
  }
  // bf16(a + b) of fp32 rows.
  template <class Kernel, class Launch>
  void sum(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* a, const void* b, void* to) const {
    run(kernel, launch, at("residual_streams_sum", rows), a, b, to);
  }
  // A chunk's product `l`, F32 and whole tiles of columns, and what `end` makes of its sums, bf16 into `out` (EndedProduct): the
  // sums lie in `sums` where that is a launch of its own, as behind the smaller tiles of a short chunk.
  template <class Launch, class Unpack>
  void product(KernelSet& kernels, Launch&& launch, Unpack&& unpack, const PromptLinear& l, DenseProduct::End end, const model::InProduct& how,
               bool int8_pass, uint32_t rows, uint32_t room, const void* x, void* sums, void* out, const void* add = nullptr) const {
    const auto two = [&] {
      l.record(kernels, launch, unpack, rows, room, x, sums, l.w.N);
      if (end == DenseProduct::End::Added) sum(kernels, launch, rows, add, sums, out);
      else squared_relu(kernels, launch, rows, l.w.N, sums, out);
    };
    if (!l.whole_tiles(rows, room)) return two();
    EndedProduct::record(kernels, how, int8_pass, {{DenseProduct::ending(end), "linear_prompt_bf16"}}, [&] {
      PromptLinear one = l;
      one.product.out = Sums::Bf16, one.product.end = end, one.product.add = static_cast<const float*>(add);
      one.record(kernels, launch, unpack, rows, room, x, out, l.w.N);
    }, two);
  }
  // Rows of `from` to rows of `to`: `table` u32 [n][2], a pair whose first is ~0 none.
  template <class Kernel, class Launch>
  void copy(Kernel&& kernel, Launch&& launch, uint32_t n, const void* from, void* to, const void* table) const {
    run(kernel, launch, at("residual_streams_copy", n), from, to, table);
  }

 private:
  Binding at(const char* entry, uint32_t rows) const { return {binary(), entry, kLanes, 1, rows}; }
};

}  // namespace mqb::blocks
