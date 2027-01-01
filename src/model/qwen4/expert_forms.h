#pragma once
// The forms Qwen4-35B-A3B's and Qwen3.8-Flash-Next's experts are stored in, as mqb/blocks/expert_format.h asks for them:
// int4 in groups of 64, int3 (a layer at a time, its inputs turned by a rotation in front of both products) and int8. The
// drafting layer's shared expert is bf16. The binaries are those of src/kernels/experts/.
#include "kernels/experts/kernels.h"
#include "kernels/shapes.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/experts/facts.h"

namespace model::qwen4 {

class Int4Experts : public mqb::blocks::ExpertFormat {
 public:
  explicit constexpr Int4Experts(const kernels::ShapeSet& sh) : sh_(sh) {}
  Bytes bytes(const mqb::blocks::ExpertWidths& w) const override;
  mqb::blocks::ExpertRows::Order order(uint32_t rows, bool several, const mqb::blocks::ExpertWeights& w) const override;
  mqb::blocks::Binding bind(mqb::blocks::ExpertPart part, const mqb::blocks::ExpertStep& s) const override;
  mqb::fiber::tp::Wait wait() const override { return mqb::fiber::tp::Wait::Pair; }
  mqb::blocks::Binding route(const mqb::blocks::ExpertWidths& w, uint32_t rows) const override;
  static mqb::blocks::ExpertShape shape_of(const mqb::blocks::ExpertWidths& w);
  mqb::blocks::ExpertShape shape(const mqb::blocks::ExpertWidths& w) const override { return shape_of(w); }
  mqb::blocks::ExpertSort sort(const mqb::blocks::ExpertWidths& w) const override;
  bool int8_rows(const mqb::blocks::ExpertWeights&) const override { return true; }
  void rows(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;
  bool products(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;
  const mqb::experts::cpu::Expert* on_cpu(const mqb::blocks::ExpertWidths& w) const override;

 protected:
  // The build of a prompt's binary over this form's matrices.
  virtual std::string form(std::string binary) const { return binary; }
  mqb::blocks::ExpertProduct product(const mqb::blocks::ExpertChunk& c, std::string binary, uint32_t outputs, uint32_t columns,
                                     const void* weights, const void* shared) const;
  // `rows` of bf16 at `x` as int8 (experts_prompt_int8_quant), and the sorted ones copied out of them.
  void quantise(const mqb::blocks::ExpertChunk& c, const std::string& binary, const void* x, const mqb::blocks::Int8Rows& q,
                mqb::blocks::Recorder& to) const;
  void gather(const mqb::blocks::ExpertChunk& c, const std::string& binary, const void* x, mqb::blocks::Recorder& to) const;
  const kernels::ShapeSet& sh_;
};

class Int3Experts final : public Int4Experts {
 public:
  using Int4Experts::Int4Experts;
  Bytes bytes(const mqb::blocks::ExpertWidths& w) const override;
  mqb::blocks::Binding bind(mqb::blocks::ExpertPart part, const mqb::blocks::ExpertStep& s) const override;
  void more_up(const mqb::blocks::ExpertStep& s, mqb::blocks::ArgList& a) const override;
  void before_up(const mqb::blocks::ExpertStep& s, mqb::blocks::Recorder& to) const override;
  void before_down(const mqb::blocks::ExpertStep& s, mqb::blocks::Recorder& to) const override;
  void rows(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;
  bool products(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;
  const mqb::experts::cpu::Expert* on_cpu(const mqb::blocks::ExpertWidths&) const override { return nullptr; }
};

class Int8Experts final : public Int4Experts {
 public:
  using Int4Experts::Int4Experts;
  Bytes bytes(const mqb::blocks::ExpertWidths& w) const override;
  mqb::blocks::Binding bind(mqb::blocks::ExpertPart part, const mqb::blocks::ExpertStep& s) const override;
  const mqb::experts::cpu::Expert* on_cpu(const mqb::blocks::ExpertWidths&) const override { return nullptr; }

 protected:
  std::string form(std::string binary) const override { return kernels::experts::x8_variant(binary); }
};

class Bf16Expert final : public mqb::blocks::ExpertFormat {
 public:
  Bytes bytes(const mqb::blocks::ExpertWidths& w) const override;
};

// Layer `layer`'s; past the model's last one the drafting layer's. `d`: the model's descriptor, or a card's part of it.
const mqb::blocks::ExpertFormat& expert_format(const Qwen4ExpDesc& d, uint32_t layer);
// The first product of an int4 or int8 layer's chunk reads its routed rows gathered (ExpertChunk::gathered), not in place.
bool first_gathers(const mqb::blocks::ExpertChunk& c);
const mqb::blocks::ExpertFormat& bf16_expert();
// What a model says of its experts on `cards` cards; of a dense one: that it has none.
mqb::experts::Facts routed_of(const Qwen4ExpDesc& one, uint32_t cards);

}  // namespace model::qwen4
