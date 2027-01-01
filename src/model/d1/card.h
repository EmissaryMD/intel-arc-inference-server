#pragma once
// d1-Omni-2B's or d1-2B's share on its card, bf16: a chunk's runs - each a request's state and the questions behind it -
// through LFM3's 24 layers at once (no K/V rows, no state kept: d1 answers at rows of its prompt). The full layers see by
// sets (a state row sees every row, every row the state, a question's row its own question), the sliding ones a window of
// 256. What a run hands back is the final-normed hidden of the rows asked and the tied head's logits, over the whole
// vocabulary or only at the ids a row asks (an option's softmax reads nothing else; the vocabulary's logsumexp cancels
// in it).
//
// Several runs lie one after another in the rows: the kernels that read across rows take their SEGS builds and stop at
// each row's run (seg [C][4]: its first row, its end, the end of its state, spare), so each run's rows are the bytes it
// has alone; one run keeps the plain builds.
//
// A file's rows (d1-Omni-2B's audio, Placed::files) are written over the embedding right after the gather; every later
// launch reads them as it reads any row, under both passes.
//
// The int8 pass (mqb/blocks/prompt_product.h says which rows a product reads): every layer linear int8 x int8 from our AutoRound export of the model (int8_export.h:
// urakozz/d1-Omni-2B-W8A8-AutoRound or urakozz/d1-2B-W8A8-AutoRound, d1-w8a8.safetensors: the int8 of W R_K per
// output channel, VNNI-4, one slab over all its padded columns), the linear's bf16 input rotated by R_K and quantised
// a row (linear_prompt_int8_quant), y = acc x row scale x column scale (linear_prompt_int8); the norm before in_proj, q||k||v||gate and
// gate||up writes their rows rotated and quantised itself, the sandwich and that norm in one launch
// (residual_prompt_sandwich_norm_quant), and so does the conv before out_proj (residual_short_conv_quant). The attention, the norms,
// the conv taps and the head stay bf16.
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "model/d1/lfm3.h"
#include "model/d1/weights.h"
#include "model/reader_card.h"
#include "mqb/blocks/buffers.h"
#include "mqb/blocks/prompt_product.h"
#include "mqb/media_tower/media.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/units.h"

namespace model::d1 {

inline constexpr uint32_t kRunRows = 65536;    // a run's most rows, and a chunk's (the norms' compiled row stride)

// The rows of a full layer each row of a run sees past the state: [first, end) of its set. `sets`: mqb::prefill::Run::sets.
std::vector<uint32_t> set_spans(std::span<const int32_t> sets, uint32_t rows);

// The card's scratch (mqb/blocks/buffers.h), a chunk's rows.
template <class T>
struct RowsOf {
  T ids{}, resid{}, x{}, part{}, y{}, h{}, aq{}, k{}, v{}, gate{}, span{};
  T seg{};                    // the row table of several runs
  T sumsq{};
  T xq{}, xs{}, sk{};         // where linears read int8 rows: the rotated rows, their scales, the sums over slices of the inputs
  T head_idx{};               // a batch's head rows, then the ids it asks, each once
  T head_x{}, head_w{};       // the hidden rows of the first, the embedding rows of the others
  T logits{};
};
RowsOf<size_t> rows_of(const model::Lfm3Desc& d, const mqb::blocks::PromptForms& forms, uint32_t rows);

class Card final : public ReaderCard, private mqb::prefill::PromptUnits {
 public:
  // `rows`: a run's and a chunk's most; the scratch is made for them.
  Card(l0::Context& ctx, const std::string& snapshot, mqb::prefill::Pass pass, uint32_t rows);
  ~Card() override;
  // What it takes, before anything is loaded: memory()'s sums, byte for byte.
  static Memory plan(const model::Lfm3Desc& d, mqb::prefill::Pass pass, uint32_t rows);

  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override;
  Memory memory() const override;

 private:
  struct Layer;
  using Product = mqb::blocks::PromptProduct;
  struct Head;
  mqb::prefill::Room room(mqb::prefill::Pass pass) const override;
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  ReadOut read(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part, const mqb::prefill::Reads& reads) override;
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override;
  void dropped() override;
  void head(uint32_t request) override;

  // The product with `w` over a chunk of C rows, which a step in front leaves in `x` where they are bf16.
  Product product(const mqb::blocks::Matrix& w, uint32_t C, const l0::Mem& x) const;
  // Its rows into `out`; `gated`: gate || up, behind its SiLU.
  void linear(Product p, uint32_t C, l0::Mem& out, bool gated = false);
  template <class T>
  T* stage(size_t n);   // host memory until the call has ended

  l0::Context& ctx_;
  model::Lfm3Desc d_;
  const mqb::blocks::PromptForms forms_;
  const uint32_t rows_;
  std::optional<mqb::prefill::Context> cx_;   // over the card's prompt list
  mqb::prefill::KernelCache kc_;
  Weights w_;
  std::vector<Layer> layers_;   // the linears of w_ as their launches read them
  std::unique_ptr<l0::Mem> ctrl_;
  size_t weight_bytes_ = 0;
  RowsOf<mqb::blocks::Buffer> b_;
  // the call's: its runs, its host memory, and the heads whose logits end() rounds
  std::span<const mqb::prefill::Run> runs_{};
  std::vector<std::unique_ptr<l0::Mem>> host_;
  std::vector<std::unique_ptr<Head>> heads_;
};

}  // namespace model::d1
