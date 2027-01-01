#pragma once
// The two forms Inkling 2 Mini's experts are stored in, a layer at a time, as mqb/blocks/expert_format.h asks for them:
// NVFP4 (4-bit floats in blocks of 16 under an 8-bit float scale) and MXFP8 (8-bit floats in blocks of 32). The binaries
// are those of src/kernels/experts/.
#include "common/expert_fp.h"
#include "mqb/blocks/expert_layer.h"

namespace model::inkling2 {

class FpExperts final : public mqb::blocks::ExpertFormat {
 public:
  explicit constexpr FpExperts(common::ExpertFpFormat fp) : fp_(fp) {}
  Bytes bytes(const mqb::blocks::ExpertWidths& w) const override;
  // More than one row: each expert of the rows' union read once for every row that chose it, a row's sums the one-row
  // kernels'.
  mqb::blocks::ExpertRows::Order order(uint32_t rows, bool, const mqb::blocks::ExpertWeights&) const override {
    return rows == 1 ? mqb::blocks::ExpertRows::Order::Each : mqb::blocks::ExpertRows::Order::Planned;
  }
  mqb::blocks::Binding route(const mqb::blocks::ExpertWidths& w, uint32_t rows) const override;
  mqb::blocks::ExpertShape shape(const mqb::blocks::ExpertWidths& w) const override;
  mqb::blocks::ExpertSort sort(const mqb::blocks::ExpertWidths& w) const override;
  bool int8_rows(const mqb::blocks::ExpertWeights& w) const override { return w.up8 != nullptr; }   // over the layer's rotated s4 copy
  mqb::blocks::Binding bind(mqb::blocks::ExpertPart part, const mqb::blocks::ExpertStep& s) const override;
  void rows(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;
  bool products(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;

 private:
  common::ExpertFpFormat fp_;
};

const mqb::blocks::ExpertFormat& expert_form(common::ExpertFpFormat fp);

}  // namespace model::inkling2
