#pragma once
// The rows of the n-gram table a prompt reads, from the drive (--n-gram-location ssd): which rows of the table a position
// names, and the reader that brings them. XMXCaesar has them read while the cards read the prompt (mqb/prefill/host_rows.h).
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "model/flash_next/ple_stage.h"
#include "mqb/prefill/host_rows.h"

namespace model::flash_next {

class PromptRows final : public mqb::prefill::HostSource {
 public:
  // `stages[r]`: request r's history of ids. They and the reader outlive this.
  PromptRows(const Qwen4ExpDesc& d, qwen4::Q4PleReader& reader, std::vector<qwen4::Q4PleStage*> stages);
  size_t row_bytes() const override { return qwen4::Q4PleStage::row_bytes(desc_); }
  size_t start(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows, uint8_t* to,
               std::function<void()> there) override;
  void hand(size_t n) override { reads_->hand(n); }
  void wait(size_t n) override { reads_->wait(n); }
  void over() noexcept override { reads_.reset(); }   // waits for what was started
  void warm(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows) override {
    stages_[request]->warm(base, ids, pos, rows);
  }
  void read(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t rows) override { stages_[request]->note(base, ids, rows); }
  size_t cached() const override { return reader_.cache_rows() / qwen4::Q4PleIds::kHeads; }
  std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from, uint32_t rows) override;

 private:
  const Qwen4ExpDesc& desc_;
  qwen4::Q4PleReader& reader_;
  std::shared_ptr<const qwen4::Q4PleIds> names_;
  std::vector<qwen4::Q4PleStage*> stages_;
  std::optional<qwen4::Q4PleChunks> reads_;   // the call's
};

}  // namespace model::flash_next
