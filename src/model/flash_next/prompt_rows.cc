#include "model/flash_next/prompt_rows.h"

#include <algorithm>
#include <utility>

namespace model::flash_next {

PromptRows::PromptRows(const Qwen4ExpDesc& d, qwen4::Q4PleReader& reader, std::vector<qwen4::Q4PleStage*> stages)
    : desc_(d), reader_(reader), names_(std::make_shared<qwen4::Q4PleIds>(d)), stages_(std::move(stages)) {}

size_t PromptRows::start(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows, uint8_t* to,
                         std::function<void()> there) {
  if (!reads_) reads_.emplace();
  return reads_->start(*stages_[request], base, ids, pos, rows, to, std::move(there));
}

std::shared_ptr<void> PromptRows::expect(std::span<const uint32_t> prompt, uint32_t from, uint32_t rows) {
  const uint32_t base = from - std::min(from, qwen4::Q4PleStage::kReach);
  return reader_.expect([names = names_, ids = std::vector<uint32_t>(prompt.begin() + base, prompt.begin() + from + rows),
                         base, from, rows] {
    return names->of_range(from, rows, [&](uint32_t q) { return ids[q - base]; });
  });
}

}  // namespace model::flash_next
