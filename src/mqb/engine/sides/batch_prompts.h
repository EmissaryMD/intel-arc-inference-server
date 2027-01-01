#pragma once
// XMXCaesar as the rounds see it: what a call may hold with the settings' times, and a call over a copy, each request
// left where its rows ended.
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "mqb/andermatt/parts.h"
#include "mqb/prefill/xmx_caesar.h"

namespace mqb::engine {

class Copy;

class BatchPrompts final : public andermatt::Prompts {
 public:
  // A request stands at a snapshot point of a call that runs: its state there may be saved now.
  using Stored = std::function<void(andermatt::Request request, uint32_t at)>;
  BatchPrompts(Copy& copy, std::vector<andermatt::Timed> call_ms, Stored stored);

  const andermatt::PromptFacts& facts() const override { return facts_; }
  std::span<const uint32_t> read(std::span<const andermatt::PromptRun> runs, const std::function<bool()>& stop) override;

 private:
  Copy& copy_;
  Stored stored_;
  andermatt::PromptFacts facts_;
  std::vector<prefill::Run> runs_;
  std::vector<uint32_t> rows_;
};

}  // namespace mqb::engine
