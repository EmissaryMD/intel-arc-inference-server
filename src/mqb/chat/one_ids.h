#pragma once
// Which texts one id writes, for what a chat format builds out of single ids (HeaderRules).
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "mqb/chat/tokenizer.h"

namespace mqb::chat {

// A text's one id, where one id writes exactly it: asked of the tokenizer once and kept across the requests, whose threads
// ask at the same time.
class OneIds {
 public:
  std::optional<uint32_t> of(const std::string& text, TokIface& tok) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (const auto it = ids_.find(text); it != ids_.end()) return it->second;
    const std::vector<uint32_t> ids = tok.encode(text);
    return ids_.emplace(text, ids.size() == 1 && tok.decode(ids) == text ? std::optional(ids[0]) : std::nullopt).first->second;
  }

 private:
  std::mutex mu_;
  std::map<std::string, std::optional<uint32_t>> ids_;
};

}  // namespace mqb::chat
