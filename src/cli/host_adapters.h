#pragma once
// What b70-serve puts behind the server's interfaces for every model: the tokenizer, the chat template and the
// prefix cache's memory.
#include <sys/mman.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/tok_adapter.h"
#include "server/deps.h"
#include "mqb/chat/grammar.h"
#include "mqb/mnemosyne/host_pieces.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/streamer.h"
#include "tokenizer/tokenizer.h"

struct TemplateAdapter : mqb::chat::TemplateIface {
  explicit TemplateAdapter(const std::string& dir) : tmpl(dir) {}
  // the template from `file` ("" = the snapshot's own).
  TemplateAdapter(const std::string& dir, const std::string& file) : tmpl(dir, file) {}

  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                     bool enable_thinking) override {
    return tmpl.render(messages, tools, enable_thinking);
  }
  // the request's chat_template_kwargs as template variables.
  std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                 bool enable_thinking, const nlohmann::json& kwargs) override {
    return tmpl.render(messages, tools, enable_thinking, kwargs);
  }

  chat::Template tmpl;
};

// A chat format that builds its prompt without a Jinja template (mqb::chat::Facts::renders):
// the snapshot's template is not loaded and the server never renders through Minja.
struct NoTemplate : mqb::chat::TemplateIface {
  std::string render(const nlohmann::ordered_json&, const nlohmann::ordered_json&, bool) override {
    throw std::logic_error("this chat format renders without a chat template");
  }
};

// The prefix cache's memory: the process's own, laid out in pieces that go back to the machine one at a time when it is short
// (PrefixCache::ease). A card never touches it (mqb::mnemosyne::MQBCopier): short of memory, the machine moves some of it to
// the swap, and what waits for that is one of the copier's threads. A page takes memory once something is stored there. Large
// pages where the machine has some: a copy into memory for the first time then takes far fewer faults.
struct CacheMemory : mqb::mnemosyne::HostPieces {
  static constexpr size_t kUnit = size_t(64) << 10;
  static constexpr size_t kPiece = size_t(2) << 30;
  explicit CacheMemory(size_t bytes) : mqb::mnemosyne::HostPieces(kUnit) {
    for (size_t left = bytes / kUnit * kUnit; left > 0;) {
      const size_t n = left < kPiece ? left : kPiece;
      pieces_.push_back({map(n), n});
      if (!pieces_.back().at) throw std::runtime_error("the prefix cache: the machine maps no " + std::to_string(bytes >> 30) + " GiB");
      add_piece(pieces_.back().at, n);
      bytes_ += n;
      left -= n;
    }
  }
  ~CacheMemory() override {
    for (const Piece& p : pieces_)
      if (p.at) munmap(p.at, p.bytes);
  }
  CacheMemory(const CacheMemory&) = delete("owns its pieces");
  CacheMemory& operator=(const CacheMemory&) = delete("owns its pieces");
  size_t size() const { return bytes_; }
  size_t held_bytes() const override { return bytes_; }
  void give_back(size_t r) override {
    drop_piece(r);
    bytes_ -= pieces_[r].bytes;
    // on a thread of its own: 2 GiB take the machine a while, and the requests go on meanwhile
    leaves_ = std::async(std::launch::async, [at = std::exchange(pieces_[r].at, nullptr), n = pieces_[r].bytes] { munmap(at, n); });
  }
  bool take_back() override {
    if (moving()) return false;
    for (size_t r = 0; r < pieces_.size(); ++r) {
      if (pieces_[r].at) continue;
      pieces_[r].at = map(pieces_[r].bytes);
      if (!pieces_[r].at) return false;
      bytes_ += pieces_[r].bytes;
      put_piece(r, pieces_[r].at);
      return true;
    }
    return false;
  }
  bool moving() override {
    return leaves_.valid() && leaves_.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
  }

 private:
  struct Piece {
    uint8_t* at = nullptr;   // null: given back
    size_t bytes = 0;
  };
  // In pages of the machine's usual size: to make a large one it may move other memory about first, and the save that touches
  // it stands until then.
  static uint8_t* map(size_t bytes) {
    void* const p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    return static_cast<uint8_t*>(p);
  }
  std::vector<Piece> pieces_;
  size_t bytes_ = 0;           // of the pieces held
  std::future<void> leaves_;   // a piece on its way back to the machine
};
