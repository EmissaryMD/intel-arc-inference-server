#pragma once
// Which chunks of a prompt call have the experts their cards miss copied to the card ahead of their layers
// (mqb/experts/ahead.h), and in which form. Host arithmetic from the call's plan and the settings: a model asks for its
// chunk and gets the copies or none.
//
// A layer's copy takes every expert of it the card misses, while a few rows route to a part of them only: it is worth it
// from Settings::copy_from_rows rows on. Chunks in flight together share each copy, so their walk's rows count together,
// and from Settings::copy_from_chunks chunks on; the last one lets each buffer go for a later layer, so a walk of more
// chunks than are in flight reads none ahead: its first would wait for one that has not begun. Where a chunk begins only
// when the one before it has ended, it has copies of its own, and its own rows count.
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include "mqb/experts/settings.h"
#include "mqb/prefill/cut.h"

namespace mqb::experts {

struct PromptRead {
  bool ahead = false;                  // false: the chunk reads them in host memory
  bool shared = false;                 // its walk's chunks share the copies: `first` starts them, `last` lets the buffers go
  bool first = true, last = true;
  bool pieces = false;                 // in pieces between the crossings of the cards, on their copy engine
  bool operator==(const PromptRead&) const = default;
};

inline PromptRead prompt_read(const Settings& s, const prefill::Plan& plan, const prefill::Chunk& chunk) {
  if (plan.lanes == 1) return {.ahead = chunk.rows >= s.copy_from_rows};
  const prefill::Walk& w = plan.walks[chunk.walk];
  uint32_t rows = 0;
  bool split = false;
  for (uint32_t c = w.chunk0; c < w.chunk0 + w.chunks; ++c) rows += plan.chunks[c].rows, split = split || plan.chunks[c].split.split();
  if (w.chunks > plan.lanes || w.chunks < s.copy_from_chunks || rows < s.copy_from_rows) return {};
  return {.ahead = true, .shared = true, .first = chunk.index == 0, .last = chunk.index + 1 == w.chunks,
          .pieces = plan.cards > 1 && (split || plan.chunks[w.chunk0].rows >= s.pieces_from_rows)};
}
inline bool any_read(const Settings& s, const prefill::Plan& plan, std::span<const prefill::Chunk> of) {
  return std::ranges::any_of(of, [&](const prefill::Chunk& c) { return prompt_read(s, plan, c).ahead; });
}

// The requests whose prompt goes on in a later call: while there is one, the prompt's scratch is not lent, as its next
// call would take it back at once.
class PromptsOpen {
 public:
  // A call read `rows[k]` ids of run k.
  void read(std::span<const prefill::Run> runs, std::span<const uint32_t> rows) {
    for (size_t k = 0; k < runs.size(); ++k) set(runs[k].request, !(runs[k].last && rows[k] == runs[k].ids.size()));
  }
  void left(uint32_t request) { set(request, false); }
  bool any() const { return std::ranges::find(open_, true) != open_.end(); }

 private:
  void set(uint32_t request, bool open) {
    if (request >= open_.size()) open_.resize(request + 1);
    open_[request] = open;
  }
  std::vector<bool> open_;
};

}  // namespace mqb::experts
