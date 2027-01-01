#pragma once
// Whose prompt a call reads and how many rows of it. The scheduler gives the prompts in the order they came.
// - The oldest prompt has every second call at least. The call between goes to one with at most kShorter of the ids the
//   oldest has left: one that has seen as many rows of others read as it holds itself, then the shortest; of about one
//   length the one that came first. Where none is that short, the oldest has every call.
// - Such a call is as long as its own rows take, or kCallMs: its first id does not wait for a long prompt's rows.
// - Beside answers a call takes the rows that fit kCallMs, and up to kPauseMs where it would read less than the share a
//   model names of what its best call reads a ms: a prompt cut so ends much later, and the answers wait for more calls.
//   The rows up to the next cut or the prompt's end that would be such a call go with the rows before them, and where two
//   calls reach it, both together take the least time. One round goes between two calls. The answers of the oldest
//   prompt's own burst (the prompts that waited together when the first of them was granted) wait for whole calls.
// - Without a burst and with nothing that writes, the prompts share the call and end together.
// A prompt is cut at fixed points of its own (Reading::points), however many rows a call takes: a run holds whole cuts
// or lies inside one. Where others wait for a prompt's rows up to one of its points (Reading::stop), its run ends there and
// the next prompts take the rows left of the call.
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "mqb/andermatt/book.h"
#include "mqb/andermatt/parts.h"

namespace mqb::andermatt {

class Sampler;
class Text;

// An answer that writes. `burst`: the burst its prompt was read in (0: none). `text`: asked before a step's rows are
// kept (null: every id stands). `fed`: ids that stand behind its pending id whatever the model writes there (a
// prompt's last ids, a text that goes on after a pause, ids the server writes): they are rows like drafts and none of
// them is compared; behind the last of them it writes on.
struct Writing {
  Request request = 0;
  Sampler* sampler = nullptr;   // null: greedy
  float temperature = 0.f;      // what a drafter samples at (0: it drafts the likeliest ids)
  uint64_t seed = 0;
  uint32_t burst = 0;
  Text* text = nullptr;
  std::span<const uint32_t> fed{};
};
// A prompt that waits for its rows: the ids left of it and its burst. `points`: its cuts behind the position `from`
// at which its reading started, rising, up to its end; its state is kept at each of them. `head`: where the whole row
// of its first id goes, with the prompt's end (empty: nobody keeps it). `text` is given that id at once, before the
// answers' round. `stop`: the point of it where the call ends at the latest.
struct Reading {
  Request request = 0;
  std::span<const uint32_t> ids{};
  uint32_t from = 0;
  std::span<const uint32_t> points{};
  uint32_t stop = std::numeric_limits<uint32_t>::max();
  Sampler* sampler = nullptr;   // of its first id; null: greedy
  uint32_t burst = 0;
  std::span<float> head{};
  Text* text = nullptr;
  bool alone = false;   // it shares no call: one it shared failed and took every request's state
  uint64_t passed = 0;  // the rows of other prompts read since its reading started
  // A prompt that is answered by rows of itself (PromptRun): it is read in one call and writes nothing.
  std::span<const int32_t> sets{};
  const prefill::Reads* reads = nullptr;
  prefill::RunRead* into = nullptr;
};

class Reader {
 public:
  static constexpr double kCallMs = 200;   // a prompt call beside answers
  // By its stated time. Several prompts in a call take up to 15 % more, and the round comes behind it: under half a second.
  static constexpr double kPauseMs = 400;
  static constexpr double kShorter = 0.75;
  static constexpr uint32_t kShortRows = 192;   // lengths are compared in steps of a power of two of it
  // `share`: of the best speed a prompt is read at, below which no call beside answers falls.
  Reader(const Book& book, double share) : book_(book), facts_(book.prompts()), share_(share) {}

  struct Call {
    std::vector<PromptRun> runs;
    std::vector<uint32_t> prompt;   // of each run: its place among the prompts given
    uint32_t rows = 0, deepest = 0;
    bool owed = false;              // an answer that is owed short calls waits for it
    bool through = false;           // the last run ends its prompt, or where the prompt is to stop
  };
  // The next call. `pos[i]`: where prompt i stands.
  Call plan(std::span<const Reading> prompts, std::span<const uint32_t> pos, std::span<const Writing> writing);

 private:
  // Where a call of prompt `p` from `pos` on that takes `rows` rows or a few more may end: its next cut there, or its end.
  uint32_t next_cut(const Reading& p, uint32_t pos, uint32_t rows) const;
  // Of prompt `p` from `pos` on at most `most` rows, cut where they may end; 0 rows: too few are left for a cut worth
  // a call. `needed`: the call's first prompt, which reads least_rows whatever `most` says.
  void add(Call& call, const Reading& p, uint32_t index, uint32_t pos, uint32_t most, bool needed) const;
  const Book& book_;
  const PromptFacts& facts_;
  const double share_;
  bool before_ = false;   // the last call was one before the oldest prompt's
};

}  // namespace mqb::andermatt
