#include "mqb/serve/list_check.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <numeric>
#include <span>
#include <thread>
#include <vector>

#include "mqb/andermatt/parts.h"

namespace mqb::serve {
namespace {

constexpr uint32_t kPrompt = 40;        // the ids read before the first step
constexpr uint32_t kHandOffs = 6;       // the steps of a list with hand-offs: the experts come onto the cards between them
constexpr double kAlike = 0.95;         // the least correlation of two forms that round differently

struct Row {
  uint32_t best = 0;
  std::vector<float> logits{};   // none: the list leaves ids alone
};

double correlation(std::span<const float> a, std::span<const float> b) {
  const double n = double(a.size());
  const double ma = std::accumulate(a.begin(), a.end(), 0.0) / n, mb = std::accumulate(b.begin(), b.end(), 0.0) / n;
  double aa = 0, bb = 0, ab = 0;
  for (size_t i = 0; i < a.size(); ++i) aa += (a[i] - ma) * (a[i] - ma), bb += (b[i] - mb) * (b[i] - mb), ab += (a[i] - ma) * (b[i] - mb);
  return ab / std::sqrt(aa * bb);   // no number where a row holds none
}

class Check {
 public:
  Check(engine::Copy& copy, uint32_t vocab_used) : copy_(copy), cards_(copy.batch()), used_(vocab_used) {}
  ~Check() {
    try {
      for (uint32_t r = 0; r < copy_.conductor().requests(); ++r) copy_.conductor().reset(r);
    } catch (const std::exception&) {   // a failed call says so itself
    }
  }

  std::optional<std::string> run() {
    const std::vector<andermatt::ListFacts>& lists = cards_.facts().lists;
    uint32_t most = 1;
    for (uint32_t i = 0; i < lists.size(); ++i)
      if (reached(i)) most = std::max(most, reach(i));
    for (const bool logits : {true, false}) {
      if (!logits && !cards_.facts().ids_alone) continue;
      want_.clear();
      begin(0);
      for (uint32_t i = 0; i < most; ++i) {
        want_.push_back(step(plain(kPrompt + i), std::array{0u}, std::array{1u}, i, logits).at(0));
        if (std::ranges::any_of(want_.back().logits, [](float v) { return std::isnan(v); }))
          return "the plain step computes rows that are no numbers";
      }
      for (uint32_t r = 0; r < copy_.conductor().requests(); ++r)
        if (auto why = differs(plain(kPrompt), std::array{r}, std::array{1u}, logits)) return why;
      for (uint32_t i = 0; i < lists.size(); ++i) {
        const std::vector<uint32_t> rows = shares(lists[i]);
        if (i == plain(kPrompt) || !reached(i) || rows.size() > copy_.conductor().pool().pages_total()) continue;
        std::vector<uint32_t> requests(rows.size());
        std::iota(requests.begin(), requests.end(), 0u);
        if (auto why = differs(i, requests, rows, logits)) return why;
      }
    }
    return std::nullopt;
  }

 private:
  // The rows of one request that the steps of a list read, and whether it is for the positions they are at.
  uint32_t reach(uint32_t list) const { return std::ranges::max(shares(cards_.facts().lists[list])) * rounds(list); }
  bool reached(uint32_t list) const {
    const andermatt::ListFacts& l = cards_.facts().lists[list];
    return !l.trees && l.from <= kPrompt && kPrompt + reach(list) <= std::min(l.until, copy_.max_len());
  }
  uint32_t plain(uint32_t pos) const {
    const std::vector<andermatt::ListFacts>& lists = cards_.facts().lists;
    return uint32_t(std::ranges::find_if(lists, [&](const andermatt::ListFacts& l) {
                      return l.rows == 1 && !l.trees && l.least <= 1 && l.from <= pos && pos < l.until;
                    }) - lists.begin());
  }
  // The rows of each request in a step of the fewest requests a list is for.
  static std::vector<uint32_t> shares(const andermatt::ListFacts& l) {
    if (!l.deal.empty()) return {l.deal.begin(), l.deal.end()};
    std::vector<uint32_t> v(std::max(l.least, 1u), l.rows / std::max(l.least, 1u));
    v[0] += l.rows % uint32_t(v.size());
    if (l.run != 0)
      for (uint32_t& n : v) n = std::min(n, l.run);
    return v;
  }
  uint32_t rounds(uint32_t list) const { return cards_.model_row(list).variants > 1 ? kHandOffs : 1; }
  uint32_t id(uint32_t at) const { return (2000 + at * 131 % 1024) % used_; }

  // Request `r` behind the prompt.
  void begin(uint32_t r) {
    std::vector<uint32_t> prompt(kPrompt);
    for (uint32_t i = 0; i < kPrompt; ++i) prompt[i] = id(i);
    copy_.conductor().reset(r);
    const prefill::Run run{.request = r, .ids = prompt, .last = true};
    if (copy_.read({.runs = {&run, 1}}).lost) throw std::runtime_error("the lists' check: its prompt was not read");
    (void)copy_.prompt().head(r);
    cards_.set_pending(r, id(kPrompt));
  }
  // One step of each request's next rows, `at` behind the prompt, all of them kept: the rows, request after request.
  std::vector<Row> step(uint32_t list, std::span<const uint32_t> requests, std::span<const uint32_t> rows, uint32_t at, bool logits) {
    std::vector<std::vector<uint32_t>> ids(requests.size());
    std::vector<andermatt::Run> runs;
    for (size_t k = 0; k < requests.size(); ++k) {
      for (uint32_t j = 0; j < rows[k]; ++j) ids[k].push_back(id(kPrompt + at * rows[k] + j));
      runs.push_back({.request = requests[k], .ids = ids[k]});
    }
    const std::span<const uint32_t> best = cards_.verify(list, runs, logits ? requests : requests.first(0));
    std::vector<Row> out;
    for (uint32_t i = 0; i < best.size(); ++i) {
      out.push_back({.best = best[i]});
      if (logits) out.back().logits.resize(cards_.facts().vocab), cards_.read_row(i, out.back().logits);
    }
    std::vector<andermatt::Keep> keeps;
    for (size_t k = 0; k < requests.size(); ++k) keeps.push_back({requests[k], rows[k] - 1, id(kPrompt + (at + 1) * rows[k])});
    cards_.commit(keeps);
    return out;
  }
  std::optional<std::string> differs(uint32_t list, std::span<const uint32_t> requests, std::span<const uint32_t> rows, bool logits) {
    for (const uint32_t r : requests) begin(r);
    const bool exact = cards_.model_row(list).exact;
    for (uint32_t n = 0; n < rounds(list); ++n) {
      if (n != 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));   // a batch of experts on its way to a card
      const std::vector<Row> got = step(list, requests, rows, n, logits);
      for (size_t k = 0, i = 0; k < requests.size(); ++k)
        for (uint32_t j = 0; j < rows[k]; ++j, ++i) {
          const Row &a = want_.at(n * rows[k] + j), &b = got.at(i);
          const bool same = exact ? a.best == b.best && std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * 4) == 0
                                  : !logits || correlation(a.logits, b.logits) >= kAlike;
          if (!same)
            return std::format("request {}'s row {} of a step of {} rows over {} request{} is not the plain step's of request 0",
                               requests[k], j, cards_.facts().lists[list].rows, requests.size(), requests.size() == 1 ? "" : "s");
        }
    }
    return std::nullopt;
  }

  engine::Copy& copy_;
  engine::BatchCards& cards_;
  const uint32_t used_;
  std::vector<Row> want_{};   // the plain step's rows behind the prompt
};

}  // namespace

std::optional<std::string> lists_differ(engine::Copy& copy, uint32_t vocab_used) { return Check(copy, vocab_used).run(); }

}  // namespace mqb::serve
