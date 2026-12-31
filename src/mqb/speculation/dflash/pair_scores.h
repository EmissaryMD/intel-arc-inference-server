#pragma once
// DFlash 2's selector scores on the host for any sender. The draft list's walk (drafter/select.cl) scores a row's
// candidates after one sender only, the id it chose in the row before; a draft tree (mqb/draft_tree/draft_tree.h) also needs
// them after the candidates it did not choose:
//   S[c] = unary[j][c] + sum over r of pred[sender][r] * hid[j + 1][r] * succ[cand[j][c]][r]
// or, for a drafter with a cap (drafter/select.cl's SEL_CAP), cap * tanh(S[c] / cap).
// The sum runs in another order than the kernel's, so for the walk's own sender a score equals the kernel's up to
// fp32 rounding. The scores only choose which drafts are verified, never an id.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "common/noise.h"

namespace mqb::speculation::dflash {

struct PairView {
  static constexpr uint32_t kMaxRank = 1024;
  const uint16_t *pred = nullptr, *succ = nullptr;   // the selector's codebooks, bf16 [vrows][rank]
  const float* hid = nullptr;   // the selector's projection of the block's rows, fp32 [rows][rank]: draft row j's at j + 1
  uint32_t vrows = 0, rank = 0;
  float cap = 0.0f;   // 0: none
};

// draft row j's `width` candidates `cand` and their logits `unary` scored after the id `sender` (row 0: the anchor)
inline void pair_row(const PairView& v, const uint32_t* cand, const float* unary, uint32_t width, uint32_t j,
                     uint32_t sender, float* out /*[width]*/) {
  constexpr uint32_t kLanes = 16;   // the rank is a multiple of it (drafter/select.cl)
  const auto bf16 = [](uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); };
  std::array<float, PairView::kMaxRank> sent;   // the sender's part of every candidate's sum
  if (sender < v.vrows) {
    const uint16_t* p = v.pred + size_t(sender) * v.rank;
    const float* h = v.hid + size_t(j + 1) * v.rank;
    for (uint32_t r = 0; r < v.rank; ++r) sent[r] = bf16(p[r]) * h[r];
  }
  for (uint32_t c = 0; c < width; ++c) {
    float lane[kLanes] = {};
    if (sender < v.vrows && cand[c] < v.vrows) {
      const uint16_t* s = v.succ + size_t(cand[c]) * v.rank;
      for (uint32_t r = 0; r < v.rank; r += kLanes)
        for (uint32_t q = 0; q < kLanes; ++q) lane[q] += sent[r + q] * bf16(s[r + q]);
    }
    float sum = 0.0f;
    for (float x : lane) sum += x;
    out[c] = unary[c] + sum;
    if (v.cap > 0.0f) out[c] = v.cap * std::tanh(out[c] / v.cap);
  }
}

// A block's drafts as the host walked them.
struct Walk {
  std::vector<uint32_t> ids, chosen;   // [k]: draft j's id, and its place among row j's candidates
  std::vector<float> scores;           // [k][width]
};
// drafter/select.cl's walk on the host, for a pass whose candidates come together here (a drafter over two cards): each of the
// block's k draft rows takes the candidate with the largest score after the id the row before took (row 0: the anchor),
// with a sampled request's noise at its temperature. `cand` / `unary`: the block's first draft row, `width` a row.
inline Walk walk_rows(const PairView& v, const uint32_t* cand, const float* unary, uint32_t width, uint32_t k,
                      uint32_t pos, uint32_t anchor, float T, uint64_t seed) {
  constexpr uint32_t kSalt = 1u << 30;
  Walk o;
  o.scores.resize(size_t(k) * width);
  for (uint32_t j = 0, from = anchor; j < k; ++j) {
    const uint32_t* const ids = cand + size_t(j) * width;
    float* const s = &o.scores[size_t(j) * width];
    pair_row(v, ids, unary + size_t(j) * width, width, j, from, s);
    uint32_t best = 0;
    float most = NAN;   // the first score that is a number, then any larger
    for (uint32_t c = 0; c < width; ++c) {
      float x = s[c];
      if (T != 0.0f) x = x / T - std::log(-std::log1p(-common::murmur3_uniform(seed, pos + j + kSalt, ids[c])));
      if (!(x > most) && !(std::isnan(most) && !std::isnan(x))) continue;
      most = x;
      best = c;
    }
    o.chosen.push_back(best);
    o.ids.push_back(from = ids[best]);
  }
  return o;
}

}  // namespace mqb::speculation::dflash
