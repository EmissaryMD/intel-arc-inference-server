#include "mqb/serve/left_over.h"

#include <algorithm>
#include <format>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace mqb::serve {

LeftOver::LeftOver(CopyFacts of, std::span<const size_t> spare) : of_(std::move(of)), start_(of_.start) {
  const std::vector<ShareFacts> least = of_.shares(of_.least_rows);
  for (uint32_t r = 0; r < of_.cards; ++r)
    bytes_.push_back(experts::least(least[r].all, of_.start.of, r, of_.cards).on_card() + spare[r]);
  room_ = bytes_;
  if (of_.second_first_rows == 0) return;
  const std::vector<ShareFacts> shares = of_.shares(of_.second_first_rows);
  for (uint32_t r = 0; r < of_.cards; ++r)
    room_[r] -= std::min(room_[r], std::accumulate(shares[r].second.bytes.begin(), shares[r].second.bytes.end(), size_t(0)));
  if (!experts::all_held(budget(shares))) room_ = bytes_;
}

experts::Budget LeftOver::budget(std::span<const ShareFacts> shares) const {
  std::vector<size_t> plans;
  for (const ShareFacts& s : shares) plans.push_back(s.all.on_card());
  return experts::budget(of_.start.of, of_.cards, room_, plans, of_.token_reads);
}

// What each card's share takes once it is settled so.
std::vector<size_t> LeftOver::held(std::span<const ShareFacts> shares, const experts::Budget& b, std::span<const experts::Tier> tiers) const {
  std::vector<size_t> out;
  for (uint32_t r = 0; r < of_.cards; ++r) {
    size_t n = shares[r].all.on_card() + b.cards[r].segments;
    if (!tiers.empty())
      n = n - experts::host_bytes(of_.start.of, r, of_.cards, tiers[r]) +
          experts::ahead_bytes(tiers[r], experts::largest(of_.start.of, r, of_.cards));
    out.push_back(n);
  }
  return out;
}

std::vector<std::vector<size_t>> LeftOver::second(std::span<const ShareFacts> shares, std::span<const size_t> held) const {
  std::vector<std::vector<size_t>> out;
  for (uint32_t r = 0; r < of_.cards; ++r) {
    std::vector<size_t>& of = out.emplace_back();
    for (const Place& p : places(shares[r].second, bytes_[r] - std::min(bytes_[r], held[r]))) of.push_back(p.in == Place::In::Own ? p.bytes : 0);
  }
  return out;
}

LeftOver::Settled LeftOver::settle(uint32_t rows) const {
  const std::vector<ShareFacts> shares = of_.shares(rows);
  experts::Budget b = budget(shares);
  Settled s;
  std::vector<std::vector<size_t>> pages;
  for (const ShareFacts& x : shares) pages.push_back(x.page);
  s.pool = start_.grow(b, experts::segment_of(pages));
  s.tier = start_.tiers(b);
  const std::vector<size_t> takes = held(shares, b, s.tier);
  if (!std::ranges::equal(takes, bytes_, std::less_equal())) {
    std::string per;
    size_t host = 0;
    for (uint32_t r = 0; r < of_.cards; ++r) {
      if (!s.tier.empty()) host += experts::host_bytes(of_.start.of, r, of_.cards, s.tier[r]);
      per += std::format("; card {}: {:.3f} GB (K/V {:.3f} GB) against {:.3f} GB", r, takes[r] / 1e9, (shares[r].all.kv + b.cards[r].segments) / 1e9,
                         bytes_[r] / 1e9);
    }
    throw std::runtime_error(std::format("the model does not fit {} card(s){}: its weights, K/V and scratch need more than the cards hold{} "
                                         "- use a shorter --max-len or fewer requests", of_.cards,
                                         host ? std::format(" even with {:.3f} GB of routed experts in pinned host memory", host / 1e9) : "", per));
  }
  s.second = second(shares, takes);
  s.in_host = start_.in_host(b);
  start_.check_host(b);
  return s;
}

model::AtWidth LeftOver::at_width(uint32_t rows) const {
  const std::vector<ShareFacts> shares = of_.shares(rows);
  const experts::Budget b = budget(shares);
  std::vector<size_t> lent;
  for (uint32_t r = 0; r < of_.cards; ++r) lent.push_back(of_.lent(r, rows, b.cards[r].ahead));
  model::AtWidth w = start_.at_width(b, lent, of_.cpu && of_.cards == 1);
  if (std::ranges::all_of(shares, [](const ShareFacts& s) { return s.second.bytes.empty(); })) return w;
  std::vector<experts::Tier> tiers;
  for (uint32_t r = 0; of_.start.of.experts != 0 && r < of_.cards; ++r) tiers.push_back(start_.tier(b, r));
  for (const std::vector<size_t>& card : second(shares, held(shares, b, tiers))) w.held += std::accumulate(card.begin(), card.end(), size_t(0));
  return w;
}

}  // namespace mqb::serve
