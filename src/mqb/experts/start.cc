#include "mqb/experts/start.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "common/enum_reflect.h"
#include "mqb/experts/profile.h"

namespace mqb::experts {

Start::Start(StartFacts facts) : f_(std::move(facts)), forced_(placement_given()) {
  if (!f_.dir.empty() && f_.experts != 0) counts_ = routing_profile(f_.dir, uint32_t(f_.each.size()), f_.experts);
}

Tier Start::tier(const Budget& b, uint32_t card) const { return fill(b, card, counts(), forced_); }

size_t Start::in_host(const Budget& b) const {
  size_t n = 0;
  for (uint32_t r = 0; f_.experts != 0 && r < b.cards.size(); ++r) n += tier(b, r).host_bytes([&](uint32_t l) { return f_.each.at(l); });
  return n;
}

bool Start::holds(const Budget& b) const {
  size_t n = in_host(b);
  for (const Pinned& p : f_.beside) n += p.bytes;
  return host_fits(n, f_.host_free);
}

std::vector<Tier> Start::tiers(const Budget& b) const {
  std::vector<Tier> out;
  if (f_.experts == 0) return out;
  for (uint32_t r = 0; r < b.cards.size(); ++r) {
    if (!b.cards[r].fits && forced_.empty())
      throw std::runtime_error(std::format("context {}: card {} has no room to read the routed experts through beside the {:.2f} GB of "
                                           "everything else; use a shorter context or fewer requests", f_.max_len, r, b.cards[r].other / 1e9));
    out.push_back(tier(b, r));
  }
  if (f_.stay && forced_.empty() && !std::ranges::all_of(out, &Tier::all))
    throw std::runtime_error(std::format("context {}: not every routed expert fits the cards beside the rest, and this checkpoint's are "
                                         "not read from host memory; use a shorter context", f_.max_len));
  return out;
}

void Start::check_host(const Budget& b) const {
  std::vector<Pinned> all = f_.beside;
  all.push_back({"the experts that do not fit the cards", in_host(b)});
  check_host_fits(all, f_.host_free);
}

Start::Growth Start::grow(Budget& b, const Segment& s) const {
  if (f_.experts == 0 || !forced_.empty() || !f_.settings->lends(Memory::Pool)) return {};
  const uint32_t first = f_.stay ? 0 : std::max(mnemosyne::kv_pages(f_.max_len), pages_first(f_.requests, f_.max_len));
  const uint32_t n = loans(b, s, f_.pages, f_.pages_most, first, [&](const Budget& left) { return holds(left); });
  if (n == 0) return {};
  b = with_segments(std::move(b), s.bytes, n);
  return {.segment = s.pages, .borrow = n};
}

model::AtWidth Start::at_width(Budget b, std::span<const size_t> lent, bool cpu) const {
  model::AtWidth w{.fits = holds(b), .whole = all_held(b)};
  for (const Budget::Card& c : b.cards) w.fits = w.fits && c.fits;
  if (f_.settings->lends(Memory::Prompt))
    for (size_t r = 0; r < b.cards.size(); ++r)
      if (b.cards[r].fits) b.cards[r].room.bytes += lent[r];
  w.step_ms = token_ms(b.read_other, b.read_routed, tier(b, 0).share(counts_), cpu);
  return w;
}

HostMode host_mode(const Settings& settings, std::span<const model::CopyAsk::Option> options) {
  HostMode mode = settings.host;
  for (const model::CopyAsk::Option& o : options) {
    if (o.name != "host-experts") continue;
    const auto named = common::enum_parse<HostMode>(o.value);
    if (!named) throw std::invalid_argument(std::format("host-experts: '{}' is none of auto, gpu, cpu", o.value));
    mode = *named;
  }
  return mode;
}

}  // namespace mqb::experts
