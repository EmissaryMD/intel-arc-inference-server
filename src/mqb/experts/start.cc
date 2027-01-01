#include "mqb/experts/start.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "common/enum_reflect.h"
#include "mqb/experts/profile.h"

namespace mqb::experts {

Start::Start(StartFacts facts) : f_(std::move(facts)), forced_(placement_given()) {
  if (!f_.dir.empty() && f_.of.experts != 0) counts_ = routing_profile(f_.dir, f_.of.drafting(), f_.of.experts);
}

Budget budget(const Facts& of, uint32_t cards, std::span<const size_t> capacity, std::span<const size_t> plans, size_t beside) {
  Budget b;
  b.experts = of.experts;
  b.apart = of.alone && cards > 1;
  bool cpu = false;
  for (uint32_t l = 0; l < of.drafting(); ++l) {
    b.first.push_back(of.form(l).on_cpu(widths(of, l, cards)) == nullptr);
    cpu = cpu || !b.first.back();
  }
  if (!cpu) std::ranges::fill(b.first, uint8_t(0));   // the CPU computes none: no layer is dearer than another
  for (uint32_t r = 0; r < cards; ++r) {
    size_t each = 0, whole = 0;
    std::vector<uint8_t> away(of.drafting());
    for (uint32_t l = 0; l < of.drafting(); ++l) {
      if (away[l] = !lies(of, l, cards).on(r); away[l]) continue;
      const size_t expert = expert_bytes(of, l, cards).both();
      each += expert;
      if (b.first[l]) whole += expert;
    }
    const size_t all = held_bytes(of, r, cards);
    if (all > plans[r]) throw std::logic_error("the routed experts take more than the card's plan that holds them");
    Budget::Card& c = b.add(capacity[r], plans[r] - all, each, whole, largest(of, r, cards));
    c.away = std::move(away);
    c.read_routed = each * of.chosen;
    c.read_other = beside;
  }
  return b;
}

model::FamilyCard::Memory least(model::FamilyCard::Memory all, const Facts& of, uint32_t rank, uint32_t cards) {
  if (of.experts == 0 || of.stay) return all;
  const size_t experts = held_bytes(of, rank, cards), ring = kAheadBuffers * ahead_buffer(of.experts, 0, largest(of, rank, cards));
  all.host = experts > ring ? experts - ring : 0;
  all.weights -= all.host;
  return all;
}

Tier Start::tier(const Budget& b, uint32_t card) const { return fill(b, card, counts(), forced_); }

size_t Start::in_host(const Budget& b) const {
  size_t n = 0;
  for (uint32_t r = 0; f_.of.experts != 0 && r < b.cards.size(); ++r) n += host_bytes(f_.of, r, uint32_t(b.cards.size()), tier(b, r));
  return n;
}

bool Start::holds(const Budget& b) const {
  size_t n = in_host(b);
  for (const Pinned& p : f_.beside) n += p.bytes;
  return host_fits(n, f_.host_free);
}

std::vector<Tier> Start::tiers(const Budget& b) const {
  std::vector<Tier> out;
  if (f_.of.experts == 0) return out;
  for (uint32_t r = 0; r < b.cards.size(); ++r) {
    if (!b.cards[r].fits && forced_.empty())
      throw std::runtime_error(std::format("context {}: card {} has no room to read the routed experts through beside the {:.2f} GB of "
                                           "everything else; use a shorter context or fewer requests", f_.max_len, r, b.cards[r].other / 1e9));
    out.push_back(tier(b, r));
  }
  if (f_.of.stay && forced_.empty() && !std::ranges::all_of(out, &Tier::all))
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
  if (f_.of.experts == 0 || !forced_.empty() || !f_.of.settings->lends(Memory::Pool)) return {};
  const uint32_t first = f_.of.stay ? 0 : std::max(mnemosyne::kv_pages(f_.max_len), pages_first(f_.requests, f_.max_len));
  const uint32_t n = loans(b, s, f_.pages, f_.pages_most, first, [&](const Budget& left) { return holds(left); });
  if (n == 0) return {};
  b = with_segments(std::move(b), s.bytes, n);
  return {.segment = s.pages, .borrow = n};
}

model::AtWidth Start::at_width(Budget b, std::span<const size_t> lent, bool cpu) const {
  model::AtWidth w{.fits = holds(b), .whole = all_held(b)};
  for (const Budget::Card& c : b.cards) w.fits = w.fits && c.fits;
  if (f_.of.experts != 0 && f_.of.settings->lends(Memory::Prompt))
    for (size_t r = 0; r < b.cards.size(); ++r)
      if (b.cards[r].fits) b.cards[r].room.bytes += lent[r];
  for (uint32_t r = 0; r < b.cards.size(); ++r)   // a step ends with the slowest card's
    w.step_ms = std::max(w.step_ms, token_ms(b.cards[r].read_other, b.cards[r].read_routed, tier(b, r).share(counts_), cpu));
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
