#include "mqb/andermatt/lists.h"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

#include "kernels/kernels.h"
#include "mqb/experts/settings.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::andermatt {
namespace {
using model::ListRole;
using model::ListRow;
using Of = ListGroup::Of;
using For = ListGroup::For;

bool computes(ListRole role) { return role == ListRole::Step || role == ListRole::Tree; }

// A deal as memory that stays: ListRow::deal points into it, and tables are copied.
std::span<const uint8_t> kept(std::vector<uint8_t> deal) {
  static std::mutex mutex;
  static std::set<std::vector<uint8_t>> all;
  const std::lock_guard lock(mutex);
  return *all.insert(std::move(deal)).first;
}
std::span<const uint8_t> even(uint32_t places, uint32_t share) { return kept(std::vector<uint8_t>(places, uint8_t(share))); }

// The deals of exactly `rows` rows to two places or more, `wide` rows for one of them at least and `share` for the others:
// the fewest places first, the wide ones in front first.
std::vector<std::vector<uint8_t>> wide_deals(uint32_t rows, uint32_t share, uint32_t wide) {
  std::vector<std::vector<uint8_t>> out;
  for (uint32_t w = rows / wide; w >= 1; --w) {
    const uint32_t rest = rows - w * wide;
    const uint32_t places = w + rest / share;
    if (rest % share != 0 || places < 2) continue;
    for (uint32_t who = 1u << places; who-- != 0;) {   // the wide places as bits, the first place the highest
      if (std::popcount(who) != int(w)) continue;
      std::vector<uint8_t>& deal = out.emplace_back(places, uint8_t(share));
      for (uint32_t i = 0; i < places; ++i)
        if (who >> (places - 1 - i) & 1) deal[i] = uint8_t(wide);
    }
  }
  return out;
}

bool built(const ListGroup& g, uint32_t rows, std::span<const uint8_t> deal = {}) { return !g.built || g.built(rows, deal); }

struct Maker {
  const ListsAsk& ask;
  ListTable t{};
  uint32_t begin = 0;   // where a request's own lists begin, behind a first one

  bool is_for(const ListGroup& g) const {
    const bool drafter = g.drafter == For::Any || (g.drafter == For::NoDrafter && ask.drafter == Drafter::None) ||
                         (g.drafter == For::ADrafter && ask.drafter != Drafter::None) ||
                         (g.drafter == For::Head && ask.drafter == Drafter::Head) ||
                         (g.drafter == For::Block && ask.drafter == Drafter::Block);
    return drafter && ask.cards <= g.most_cards && ask.draft_most <= g.most_drafts && (!g.alone || ask.requests == 1) &&
           (g.host_experts || !ask.host_experts) && (g.role != ListRole::Tree || ask.trees) && (g.exact || !ask.deterministic);
  }

  void add(ListRow row, const ListGroup& g) {
    const auto put = [&] {
      t.rows.push_back(row);
      t.made.push_back({g.form});
    };
    put();
    const bool own = row.most == 0;
    if (!computes(row.role) || ask.deterministic || !ask.short_head || !(own || ask.short_head->several)) return;
    const bool at_start = row.at_start;
    if (!own) row.both = true, row.at_start = false, put();   // one request's rows are all read or none
    row.both = row.logits = false, row.at_start = at_start;
    put();
  }
  // The list for steps with every row near the start and, where the model has two forms, the one for steps with a row far on.
  void near_and_far(ListRow r, const ListGroup& g) {
    if (g.far && ask.far != 0) {
      const uint32_t upto = std::exchange(r.upto, ask.far);
      r.far = ask.far;
      add(r, g);
      r.from = ask.far, r.upto = upto;
    }
    add(r, g);
  }
  ListRow of(const ListGroup& g, uint32_t rows) const {
    const uint32_t variants = g.hands_off && ask.host_experts && mqb::experts::host_takes(rows) ? 2 : g.variants;
    return {.role = g.role, .rows = rows, .from = g.from, .upto = g.upto, .exact = g.exact,
            .at_start = g.start_upto == ListGroup::kNever || rows <= g.start_upto, .logits = g.logits, .variants = variants,
            .grouped = rows >= g.grouped_from, .whole = g.whole};
  }

  void one(const ListGroup& g) {
    for (const uint32_t rows : g.rows) {
      if (g.drafts_only && rows > ask.draft_most + 1) break;
      if (!built(g, rows, even(1, rows))) continue;
      ListRow r = of(g, rows);
      if (!g.first) r.from = std::max(g.from, begin);
      if (const auto l = std::ranges::find(ask.limits, rows, &model::RowLimit::rows); l != ask.limits.end()) r.upto = l->upto;
      r.kept = g.keeps_one && rows == 1 ? 1 : 0;
      if (g.padded) r.deal = even(1, rows);
      r.paged = !g.in_order || model::pages_of(ask.requests) == model::Pages::Table;
      near_and_far(r, g);
    }
    if (g.first) begin = g.upto;
  }

  void any(const ListGroup& g) {
    // a copy of one request steps it in the lists of its own
    if (ask.requests == 1 && std::ranges::any_of(t.rows, [&](const ListRow& r) { return r.role == g.role && r.most == 0; })) return;
    const uint32_t few = g.by_request ? std::min(ask.requests, ask.a_card) : ask.requests;
    const auto lists = [&](uint32_t least, uint32_t most) {
      for (const uint32_t rows : g.rows) {
        if (!built(g, rows)) continue;
        const uint32_t run = g.run == 0 ? rows : std::min(g.run, rows);
        uint32_t before = 0;   // the rows of the next smaller list
        for (const ListRow& o : t.rows)
          if (o.role == g.role && o.most != 0 && !o.bound && o.rows < rows) before = std::max(before, o.rows);
        ListRow r = of(g, rows);
        r.least = std::max(least, before / run + 1);
        r.most = std::min({most, rows, g.most});
        if (g.run != 0) r.run = run;
        if (r.least <= r.most) near_and_far(r, g);
      }
    };
    lists(g.least, few);
    if (few < ask.requests) lists(few + 1, ask.requests);
  }

  void places(const ListGroup& g) {
    const ListGroup::Places& p = g.places;
    const uint32_t n = ask.requests;
    const auto list = [&](std::span<const uint8_t> deal, uint32_t least, uint32_t need, bool at_start) {
      const auto rows = std::ranges::find_if(g.rows, [&](uint32_t m) { return m >= need && built(g, m, deal); });
      if (rows == g.rows.end()) return false;
      ListRow r = of(g, *rows);
      r.least = least, r.most = uint32_t(deal.size()), r.deal = deal, r.at_start = at_start;
      r.bound = true, r.kept_sets = p.kept_sets;
      add(r, g);
      return true;
    };
    // a few requests, whichever step: recorded at the first step of each set
    for (uint32_t r = 2; r <= std::min(n, p.sets); ++r) list(even(r, p.share), r, r * p.share, false);
    if (p.wide != 0 && ask.draft_most >= p.share)
      for (const std::vector<uint8_t>& deal : wide_deals(p.sets * p.share, p.share, p.wide))
        if (deal.size() <= n) list(kept(deal), uint32_t(deal.size()), p.sets * p.share, false);
    if (n <= p.sets) return;
    // More: every request has its place, the ones that do not step idle in it: one recording for up to a card's requests,
    // and one for more. The narrow places, for steps that draft less, are for lists beside those.
    const uint32_t few = std::min(n, ask.a_card);
    const bool some = list(even(few, p.share), p.sets + 1, few * p.share, few == n);
    const bool all = few < n && list(even(n, p.share), few + 1, n * p.share, true);
    for (const uint32_t share : p.narrow) {
      if (some) list(even(few, share), 2, few * share, few == n);
      if (all) list(even(n, share), few + 1, n * share, true);
    }
  }

  // The most rows a request has in the lists `g` follows; 0: there is none of them.
  uint32_t followed(const ListGroup& g) const {
    uint32_t most = 0;
    for (size_t i = 0; i < t.rows.size(); ++i) {
      const ListRow& r = t.rows[i];
      if (!computes(r.role) || (g.after && !g.after(r, t.made[i].form))) continue;
      most = std::max(most, !r.deal.empty() ? uint32_t(std::ranges::max(r.deal)) : r.run != 0 ? r.run : r.rows);
    }
    return most;
  }

  void requests_of(const ListGroup& g, ListRow& r) const {   // a Keep's, a Best's
    if (g.of != Of::One) r.least = 1, r.most = r.rows == 0 ? ask.requests : std::min(ask.requests, r.rows);
  }

  void keep(const ListGroup& g) {
    const uint32_t most = followed(g);
    if (most == 0 || !built(g, most)) return;
    for (const uint32_t rows : g.rows.empty() ? std::vector<uint32_t>{most} : g.rows)
      for (uint32_t k = 1; k <= (g.each ? rows : 1); ++k) {
        ListRow r = of(g, rows);
        r.kept = g.role == ListRole::Settle ? 0 : g.each ? k : ListRow::kAny;
        requests_of(g, r);
        add(r, g);
      }
  }

  void best(const ListGroup& g) {
    std::set<uint32_t> rows;
    for (const ListRow& r : t.rows)
      if (computes(r.role)) rows.insert(r.rows);
    for (const uint32_t m : rows) {
      if (!built(g, m)) continue;
      ListRow r = of(g, m);
      requests_of(g, r);
      add(r, g);
    }
  }
};
}  // namespace

uint32_t ListTable::most(model::ListRole role) const {
  uint32_t most = 0;
  for (const ListRow& r : rows)
    if (r.role == role) most = std::max(most, r.rows);
  return most;
}

uint32_t ListTable::keep_of(uint32_t had, uint32_t kept) const {
  for (uint32_t i = 0; i < rows.size(); ++i)
    if (rows[i].role == ListRole::Keep && rows[i].kept == kept && rows[i].rows == had) return i;
  throw std::logic_error("no list keeps " + std::to_string(kept) + " of " + std::to_string(had) + " rows");
}

ListsAsk lists_ask(const model::CopyAsk& ask, const model::Settings& settings, uint32_t cards) {
  ListsAsk a{.cards = cards, .requests = ask.requests, .a_card = settings.requests_a_card,
             .drafter = speculation::wants_head(ask.drafter)   ? Drafter::Head
                        : speculation::wants_taps(ask.drafter) ? Drafter::Block
                                                               : Drafter::None,
             .draft_most = ask.draft_most, .trees = ask.draft_trees, .deterministic = ask.deterministic,
             .step_rows = ask.step_rows, .far = settings.far_steps ? settings.far_steps->from : 0,
             .short_head = settings.short_head_on(cards),
             .built = [](const std::string& b) { return std::filesystem::exists(kernels::path(b)); }};
  if (const auto* const l = settings.row_limits ? settings.row_limits->find(cards) : nullptr) a.limits = {l->steps.begin(), l->steps.size()};
  return a;
}

ListTable list_table(std::span<const ListGroup> groups, const ListsAsk& ask) {
  Maker m{ask};
  for (ListGroup g : groups) {
    if (!computes(g.role) || !m.is_for(g)) continue;
    std::erase_if(g.rows, [&](uint32_t rows) { return rows > ask.step_rows; });
    switch (g.of) {
      case Of::One: m.one(g); break;
      case Of::Any: m.any(g); break;
      case Of::Places: m.places(g); break;
    }
  }
  for (const ListGroup& g : groups)
    if ((g.role == ListRole::Keep || g.role == ListRole::Settle) && m.is_for(g)) m.keep(g);
  for (const ListGroup& g : groups)
    if (g.role == ListRole::Best && m.is_for(g)) m.best(g);
  return std::move(m.t);
}

std::vector<uint32_t> rows_from(uint32_t from, uint32_t to) {
  std::vector<uint32_t> out;
  for (uint32_t m = from; m <= to; ++m) out.push_back(m);
  return out;
}

}  // namespace mqb::andermatt
