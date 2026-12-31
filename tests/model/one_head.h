#pragma once
// A model whose ids can come from two heads, the whole one and a shorter one that may miss its winner, takes one of them
// for the ids whose rows no request reads, whichever list a step runs in: a request writes the same ids alone and beside
// others, whether those read their rows or not. Where the settings keep the shorter head to a request's own lists
// (model::ShortHead::several false), those of several requests have the whole one alone.
#include <algorithm>
#include <span>

#include "model/model_family.h"

namespace model {

// `table`: a card's lists; `deterministic`: the copy's, under which every list has the whole head.
inline bool one_head(std::span<const ListRow> table, bool deterministic, bool several = true) {
  const auto steps = [](const ListRow& r) { return r.role == ListRole::Step || r.role == ListRole::Tree; };
  const bool shorter = std::ranges::any_of(table, [&](const ListRow& r) { return steps(r) && !r.logits; });
  if (shorter && deterministic) return false;
  for (const ListRow& r : table) {
    if (!steps(r)) continue;
    const auto form = [&](bool logits, bool both) {
      return std::ranges::any_of(table, [&](const ListRow& o) {
        return o.role == r.role && o.rows == r.rows && o.least == r.least && o.most == r.most && o.from == r.from &&
               o.upto == r.upto && o.run == r.run && std::ranges::equal(o.deal, r.deal) && o.logits == logits && o.both == both;
      });
    };
    // the last one for a step that some read and others do not
    const bool has = shorter && (several || r.most == 0);
    if (!form(true, false) || form(false, false) != has || form(true, true) != (has && r.most != 0)) return false;
  }
  return true;
}

}  // namespace model
