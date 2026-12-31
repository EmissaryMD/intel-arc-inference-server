#include "model/qwen38/lists.h"

#include <algorithm>
#include <utility>

#include "model/qwen38/tp_names.h"
#include "model/qwen38/verify_attn.h"
#include "model/settings.h"
#include "mqb/berghain/lists.h"

namespace model::q38 {

using model::q38::DecodeScratchDims;
using mqb::mnemosyne::KvCache;

namespace {
constexpr uint32_t kM = DecodeScratchDims::kM;
constexpr uint32_t kWide = DecodeScratchDims::kWideM, kWideRows = DecodeScratchDims::kWideRowsM;
}  // namespace

bool Lists::has(Form f) const { return std::ranges::contains(forms, f, &ListForm::form); }

uint32_t Lists::shared_rows() const {
  uint32_t most = 0;
  for (size_t i = 0; i < rows.size(); ++i)
    if (forms[i].form == Form::Rows) most = std::max(most, rows[i].rows);
  return most;
}

Lists lists_of(const ListsAsk& a) {
  const ModelDesc& d = *a.card;
  // the long chains and a tree of 16 rows are built for K/V rows that lie side by side
  const bool in_order = a.pages == Pages::InOrder, pend = pending(a.step_head, a.taps), kv8 = a.kv == KvCache::Int8;
  // between cards the lists of up to 8 rows and the wider ones round alike only in the one form
  const auto exact = [&](uint32_t rows) { return a.cards == 1 || a.one_form || rows <= kM; };
  using Group = mqb::berghain::ListGroup;
  using mqb::berghain::rows_from;
  std::vector<Group> groups;
  const auto of = [&](Form form, Group g) {
    g.form = uint8_t(form);
    groups.push_back(std::move(g));
  };

  // --- one request ---
  const Group own{.drafts_only = true, .padded = true, .keeps_one = true, .in_order = true, .grouped_from = pend ? 2u : 1u,
                  .start_upto = Group::kNever};
  const auto chain = [&](std::vector<uint32_t> rows) {
    Group g = own;
    g.exact = exact(rows.back());
    g.rows = std::move(rows);
    return g;
  };
  of(Form::Own, chain(rows_from(1, a.step_head ? MtpDims::kVerifyRows : a.taps ? kM : 1)));
  if (in_order && !kv8 && a.step_head && a.cards == 1) {   // long chains out of the prompt's own text
    Group g = chain({kWide, kWideRows}), most = chain({DecodeScratchDims::kDeepM});
    most.upto = kDeep64MaxKeys;
    g.start_upto = most.start_upto = 0;
    of(Form::Own, std::move(g)), of(Form::Own, std::move(most));
  }
  if (in_order && !kv8 && a.taps) {
    of(Form::Own, chain({kWide}));
    if (a.trees && a.cards == 1) {
      Group g = chain({kWide});
      g.role = ListRole::Tree;
      of(Form::OwnTree, std::move(g));
    }
  }

  // --- several requests: 2 to 8 rows, and with rows that wait beside their states 16 and 32 ---
  // The delta-net kernels take 8 rows of a request. Without rows that wait beside the states a list leaves each state behind
  // the run's last row, so a run is the pending id alone.
  const auto any = [&](Form form, std::vector<uint32_t> rows, Group g) {
    g.of = Group::Of::Any, g.exact = exact(rows.back()), g.rows = std::move(rows);
    g.grouped_from = 1, g.start_upto = Group::kNever;
    of(form, std::move(g));
  };
  const Group rows{.run = pend ? kM : 1, .least = 2, .by_request = true};
  any(Form::Rows, rows_from(2, kM), rows);
  if (pend)
    for (const uint32_t M : {kWide, kWideRows}) any(Form::Rows, {M}, rows);
  // draft trees of a drafter whose block is 8 rows
  const bool most16 = a.draft_most >= kWide - 1;
  if (a.taps && a.trees && a.mover && !most16 && a.built && std::ranges::all_of(rows_tree_names(d, kv8), a.built))
    for (const uint32_t M : {kM, kWide, kWideRows}) any(Form::RowsTree, {M}, {.role = ListRole::Tree, .run = kWide, .by_request = true});

  // --- what keeping rows needs ---
  if (pend) of(Form::Settle, {.role = ListRole::Settle, .rows = {0}, .start_upto = Group::kNever});
  // the drafting head's kept hidden rows move with the trees' rows; without a mover they are copied
  const auto follows = [&](Form form, Group g, auto after) {
    g.role = ListRole::Keep;
    g.after = [after](const ListRow& r, uint8_t f) { return after(r, Form(f)); };
    of(form, std::move(g));
  };
  const bool moves = a.step_head && a.mover;
  follows(Form::Moved, {.of = Group::Of::Any, .grouped_from = 0, .start_upto = Group::kNever},
          [moves](const ListRow&, Form f) { return moves || f == Form::RowsTree; });
  if (a.step_head && !a.mover) follows(Form::Hidden, {}, [](const ListRow&, Form) { return true; });
  follows(Form::OwnPath, {.start_upto = Group::kNever}, [](const ListRow&, Form f) { return f == Form::OwnTree; });
  follows(Form::Ring, {.start_upto = Group::kNever}, [](const ListRow& r, Form f) { return f == Form::Own && r.rows > kWide; });
  if (a.best) of(Form::Best, {.role = ListRole::Best, .of = Group::Of::Any, .readable = a.best});

  mqb::berghain::ListTable made = mqb::berghain::list_table(groups, {.requests = a.requests, .a_card = kQwen38.requests_a_card,
                                                                     .draft_most = a.draft_most, .deterministic = a.deterministic, .step_rows = a.most,
                                                                     .short_head = a.coarse ? kQwen38.short_head_on(a.cards) : nullptr});
  Lists t;
  t.moved = made.find(uint8_t(Form::Moved)), t.hidden = made.find(uint8_t(Form::Hidden));
  t.path = made.find(uint8_t(Form::OwnPath)), t.ring = made.find(uint8_t(Form::Ring));
  t.rows = std::move(made.rows);
  for (size_t i = 0; i < t.rows.size(); ++i) t.forms.push_back({.form = Form(made.made[i].form), .coarse = !t.rows[i].logits || t.rows[i].both, .whole = t.rows[i].logits});
  t.step_rows = most_rows(t.rows);
  // between cards the drafting head's rows take twice the attention scratch: its heads are both cards' shares
  t.scratch_rows = t.step_rows > kWideRows || (a.cards > 1 && t.step_rows > kWide) ? DecodeScratchDims::kDeepM
                   : t.step_rows > kWide                                          ? kWideRows
                                                                                  : kWide;
  return t;
}

}  // namespace model::q38
