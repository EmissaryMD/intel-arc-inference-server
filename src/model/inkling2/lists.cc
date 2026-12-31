#include "model/inkling2/lists.h"

#include <stdexcept>
#include <string>

#include "model/inkling2/share.h"

namespace model::inkling2 {

Lists::Lists(const CopyAsk& ask, uint32_t cards, bool trees) {
  using Group = mqb::berghain::ListGroup;
  using mqb::berghain::rows_from;
  const auto after = [](Form of) { return [of](const ListRow&, uint8_t form) { return Form(form) == of; }; };
  // Recorded at their first use: most of the table is never asked for. A row's bits are the same in every list. The
  // projections and the controllers of two rows and more run side by side.
  std::vector<Group> groups{{.form = uint8_t(Form::Own), .rows = rows_from(1, kRows), .far = true, .whole = true,
                             .keeps_one = true, .grouped_from = 2}};
  // the attention launches a run a request
  if (trees)
    groups.push_back({.form = uint8_t(Form::Trees), .role = ListRole::Tree, .of = Group::Of::Any,
                      .rows = {kTreeRows.begin(), kTreeRows.end()}, .run = kStepRows, .by_request = true, .far = true, .whole = true, .grouped_from = 2});
  groups.push_back({.form = uint8_t(Form::Shared), .of = Group::Of::Any, .rows = rows_from(2, kStepRows), .run = kRows,
                    .by_request = true, .far = true, .whole = true, .grouped_from = 2});
  groups.push_back({.form = uint8_t(Form::Keep), .role = ListRole::Keep, .rows = rows_from(2, kRows), .grouped_from = 2, .each = true});
  groups.push_back({.form = uint8_t(Form::KeepTree), .role = ListRole::Keep, .of = Group::Of::Any, .rows = {kStepRows},
                    .grouped_from = 2, .after = after(Form::Trees)});
  groups.push_back({.form = uint8_t(Form::KeepRows), .role = ListRole::Keep, .of = Group::Of::Any, .rows = {kStepRows},
                    .grouped_from = 2, .after = after(Form::Shared)});
  groups.push_back({.form = uint8_t(Form::Best), .role = ListRole::Best, .of = Group::Of::Any});
  table = mqb::berghain::list_table(groups, {.requests = ask.requests, .a_card = kInkling2.requests_a_card, .deterministic = ask.deterministic,
                                                .step_rows = ask.step_rows, .far = kInkling2.far_steps ? kInkling2.far_steps->from : 0,
                                                .short_head = kInkling2.short_head_on(cards)});
  keep_rows = table.find(uint8_t(Form::KeepRows)), keep_tree = table.find(uint8_t(Form::KeepTree));
}

uint32_t Lists::runs(uint32_t list) const {
  const ListRow& r = table.rows[list];
  return r.most + (r.role == ListRole::Tree && r.rows > kRows ? 1 : 0);
}

uint32_t Lists::keep_of(uint32_t had, uint32_t kept) const {
  const std::vector<ListRow>& rows = table.rows;
  for (uint32_t i = 0; i < rows.size(); ++i)
    if (rows[i].role == ListRole::Keep && rows[i].kept == kept && rows[i].rows == had) return i;
  throw std::logic_error("Inkling 2 Mini: no list keeps " + std::to_string(kept) + " of " + std::to_string(had) + " rows");
}

Lists lists_of(const CopyAsk& ask, uint32_t cards) {
  const Part part{0, cards};
  const bool kv8 = ask.kv == KvForm::Int8;
  return {ask, cards, ask.draft_trees && trees_built(part, kv8)};
}

}  // namespace model::inkling2
