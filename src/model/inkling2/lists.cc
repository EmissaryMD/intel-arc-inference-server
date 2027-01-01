#include "model/inkling2/lists.h"

#include <span>
#include <vector>

#include "model/inkling2/share.h"

namespace model::inkling2 {

Lists lists_of(bool kv8, const mqb::andermatt::ListsAsk& ask) {
  using Group = mqb::andermatt::ListGroup;
  using mqb::andermatt::rows_from;
  const Part part{0, ask.cards};
  const auto after = [](Form of) { return [of](const ListRow&, uint8_t form) { return Form(form) == of; }; };
  // Recorded at their first use: most of the table is never asked for. A row's bits are the same in every list. The
  // projections and the controllers of two rows and more run side by side.
  return mqb::andermatt::list_table(
      std::vector<Group>{
          {.form = uint8_t(Form::Own), .rows = rows_from(1, kRows), .far = true, .whole = true, .keeps_one = true, .grouped_from = 2},
          // the attention launches a run a request
          {.form = uint8_t(Form::Trees), .role = ListRole::Tree, .of = Group::Of::Any, .rows = {kTreeRows.begin(), kTreeRows.end()},
           .built = [&](uint32_t, std::span<const uint8_t>) { return trees_built(part, kv8, ask.built); },
           .run = kStepRows, .by_request = true, .far = true, .whole = true, .grouped_from = 2},
          {.form = uint8_t(Form::Shared), .of = Group::Of::Any, .rows = rows_from(2, kStepRows), .run = kRows, .by_request = true,
           .far = true, .whole = true, .grouped_from = 2},
          {.form = uint8_t(Form::Keep), .role = ListRole::Keep, .rows = rows_from(2, kRows), .grouped_from = 2, .each = true},
          {.form = uint8_t(Form::KeepTree), .role = ListRole::Keep, .of = Group::Of::Any, .rows = {kStepRows}, .grouped_from = 2,
           .after = after(Form::Trees)},
          {.form = uint8_t(Form::KeepRows), .role = ListRole::Keep, .of = Group::Of::Any, .rows = {kStepRows}, .grouped_from = 2,
           .after = after(Form::Shared)},
          {.form = uint8_t(Form::Best), .role = ListRole::Best, .of = Group::Of::Any}},
      ask);
}

uint32_t runs_of(const ListRow& list) { return list.most + (list.role == ListRole::Tree && list.rows > kRows ? 1 : 0); }

}  // namespace model::inkling2
