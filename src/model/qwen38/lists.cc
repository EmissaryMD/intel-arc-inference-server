#include "model/qwen38/lists.h"

#include <algorithm>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "model/qwen38/tp_names.h"
#include "mqb/blocks/row_moves.h"

namespace model::q38 {

using mqb::mnemosyne::KvCache;

namespace {
constexpr uint32_t kM = DecodeScratchDims::kM;
constexpr uint32_t kWide = DecodeScratchDims::kWideM, kWideRows = DecodeScratchDims::kWideRowsM;
}  // namespace

Lists lists_of(const ModelDesc& card, KvCache kv, bool coarse, const mqb::andermatt::ListsAsk& ask, std::function<bool(uint32_t rows)> best) {
  using Group = mqb::andermatt::ListGroup;
  using For = Group::For;
  using mqb::andermatt::rows_from;
  const bool kv8 = kv == KvCache::Int8;
  const auto bf16 = [kv8](uint32_t, std::span<const uint8_t>) { return !kv8; };
  const auto mover = [&ask](uint32_t, std::span<const uint8_t>) { return ask.built(mqb::blocks::RowMover::kKernel); };
  std::vector<Group> groups;
  const auto of = [&](Form form, Group g) {
    g.form = uint8_t(form);
    groups.push_back(std::move(g));
  };

  // --- one request ---
  const Group own{.drafts_only = true, .padded = true, .keeps_one = true, .in_order = true, .start_upto = Group::kNever};
  const auto chain = [&](For drafter, std::vector<uint32_t> rows) {
    Group g = own;
    g.drafter = drafter, g.rows = std::move(rows);
    g.grouped_from = drafter == For::NoDrafter ? 1 : 2;   // a row that waits beside the state has launches of its own
    return g;
  };
  of(Form::Own, chain(For::NoDrafter, {1}));
  of(Form::Own, chain(For::ADrafter, rows_from(1, MtpDims::kVerifyRows)));
  of(Form::Own, chain(For::Block, rows_from(MtpDims::kVerifyRows + 1, kM)));
  // Long chains out of the prompt's own text, and a tree of 16 rows: their kernels read bf16 K/V rows that lie side by side.
  // Chains of 32 and 64 rows and the tree are built at one card's shapes alone.
  Group deep = chain(For::Head, {kWide, kWideRows, DecodeScratchDims::kDeepM}), wide = chain(For::Block, {kWide});
  deep.alone = wide.alone = true;
  deep.built = wide.built = bf16;
  deep.most_cards = 1, deep.start_upto = 0;
  Group tree = wide;
  tree.role = ListRole::Tree, tree.most_cards = 1;
  of(Form::Own, std::move(deep)), of(Form::Own, std::move(wide)), of(Form::OwnTree, std::move(tree));

  // --- several requests: 2 to 8 rows, and with rows that wait beside their states 16 and 32 ---
  // The delta-net kernels take 8 rows of a request. Without rows that wait beside the states a list leaves each state behind
  // the run's last row, so a run is the pending id alone.
  const Group any{.of = Group::Of::Any, .by_request = true, .grouped_from = 1, .start_upto = Group::kNever};
  const auto rows = [&](Form form, ListRole role, For drafter, std::vector<uint32_t> rows, uint32_t run) {
    Group g = any;
    g.role = role, g.drafter = drafter, g.rows = std::move(rows), g.run = run;
    g.least = role == ListRole::Tree ? 1 : 2;
    return of(form, std::move(g)), &groups.back();
  };
  rows(Form::Rows, ListRole::Step, For::NoDrafter, rows_from(2, kM), 1);
  rows(Form::Rows, ListRole::Step, For::ADrafter, rows_from(2, kM), kM);
  for (const uint32_t M : {kWide, kWideRows}) rows(Form::Rows, ListRole::Step, For::ADrafter, {M}, kM);
  for (const uint32_t M : {kM, kWide, kWideRows}) {   // draft trees of a drafter whose block is 8 rows
    Group& g = *rows(Form::RowsTree, ListRole::Tree, For::Block, {M}, kWide);
    g.most_drafts = kWide - 2;
    g.built = [&card, &ask, kv8, mover](uint32_t m, std::span<const uint8_t> deal) {
      return mover(m, deal) && std::ranges::all_of(rows_tree_names(card, kv8), ask.built);
    };
  }

  // --- what keeping rows needs ---
  of(Form::Settle, {.role = ListRole::Settle, .rows = {0}, .drafter = For::ADrafter, .start_upto = Group::kNever});
  const auto follows = [&](Form form, Group g, auto after) {
    g.role = ListRole::Keep;
    g.after = [after](const ListRow& r, uint8_t f) { return after(r, Form(f)); };
    of(form, std::move(g));
  };
  // the drafting head's kept hidden rows move as the trees' rows do; without a mover they are copied
  follows(Form::Moved, {.of = Group::Of::Any, .drafter = For::Head, .built = mover, .grouped_from = 0, .start_upto = Group::kNever},
          [](const ListRow&, Form) { return true; });
  follows(Form::Moved, {.of = Group::Of::Any, .drafter = For::Block, .grouped_from = 0, .start_upto = Group::kNever},
          [](const ListRow&, Form f) { return f == Form::RowsTree; });
  follows(Form::Hidden, {.drafter = For::Head, .built = std::not_fn(mover)}, [](const ListRow&, Form) { return true; });
  follows(Form::OwnPath, {.start_upto = Group::kNever}, [](const ListRow&, Form f) { return f == Form::OwnTree; });
  follows(Form::Ring, {.start_upto = Group::kNever}, [](const ListRow& r, Form f) { return f == Form::Own && r.rows > kWide; });
  of(Form::Best, {.role = ListRole::Best, .of = Group::Of::Any,
                  .built = [&best](uint32_t m, std::span<const uint8_t>) { return best && best(m); }});
  mqb::andermatt::ListsAsk of_copy = ask;
  if (!coarse) of_copy.short_head = nullptr;
  return mqb::andermatt::list_table(groups, of_copy);
}

uint32_t scratch_rows(const Lists& lists, uint32_t cards) {
  const uint32_t rows = most_rows(lists.rows);
  // between cards the drafting head's rows take twice the attention scratch: its heads are both cards' shares
  return rows > kWideRows || (cards > 1 && rows > kWide) ? DecodeScratchDims::kDeepM : rows > kWide ? kWideRows : kWide;
}

}  // namespace model::q38
