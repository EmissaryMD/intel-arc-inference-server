#include "model/qwen4/lists.h"

#include <algorithm>
#include <utility>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/kernels.h"
#include "kernels/lists.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"
#include "model/qwen4/sizes.h"
#include "mqb/blocks/row_moves.h"

namespace model::qwen4 {
uint32_t Lists::first(const ListKey& key, uint32_t place) const {
  uint32_t r = 0;
  for (uint32_t p = 0; p < place; ++p) r += width(key, p);
  return r;
}

bool Lists::rings(const ListKey& key, uint32_t place) const {
  const ListForm& f = form(key);
  return f.form == Form::Wide || (f.form == Form::Shared && width(key, place) > kVerifyRows);
}

namespace {
// Whether the builds for draft trees are there that a list of `M` rows binds, its requests' rows dealt by `deal` (one
// request: its own list). A request's 5 rows and more run its own indexer and n-gram launches.
bool tree_built(const Qwen4ExpDesc& d, const mqb::andermatt::ListsAsk& ask, uint32_t M, std::span<const uint8_t> deal) {
  if (!ask.built(mqb::blocks::RowMover::kKernel)) return false;
  const kernels::ShapeSet& sh = kernels::shapes(d);
  const bool two = ask.cards > 1, paged = pages_of(ask.requests) == Pages::Table, own = deal.size() < 2;
  const uint32_t runs = uint32_t(deal.size()), widest = own ? M : *std::ranges::max_element(deal);
  const auto built = [&](std::string v, bool keys) { return ask.built((keys && paged ? kernels::kv_paged(v) : v) + kTree); };
  const auto kv = [&](const std::string& v) { return d.kv8 ? kernels::kv8_variant(v) : v; };
  const std::string prep = kv(two ? kernels::attention::tp_attn_prep_variant(M,
      sh) : kernels::attention::attn_prep_shape_variant(M, 2, sh));
  if (!built(own ? prep : kernels::runs_variant(prep, runs), true)) return false;
  const std::string delta = own ? two ? kernels::delta::tp_gdn_defer_variant(M, sh) : kernels::delta::gdn_defer_variant(M, sh)
                            : two ? kernels::delta::tp_gdn_defer_runs_variant(std::max(widest, kVerifyRows), runs, sh)
                                  : kernels::delta::gdn_defer_runs_variant(std::max(widest, kVerifyRows), runs, sh);
  if (!built(delta, false)) return false;
  if (!own && widest <= kVerifyRows) {
    if (!built(kernels::runs_variant(kernels::sparse_attention::qsa_variant(M, false, sh), runs), true)) return false;
  } else if (own) {
    if (!built(kernels::sparse_attention::wide_qsa_variant(M, sh), true)) return false;
  } else {
    for (const uint8_t n : deal)
      if (!built(n > kVerifyRows ? kernels::sparse_attention::wide_qsa_variant(n,
          sh) : kernels::sparse_attention::qsa_variant(n, false, sh), true)) return false;
  }
  if (!d.has_ple()) return true;
  if (own) return built(kernels::embedding::wide_ple_variant(M, sh), false);
  return std::ranges::all_of(deal, [&](uint8_t n) {
    return built(n > kVerifyRows ? kernels::embedding::wide_ple_variant(n,
        sh) : kernels::embedding::pf_ple_verify_variant(sh), false);
  });
}
}  // namespace

Lists lists_of(const Qwen4ExpDesc& d, const mqb::andermatt::ListsAsk& ask, const std::function<bool(uint32_t rows)>& best) {
  using Group = mqb::andermatt::ListGroup;
  using For = Group::For;
  using Deal = std::span<const uint8_t>;
  using mqb::andermatt::rows_from;
  const kernels::ShapeSet& sh = kernels::shapes(d);
  const bool two = ask.cards > 1, moe = kernels::is_set(sh, kernels::kQwen4Moe);

  // --- the kernels a list needs ---
  const bool rows8 = !d.dense() && ask.built(two ? kernels::cards::tp_wide_moe_cross_variant(0, kDfRows, sh)
                                                 : kernels::residual::hc_combine_norm_variant(kDfRows, kernels::residual::HcSrc::Embed, 0, true, sh));
  // Not at Qwen4-35B-A3B's widths on two cards: its experts' kernel spills more than any of the prompt pass, and a long
  // prompt behind it is not run on cards with the driver's spill buffer reserved at load.
  const bool rows16 = !d.dense() && !(two && moe) &&
                      ask.built(two ? kernels::cards::tp_wide_moe_cross_variant(0, kWideRows, sh) : kernels::sparse_attention::wide_qsa_variant(kWideRows, sh));
  const auto wide = [&](uint32_t rows, Deal) { return rows <= kDfRows ? rows8 : rows16; };
  constexpr uint32_t kSets = kWideRows / kVerifyRows;
  const bool stages = !d.dense() && (two ? ask.built(kernels::cards::tp_wide_moe_cross_variant(0, kWideRows, sh)) &&
                                               ask.built(kernels::delta::tp_gdn_defer_runs_variant(kVerifyRows, kSets, sh))
                                         : ask.built(kernels::experts::rows_moe_variant(kWideRows, false, sh)));
  const auto spread = [&](uint32_t places, uint32_t rows) {
    return ask.built(two ? kernels::delta::tp_gdn_defer_runs_variant(kVerifyRows, places, sh)
                         : kernels::delta::gdn_defer_runs_variant(kVerifyRows, places, sh)) &&
           ask.built(two ? kernels::experts::tp_rows_moe_variant(rows, false, sh) : kernels::experts::rows_moe_variant(rows, false, sh));
  };
  const auto dealt = [&](uint32_t rows, Deal deal) {
    const uint32_t places = uint32_t(deal.size()), widest = std::ranges::max(deal);
    if (!stages || ((rows == kDfRows || widest > kVerifyRows) && !rows8)) return false;
    if (widest >= kVerifyRows) return rows <= kWideRows || spread(places, rows);
    // one or two rows a request, for a step whose deepest request drafts none or one: they cost a quarter or a half of the
    // rows in every product
    if (rows != kDfRows && rows / 2 >= places * deal[0]) return false;
    if (rows == kTpRows && !spread(std::min(ask.requests, ask.a_card), kTpRows)) return false;
    return ask.built(kernels::kv_paged(kernels::runs_variant(
        two ? kernels::attention::tp_attn_prep_variant(rows, sh) : kernels::sparse_attention::qsa_variant(rows, false, sh), places)));
  };

  std::vector<Group> groups;
  const auto of = [&](Form form, Group g) {
    g.form = uint8_t(form);
    groups.push_back(std::move(g));
  };
  // --- one request: one place, all its rows, so that the pages reach the rows that repeat its last draft; a second variant
  // hands experts off to the CPU ---
  const Group own{.exact = false, .hands_off = true, .padded = true, .in_order = true, .grouped_from = 1, .start_upto = Group::kNever};
  Group first = own, plain = own;
  first.drafter = For::Head, first.rows = {1}, first.first = true, first.upto = 1, first.exact = true;
  plain.rows = rows_from(1, kVerifyRows), plain.drafts_only = true, plain.exact = true;
  of(Form::First, std::move(first)), of(Form::Rows, std::move(plain));
  Group chain = own, copied = own, tree = own;
  chain.rows = rows_from(kVerifyRows + 1, kDfRows), chain.drafts_only = true, chain.built = wide;
  copied.rows = {kWideRows}, copied.drafter = For::Head, copied.built = wide;   // a looked-up run beside the head
  of(Form::Wide, std::move(chain)), of(Form::Wide, std::move(copied));

  // --- several requests, 4 rows each and 8 for one that drafts past them; the hosts' experts are computed for one request's
  // lists only ---
  Group shared{.of = Group::Of::Places, .rows = {kDfRows, kWideRows, kTpRows, kTpRows64}, .host_experts = false, .built = dealt, .from = 1,
               .exact = false, .grouped_from = 1,
               .places = {.share = kVerifyRows, .wide = kDfRows, .narrow = {1, 2}, .sets = kSets, .kept_sets = kKeptSets}};
  of(Form::Shared, shared);

  // --- draft trees, beside a block drafter: each list of 4 rows a request and more once more ---
  tree.role = ListRole::Tree, tree.drafter = For::Block, tree.rows = {kDfRows, kWideRows};
  tree.built = [&](uint32_t rows, Deal deal) { return !d.dense() && (rows <= kDfRows || rows16) && tree_built(d, ask, rows, deal); };
  of(Form::Wide, std::move(tree));
  shared.role = ListRole::Tree, shared.drafter = For::Block;
  shared.places.narrow.clear();
  shared.built = [&](uint32_t rows, Deal deal) { return dealt(rows, deal) && tree_built(d, ask, rows, deal); };
  of(Form::Shared, std::move(shared));

  // --- before a state is read, and behind a step ---
  const auto follows = [&](Form form, Group g, auto after) {
    g.role = ListRole::Keep, g.start_upto = Group::kNever;
    g.after = [after](const ListRow& r, uint8_t f) { return after(r, Form(f)); };
    of(form, std::move(g));
  };
  of(Form::Settle, {.role = ListRole::Settle, .rows = {1}, .start_upto = Group::kNever});
  follows(Form::HeadRow, {.drafter = For::Head, .each = true}, [](const ListRow& r, Form) { return r.most == 0; });
  follows(Form::Path, {.rows = {kWideRows}, .grouped_from = 1}, [](const ListRow& r, Form) { return r.role == ListRole::Tree; });
  follows(Form::Rings, {.grouped_from = 1}, [](const ListRow& r, Form) { return std::ranges::max(r.deal) > kVerifyRows; });
  of(Form::Best, {.role = ListRole::Best, .built = [&](uint32_t rows, Deal) { return best && best(rows); }});

  Lists t{mqb::andermatt::list_table(groups, ask), {}, {}};
  const bool full = ask.drafter == mqb::andermatt::Drafter::Head || t.has(Form::Path);
  for (size_t i = 0; i < t.rows.size(); ++i) {
    const ListRow& r = t.rows[i];
    ListForm f{.form = Form(t.made[i].form), .rows = r.rows, .tree = r.role == ListRole::Tree};
    if (f.form == Form::Shared) t.stages.push_back(f.stage = stage_rows(r.rows));
    if (f.form == Form::Settle || f.form == Form::HeadRow || f.form == Form::Path) f.rows = 1;
    if (f.form == Form::Rings) f.rows = full ? kWideRows : kDfRows;
    t.forms.push_back(f);
  }
  std::ranges::sort(t.stages);
  t.stages.erase(std::ranges::unique(t.stages).begin(), t.stages.end());
  return t;
}

}  // namespace model::qwen4
