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
#include "mqb/berghain/lists.h"
#include "mqb/experts/settings.h"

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

uint32_t Lists::tree_rows() const {
  uint32_t n = 0;
  for (const ListForm& f : forms)
    if (f.tree) n = std::max(n, f.rows);
  return n;
}

namespace {
// Whether the builds for draft trees are there that a list of `M` rows binds, its requests' rows dealt by `deal` (one
// request: its own list). A request's 5 rows and more run its own indexer and n-gram launches.
bool tree_built(const Qwen4ExpDesc& d, const ListsAsk& ask, uint32_t M, std::span<const uint8_t> deal) {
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

Lists lists_of(const Qwen4ExpDesc& d, const ListsAsk& ask) {
  using Group = mqb::berghain::ListGroup;
  using mqb::berghain::rows_from;
  const kernels::ShapeSet& sh = kernels::shapes(d);
  const bool two = ask.cards > 1, moe = kernels::is_set(sh, kernels::kQwen4Moe);
  std::vector<Group> groups;
  const auto of = [&](Form form, Group g) {
    g.form = uint8_t(form);
    groups.push_back(std::move(g));
  };

  // --- one request: one place, all its rows, so that the pages reach the rows that repeat its last draft ---
  Group own{.padded = true, .in_order = true, .grouped_from = 1, .start_upto = Group::kNever};
  // a second one that hands experts off to the CPU
  const auto variants = [&](const Group& g) { return ask.host_experts && std::ranges::all_of(g.rows, mqb::experts::host_takes) ? 2u : 1u; };
  if (ask.head) {
    Group first = own;
    first.rows = {1}, first.upto = 1, first.variants = variants(first);
    of(Form::First, std::move(first));
    own.from = 1;
  }
  const auto rows_of = [&](Form form, std::vector<uint32_t> rows, bool drafts_only, ListRole role = ListRole::Step) {
    Group g = own;
    g.role = role, g.rows = std::move(rows), g.drafts_only = drafts_only, g.exact = form == Form::Rows, g.variants = variants(g);
    of(form, std::move(g));
  };
  rows_of(Form::Rows, rows_from(1, kVerifyRows), true);
  const auto wide_built = [&](uint32_t rows) {
    return ask.built(two ? kernels::cards::tp_wide_moe_cross_variant(0, rows, sh) : kernels::sparse_attention::wide_qsa_variant(rows, sh));
  };
  const bool rows8 = !d.dense() && ask.built(two ? kernels::cards::tp_wide_moe_cross_variant(0, kDfRows, sh)
                                                 : kernels::residual::hc_combine_norm_variant(kDfRows, kernels::residual::HcSrc::Embed, 0, true, sh));
  if (rows8) rows_of(Form::Wide, rows_from(kVerifyRows + 1, kDfRows), true);
  // Not at Qwen4-35B-A3B's widths on two cards: its experts' kernel spills more than any of the prompt pass, and a long
  // prompt behind it is not run on cards with the driver's spill buffer reserved at load.
  const bool rows16 = !d.dense() && !(two && moe) && wide_built(kWideRows);
  if (ask.head && rows16) rows_of(Form::Wide, {kWideRows}, false);   // a looked-up run beside the head

  // --- several requests, 4 rows each and 8 for one that drafts past them; the hosts' experts are computed for one request's
  // lists only ---
  const auto spread = [&](uint32_t places, uint32_t rows) {
    return ask.built(two ? kernels::delta::tp_gdn_defer_runs_variant(kVerifyRows, places, sh)
                         : kernels::delta::gdn_defer_runs_variant(kVerifyRows, places, sh)) &&
           ask.built(two ? kernels::experts::tp_rows_moe_variant(rows, false, sh) : kernels::experts::rows_moe_variant(rows, false, sh));
  };
  constexpr uint32_t kSets = kWideRows / kVerifyRows;
  const uint32_t a_card = q4_settings(d).requests_a_card;
  const auto built = [&](uint32_t rows, std::span<const uint8_t> deal) {
    const uint32_t places = uint32_t(deal.size());
    if (std::ranges::max(deal) >= kVerifyRows) return rows <= kWideRows || spread(places, rows);
    // one or two rows a request, for a step whose deepest request drafts none or one: they cost a quarter or a half of the
    // rows in every product
    if (rows != kDfRows && rows / 2 >= places * deal[0]) return false;
    if (rows == kTpRows && !spread(std::min(ask.requests, a_card), kTpRows)) return false;
    return ask.built(kernels::kv_paged(kernels::runs_variant(
        two ? kernels::attention::tp_attn_prep_variant(rows, sh) : kernels::sparse_attention::qsa_variant(rows, false, sh), places)));
  };
  const bool several = !d.dense() && !ask.host_experts &&
                       (two ? ask.built(kernels::cards::tp_wide_moe_cross_variant(0, kWideRows, sh)) &&
                                  ask.built(kernels::delta::tp_gdn_defer_runs_variant(kVerifyRows, kSets, sh))
                            : ask.built(kernels::experts::rows_moe_variant(kWideRows, false, sh)));
  Group shared{.of = Group::Of::Places, .rows = {kWideRows, kTpRows}, .from = 1, .exact = false, .grouped_from = 1,
               .places = {.share = kVerifyRows, .wide = rows8 ? kDfRows : 0, .narrow = {1, 2}, .sets = kSets, .kept_sets = kKeptSets,
                          .built = built}};
  if (rows8) shared.rows.insert(shared.rows.begin(), kDfRows);
  if (two) shared.rows.push_back(kTpRows64);
  if (several) of(Form::Shared, shared);

  // --- draft trees, beside a block drafter: each list of 4 rows a request and more once more ---
  if (ask.trees && !ask.head && !d.dense()) {
    const auto alone = [&](uint32_t rows) { return tree_built(d, ask, rows, std::vector<uint8_t>{uint8_t(rows)}); };
    if (alone(kDfRows)) rows_of(Form::Wide, {kDfRows}, false, ListRole::Tree);
    if (rows16 && alone(kWideRows)) rows_of(Form::Wide, {kWideRows}, false, ListRole::Tree);
    shared.role = ListRole::Tree;
    shared.places.narrow.clear();
    shared.places.built = [&](uint32_t rows, std::span<const uint8_t> deal) { return built(rows, deal) && tree_built(d, ask, rows, deal); };
    if (several) of(Form::Shared, shared);
  }

  // --- before a state is read, and behind a step ---
  const auto follows = [&](Form form, Group g, auto after) {
    g.role = ListRole::Keep, g.start_upto = Group::kNever;
    g.after = [after](const ListRow& r, uint8_t f) { return after(r, Form(f)); };
    of(form, std::move(g));
  };
  of(Form::Settle, {.role = ListRole::Settle, .rows = {1}, .start_upto = Group::kNever});
  if (ask.head) follows(Form::HeadRow, {.each = true}, [](const ListRow& r, Form) { return r.most == 0; });
  follows(Form::Path, {.rows = {kWideRows}, .grouped_from = 1}, [](const ListRow& r, Form) { return r.role == ListRole::Tree; });
  follows(Form::Rings, {.grouped_from = 1}, [](const ListRow& r, Form) { return std::ranges::max(r.deal) > kVerifyRows; });
  if (ask.best) of(Form::Best, {.role = ListRole::Best, .readable = ask.best});

  mqb::berghain::ListTable made = mqb::berghain::list_table(groups, {.requests = ask.requests, .a_card = a_card, .draft_most = ask.draft_most,
                                                                     .deterministic = ask.deterministic, .step_rows = ask.step_rows});
  Lists t;
  t.settle_list = made.find(uint8_t(Form::Settle)), t.head_row_list = made.find(uint8_t(Form::HeadRow));
  t.path_list = made.find(uint8_t(Form::Path)), t.rings_list = made.find(uint8_t(Form::Rings));
  t.rows = std::move(made.rows);
  for (size_t i = 0; i < t.rows.size(); ++i) {
    const ListRow& r = t.rows[i];
    ListForm f{.form = Form(made.made[i].form), .rows = r.rows, .tree = r.role == ListRole::Tree};
    if (r.role == ListRole::Step && r.most == 0) t.deepest = std::max(t.deepest, r.rows);
    if (f.form == Form::Shared) t.stages.push_back(f.stage = stage_rows(r.rows));
    if (f.form == Form::Settle || f.form == Form::HeadRow || f.form == Form::Path) f.rows = 1;
    if (f.form == Form::Rings) f.rows = ask.head || t.path_list != UINT32_MAX ? kWideRows : kDfRows;
    t.forms.push_back(f);
  }
  std::ranges::sort(t.stages);
  t.stages.erase(std::ranges::unique(t.stages).begin(), t.stages.end());
  return t;
}

}  // namespace model::qwen4
