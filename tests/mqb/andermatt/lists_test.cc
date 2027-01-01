// mqb::andermatt::list_table, host only: out of a made-up model's groups, for 1 to 16 requests, a step of any number of
// requests that brings any rows its groups are built for has a list; no list is one the copy cannot fill past the next
// smaller one; a list that runs once a request is made for a card's requests and once more for a step of more; deals hold
// their rows; a group stands in the copies it is for; what keeps rows is there where the rows are; a deterministic copy has none but exact lists; and no list that computes
// rows, nor one that follows it, is wider than what stands beside the model takes.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <span>
#include <vector>

#include "check.h"
#include "model/one_head.h"
#include "mqb/andermatt/lists.h"

namespace {
using model::ListRole;
using model::ListRow;
using mqb::andermatt::Drafter;
using mqb::andermatt::list_table;
using mqb::andermatt::ListGroup;
using mqb::andermatt::ListsAsk;
using mqb::andermatt::ListTable;
using mqb::andermatt::rows_from;
using Of = ListGroup::Of;

enum Form : uint8_t { kOwn, kCoarse, kRows, kTree, kPlaces, kSettle, kKeep, kKeepTree, kNone, kBest };

// The first list of a form that takes `requests` requests with `rows` rows at `pos`.
const ListRow* list(const ListTable& t, uint8_t form, uint32_t rows, uint32_t requests, uint32_t pos = 0) {
  for (size_t i = 0; i < t.rows.size(); ++i) {
    const ListRow& r = t.rows[i];
    if (t.made[i].form == form && r.rows >= rows && r.least <= requests && requests <= std::max(r.most, 1u) &&
        r.from <= pos && (r.upto == 0 || pos < r.upto))
      return &r;
  }
  return nullptr;
}

void test_any() {
  for (uint32_t n = 1; n <= 16; ++n)
    for (const bool deterministic : {false, true}) {
      const std::vector<ListGroup> groups{
          {.form = kOwn, .rows = rows_from(1, 8), .drafts_only = true, .far = true, .keeps_one = true},
          {.form = kCoarse, .rows = rows_from(1, 8), .exact = false, .logits = false},
          {.form = kRows, .of = Of::Any, .rows = {2, 4, 8, 16, 32}, .run = 8, .by_request = true, .far = true},
          {.form = kTree, .role = ListRole::Tree, .of = Of::Any, .rows = {8, 32}, .run = 16},
          {.form = kSettle, .role = ListRole::Settle, .rows = {1}},
          {.form = kKeep, .role = ListRole::Keep, .each = true, .after = [](const ListRow&, uint8_t f) { return f == kOwn; }},
          {.form = kKeepTree, .role = ListRole::Keep, .of = Of::Any, .after = [](const ListRow&, uint8_t f) { return f == kTree; }},
          {.form = kNone, .role = ListRole::Keep, .after = [](const ListRow&, uint8_t f) { return f == kPlaces; }},
          {.form = kBest, .role = ListRole::Best, .of = Of::Any, .built = [](uint32_t rows, std::span<const uint8_t>) { return rows != 2; }}};
      const ListTable t = list_table(groups, {.requests = n, .a_card = 8, .draft_most = 5, .trees = true, .deterministic = deterministic, .far = 1000});
      CHECK_EQ(t.rows.size(), t.made.size());
      for (size_t i = 0; i < t.rows.size(); ++i) {
        const ListRow& r = t.rows[i];
        CHECK(!deterministic || r.exact);
        CHECK(r.held_by(n) && r.most <= n);
        CHECK(t.made[i].form != kOwn || r.rows <= 6);   // the pending id and five drafts
        if (t.made[i].form == kRows) CHECK(r.least * 8 >= r.rows / 2 && r.most <= r.rows && (r.least > 8 || r.most <= 8));
      }
      // one request alone, on both sides of the depth its steps of 4 rows change at
      for (uint32_t rows = 1; rows <= 6; ++rows)
        for (const uint32_t pos : {0u, 5000u}) CHECK(list(t, kOwn, rows, 1, pos));
      // every list of a group whose rows have two forms, whatever its rows and requests, stands on both sides of the position they
      // change at; no other does
      for (size_t i = 0; i < t.rows.size(); ++i) {
        const ListRow& r = t.rows[i];
        const bool two = t.made[i].form == kOwn || t.made[i].form == kRows;
        CHECK_EQ(r.far, two ? 1000u : 0u);
        CHECK(!two || (r.reads_far() ? r.from == 1000 && r.upto == 0 : r.from == 0 && r.upto == 1000));
        if (two && !r.reads_far())
          CHECK(i + 1 < t.rows.size() && t.rows[i + 1].reads_far() && t.rows[i + 1].rows == r.rows && t.rows[i + 1].most == r.most);
      }
      CHECK_EQ(t.has(kCoarse), !deterministic);
      // k requests bring k rows to 8 each, or to what the widest list holds
      CHECK_EQ(t.has(kRows), n > 1);
      for (uint32_t k = 2; k <= n; ++k)
        for (uint32_t rows = k; rows <= std::min(8 * k, 32u); ++rows)
          for (const uint32_t pos : {0u, 999u, 1000u, 5000u}) CHECK(list(t, kRows, rows, k, pos));
      for (uint32_t k = 1; k <= n; ++k) CHECK(list(t, kTree, std::min(16 * k, 32u), k));
      // what keeps the rows, and their best ids
      CHECK(t.has(kSettle) && t.has(kKeepTree) && !t.has(kNone));
      CHECK_EQ(std::ranges::count(t.made, uint8_t(kKeep), &ListTable::Made::form), 6);
      CHECK_EQ(t.rows[t.find(kKeepTree)].rows, 16u);   // a request's most
      for (const ListRow& r : t.rows)
        if (r.role == ListRole::Step || r.role == ListRole::Tree) CHECK(r.rows == 2 || list(t, kBest, r.rows, 1)->rows == r.rows);
      CHECK(std::ranges::none_of(t.rows, [](const ListRow& r) { return r.role == ListRole::Best && r.rows == 2; }));
    }
  std::printf("rows of any requests: a list for every step of 1 to 16\n");
}

void test_places() {
  for (uint32_t n = 1; n <= 16; ++n)
    for (const uint32_t drafts : {3u, 7u}) {
      const std::vector<ListGroup> groups{
          {.form = kOwn, .rows = rows_from(1, 8), .drafts_only = true, .padded = true},
          {.form = kPlaces, .of = Of::Places, .rows = {8, 16, 32, 64},
           .places = {.share = 4, .wide = 8, .narrow = {1, 2}, .sets = 4, .kept_sets = 32}}};
      const ListTable t = list_table(groups, {.requests = n, .a_card = 8, .draft_most = drafts});
      for (const ListRow& r : t.rows) {
        CHECK(!r.deal.empty() && std::accumulate(r.deal.begin(), r.deal.end(), 0u) <= r.rows);
        CHECK_EQ(r.bound, r.most != 0);
        if (r.most == 0) continue;
        CHECK(r.most == r.deal.size() && r.most <= n && r.kept_sets == 32);
        CHECK(!r.at_start || r.most == n);   // one recording: every request has its place
      }
      const auto dealt = [&](std::vector<uint8_t> deal) {
        return std::ranges::any_of(t.rows, [&](const ListRow& r) { return std::ranges::equal(r.deal, deal); });
      };
      for (uint32_t k = 2; k <= n; ++k)
        CHECK(std::ranges::any_of(t.rows, [k](const ListRow& r) { return r.least <= k && k <= r.most && r.deal[0] >= 4; }));
      const bool wide = drafts > 3;
      CHECK_EQ(dealt({8, 8}), wide && n >= 2);
      for (const std::vector<uint8_t>& deal : {std::vector<uint8_t>{8, 4, 4}, std::vector<uint8_t>{4, 8, 4}, std::vector<uint8_t>{4, 4, 8}}) CHECK_EQ(dealt(deal), wide && n >= 3);
      for (const uint8_t rows : {uint8_t(1), uint8_t(2), uint8_t(4)}) {   // past the sets every request has its place
        CHECK_EQ(dealt(std::vector<uint8_t>(std::max(n, 5u), rows)), n > 4);
        if (n > 8) CHECK(dealt(std::vector<uint8_t>(8, rows)));
      }
    }
  std::printf("rows on the requests' own buffers: sets of up to 4, places for up to 8 and up to 16\n");
}

void test_beside() {
  const std::vector<ListGroup> groups{
      {.form = kOwn, .rows = rows_from(1, 8)},
      {.form = kRows, .of = Of::Any, .rows = {2, 4, 8, 16, 32}},
      {.form = kTree, .role = ListRole::Tree, .of = Of::Any, .rows = {8, 32}, .run = 16},
      {.form = kPlaces, .of = Of::Places, .rows = {8, 16, 32, 64},
       .places = {.share = 4, .sets = 4, .kept_sets = 32}},
      {.form = kKeepTree, .role = ListRole::Keep, .of = Of::Any, .rows = {32},
       .after = [](const ListRow& r, uint8_t) { return r.role == ListRole::Tree && r.rows == 32; }},
      {.form = kBest, .role = ListRole::Best, .of = Of::Any}};
  for (uint32_t n = 1; n <= 16; ++n)
    for (const uint32_t most : {8u, 16u, 32u, UINT32_MAX}) {
      const ListTable t = list_table(groups, {.requests = n, .a_card = 8, .trees = true, .step_rows = most});
      for (const ListRow& r : t.rows) CHECK(r.rows <= most);
      CHECK_EQ(t.has(kKeepTree), most >= 32);
      if (n > 1 && n <= most) CHECK(list(t, kRows, std::min(most, 32u), n));   // all of them step at once
    }
  std::printf("beside what takes 8, 16 or 32 rows of a step: no wider list\n");
}

// Draft trees are kept where the build has a list of theirs; else the table is the one of a start without them.
void test_settled_trees() {
  for (const bool build : {false, true})
    for (const bool wanted : {false, true}) {
      uint32_t made = 0;
      bool last = false;
      const ListTable t = mqb::andermatt::settled_table(wanted, [&](bool trees) {
        ++made, last = trees;
        return list_table(std::vector<ListGroup>{{.of = Of::One, .rows = {trees ? 16u : 8u}},
                                                 {.role = ListRole::Tree, .of = Of::One, .rows = {8}, .built = [=](uint32_t, auto) { return build; }}},
                          {.trees = trees});
      });
      CHECK_EQ(last, wanted && build);
      CHECK_EQ(made, wanted && !build ? 2u : 1u);
      CHECK_EQ(t.most(ListRole::Tree), wanted && build ? 8u : 0u);
      CHECK_EQ(t.most(ListRole::Step), wanted && build ? 16u : 8u);
    }
}

// Which copies a group is for.
void test_for() {
  using For = ListGroup::For;
  enum : uint8_t { kAny, kNone, kSome, kHead, kBlock, kOneCard, kFewDrafts, kAlone, kCards, kBranch, kUnbuilt };
  const auto group = [](uint8_t form, ListGroup g) {
    g.form = form, g.rows = {1};
    return g;
  };
  const std::vector<ListGroup> groups{
      group(kAny, {}), group(kNone, {.drafter = For::NoDrafter}), group(kSome, {.drafter = For::ADrafter}),
      group(kHead, {.drafter = For::Head}), group(kBlock, {.drafter = For::Block}), group(kOneCard, {.most_cards = 1}),
      group(kFewDrafts, {.most_drafts = 6}), group(kAlone, {.alone = true}), group(kCards, {.host_experts = false}),
      group(kBranch, {.role = ListRole::Tree}), group(kUnbuilt, {.built = [](uint32_t rows, std::span<const uint8_t> deal) {
        CHECK(deal.size() == 1 && deal[0] == rows);
        return false;
      }})};
  for (const uint32_t cards : {1u, 2u, 3u, 4u})
    for (const uint32_t n : {1u, 2u, 8u, 16u})
      for (const Drafter drafter : {Drafter::None, Drafter::Head, Drafter::Block})
        for (const uint32_t drafts : {3u, 6u, 7u})
          for (const bool trees : {false, true})
            for (const bool host : {false, true}) {
              const ListTable t = list_table(groups, {.cards = cards, .requests = n, .drafter = drafter, .draft_most = drafts,
                                                      .trees = trees, .host_experts = host});
              CHECK(t.has(kAny) && !t.has(kUnbuilt));
              CHECK_EQ(t.has(kNone), drafter == Drafter::None);
              CHECK_EQ(t.has(kSome), drafter != Drafter::None);
              CHECK_EQ(t.has(kHead), drafter == Drafter::Head);
              CHECK_EQ(t.has(kBlock), drafter == Drafter::Block);
              CHECK_EQ(t.has(kOneCard), cards == 1);
              CHECK_EQ(t.has(kFewDrafts), drafts <= 6);
              CHECK_EQ(t.has(kAlone), n == 1);
              CHECK_EQ(t.has(kCards), !host);
              CHECK_EQ(t.has(kBranch), trees);
            }
  std::printf("a group is for a drafter, for so many cards, drafts and requests, for experts on the cards, for trees\n");
}

// A first position of its own, a chain that stands up to a position, and the variant that hands experts to the host.
void test_positions() {
  const std::vector<ListGroup> groups{{.form = kNone, .rows = {1}, .first = true, .upto = 1, .hands_off = true},
                                      {.form = kOwn, .rows = {1, 2, 16, 32, 64}, .hands_off = true}};
  constexpr model::RowLimit kLimits[] = {{.rows = 64, .upto = 90112}};
  for (const bool host : {false, true}) {
    const ListTable t = list_table(groups, {.host_experts = host, .limits = kLimits});
    CHECK_EQ(t.rows.size(), size_t(6));
    CHECK(t.rows[0].from == 0 && t.rows[0].upto == 1);
    for (size_t i = 1; i < t.rows.size(); ++i) CHECK(t.rows[i].from == 1 && t.rows[i].upto == (t.rows[i].rows == 64 ? 90112u : 0u));
    for (const ListRow& r : t.rows) CHECK_EQ(r.variants, host && r.rows <= 16 ? 2u : 1u);
    CHECK_EQ(t.most(kOwn), 64u);
    CHECK_EQ(t.most(ListRole::Tree), 0u);
  }
  std::printf("a first position, a chain up to a position, experts handed to the host\n");
}

// A copy that holds a shorter head has each list that computes rows in every form of its head, a deterministic one in none.
void test_short_head() {
  const std::vector<ListGroup> groups{
      {.form = kOwn, .rows = rows_from(1, 8), .far = true, .start_upto = 8},
      {.form = kRows, .of = Of::Any, .rows = {2, 4, 8, 16, 32}, .run = 8, .by_request = true, .start_upto = 8},
      {.form = kTree, .role = ListRole::Tree, .of = Of::Any, .rows = {8, 32}, .run = 16},
      {.form = kPlaces, .of = Of::Places, .rows = {8, 16, 32, 64},
       .places = {.share = 4, .sets = 4, .kept_sets = 32}},
      {.form = kKeepTree, .role = ListRole::Keep, .of = Of::Any, .after = [](const ListRow&, uint8_t f) { return f == kTree; }},
      {.form = kBest, .role = ListRole::Best, .of = Of::Any}};
  for (uint32_t n = 1; n <= 16; ++n)
    for (const bool several : {false, true})
      for (const bool deterministic : {false, true}) {
        const model::ShortHead head{.several = several, .source = {}};
        const ListTable whole = list_table(groups, {.requests = n, .trees = true, .deterministic = deterministic, .far = 1000}),
                        t = list_table(groups, {.requests = n, .trees = true, .deterministic = deterministic, .far = 1000, .short_head = &head});
        CHECK(model::one_head(whole.rows, deterministic) && std::ranges::all_of(whole.rows, &ListRow::logits));
        CHECK(model::one_head(t.rows, deterministic, several));
        CHECK_EQ(std::ranges::contains(t.rows, false, &ListRow::logits), !deterministic);
        // but for those forms the tables are the same, in the same order
        size_t i = 0;
        for (const ListRow& r : t.rows) {
          if (!r.logits || r.both) continue;
          CHECK(i < whole.rows.size() && r.role == whole.rows[i].role && r.rows == whole.rows[i].rows && r.most == whole.rows[i].most);
          ++i;
        }
        CHECK_EQ(i, whole.rows.size());
        for (const ListRow& r : t.rows) CHECK(!r.both || (r.logits && !r.at_start && r.most != 0));
      }
  std::printf("a shorter head: its ids in every list, beside the rows of logits where some requests read theirs\n");
}
}  // namespace

int main() {
  test_for();
  test_positions();
  test_short_head();
  test_any();
  test_beside();
  test_settled_trees();
  test_places();
  std::printf("andermatt lists_test: ok\n");
}
