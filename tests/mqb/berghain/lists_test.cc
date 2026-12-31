// mqb::berghain::list_table, host only: out of a made-up model's groups, for 1 to 16 requests, a step of any number of
// requests that brings any rows its groups are built for has a list; no list is one the copy cannot fill past the next
// smaller one; a list that runs once a request is made for a card's requests and once more for a step of more; deals hold
// their rows; what keeps rows is there where the rows are; a deterministic copy has none but exact lists; and no list that computes
// rows, nor one that follows it, is wider than what stands beside the model takes.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <span>
#include <vector>

#include "check.h"
#include "model/one_head.h"
#include "mqb/berghain/lists.h"

namespace {
using model::ListRole;
using model::ListRow;
using mqb::berghain::list_table;
using mqb::berghain::ListGroup;
using mqb::berghain::ListsAsk;
using mqb::berghain::ListTable;
using mqb::berghain::rows_from;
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
          {.form = kBest, .role = ListRole::Best, .of = Of::Any, .readable = [](uint32_t rows) { return rows != 2; }}};
      const ListTable t = list_table(groups, {.requests = n, .a_card = 8, .draft_most = 5, .deterministic = deterministic, .far = 1000});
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
           .places = {.share = 4, .wide = 8, .narrow = {1, 2}, .sets = 4, .kept_sets = 32,
                      .built = [](uint32_t, std::span<const uint8_t>) { return true; }}}};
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
       .places = {.share = 4, .sets = 4, .kept_sets = 32, .built = [](uint32_t, std::span<const uint8_t>) { return true; }}},
      {.form = kKeepTree, .role = ListRole::Keep, .of = Of::Any, .rows = {32},
       .after = [](const ListRow& r, uint8_t) { return r.role == ListRole::Tree && r.rows == 32; }},
      {.form = kBest, .role = ListRole::Best, .of = Of::Any}};
  for (uint32_t n = 1; n <= 16; ++n)
    for (const uint32_t most : {8u, 16u, 32u, UINT32_MAX}) {
      const ListTable t = list_table(groups, {.requests = n, .a_card = 8, .step_rows = most});
      for (const ListRow& r : t.rows) CHECK(r.rows <= most);
      CHECK_EQ(t.has(kKeepTree), most >= 32);
      if (n > 1 && n <= most) CHECK(list(t, kRows, std::min(most, 32u), n));   // all of them step at once
    }
  std::printf("beside what takes 8, 16 or 32 rows of a step: no wider list\n");
}

// A copy that holds a shorter head has each list that computes rows in every form of its head, a deterministic one in none.
void test_short_head() {
  const std::vector<ListGroup> groups{
      {.form = kOwn, .rows = rows_from(1, 8), .far = true, .start_upto = 8},
      {.form = kRows, .of = Of::Any, .rows = {2, 4, 8, 16, 32}, .run = 8, .by_request = true, .start_upto = 8},
      {.form = kTree, .role = ListRole::Tree, .of = Of::Any, .rows = {8, 32}, .run = 16},
      {.form = kPlaces, .of = Of::Places, .rows = {8, 16, 32, 64},
       .places = {.share = 4, .sets = 4, .kept_sets = 32, .built = [](uint32_t, std::span<const uint8_t>) { return true; }}},
      {.form = kKeepTree, .role = ListRole::Keep, .of = Of::Any, .after = [](const ListRow&, uint8_t f) { return f == kTree; }},
      {.form = kBest, .role = ListRole::Best, .of = Of::Any}};
  for (uint32_t n = 1; n <= 16; ++n)
    for (const bool several : {false, true})
      for (const bool deterministic : {false, true}) {
        const model::ShortHead head{.several = several, .source = {}};
        const ListTable whole = list_table(groups, {.requests = n, .deterministic = deterministic, .far = 1000}),
                        t = list_table(groups, {.requests = n, .deterministic = deterministic, .far = 1000, .short_head = &head});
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
  test_short_head();
  test_any();
  test_beside();
  test_places();
  std::printf("berghain lists_test: ok\n");
}
