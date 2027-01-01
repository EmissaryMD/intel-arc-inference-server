// mqb::andermatt::Reader, host only: a call beside answers fits its time, or reads as few rows as eight tenths of the
// widest call's rate allow, keeps an answer's wait under half a second and lies on the grid; the oldest prompt has every
// second call, a shorter one the call between; a short end is read whole; a prompt's cuts are the same whatever a call
// takes; prompts with nothing beside them end together, and as a burst they start one after the other and are done as
// early.
#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

#include "serve.h"

namespace {

using mqb::andermatt::Reader;
using mqb::andermatt::Reading;
using mqb::andermatt::Writing;

struct Rig {
  fake::Fake f{16};
  mqb::andermatt::Book book{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader reader{book, 0.8};
};

void test_budget() {
  Rig r;
  const std::vector<uint32_t> ids(20000, 1), points{2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432};
  const std::vector<Writing> w{{.request = 5}};
  std::vector<Reading> p{{.request = 0, .ids = ids, .points = points}, {.request = 1, .ids = ids, .points = points}};
  std::vector<uint32_t> pos{0, 0};
  uint32_t of[2] = {0, 0}, calls = 0;
  std::vector<uint32_t> ends;
  while (!p[0].ids.empty()) {
    const Reader::Call c = r.reader.plan(p, pos, w);
    CHECK(c.owed);
    CHECK(c.runs.size() == 1 || c.runs[0].last);   // the rest of a call where a prompt ends is the next one's
    CHECK(r.book.prompt(c.rows, c.deepest) <= Reader::kPauseMs);
    for (size_t k = 0; k < c.runs.size(); ++k) {
      const uint32_t i = c.prompt[k], n = uint32_t(c.runs[k].ids.size()), to = pos[i] + n;
      CHECK(to % 64 == 0 || c.runs[k].last);
      CHECK(n >= 256 || k > 0 || c.runs[k].last || std::ranges::contains(points, to));
      // inside one cut and named, or whole cuts
      const uint32_t from = pos[i] / 2048 * 2048, end = std::min(from + 2048, 20000u);
      if (c.runs[k].cut_end != 0) CHECK(c.runs[k].cut_from == from && c.runs[k].cut_end == end && to <= end);
      else CHECK(pos[i] == from && (to % 2048 == 0 || to == 20000));
      CHECK_EQ(c.runs[k].snaps.empty(), std::min(to, 18432u) / 2048 == pos[i] / 2048);
      of[i] += k == 0;
      pos[i] = to;
      p[i].ids = p[i].ids.subspan(n);
    }
    ++calls;
  }
  CHECK_EQ(of[1], 0u);   // of about one length: one after the other
  std::printf("budget: 20,000 ids beside an answer in %u calls\n", calls);

  const std::vector<uint32_t> tail(100, 1);
  const Reading end[] = {{.request = 0, .ids = tail}};
  const uint32_t at[] = {640};
  const Reader::Call c = r.reader.plan(end, at, w);
  CHECK(c.runs.size() == 1 && c.runs[0].last && c.rows == 100);
}

// Calls that take 150 ms before their first row: one beside answers is longer than its time, as short as it can be to
// read eight tenths of what the best call reads a ms.
void test_least_rate() {
  fake::Fake f{4};
  f.prompts.facts_.call_ms.clear();
  for (const uint32_t rows : {256, 1024, 1536, 2048, 2560, 4096}) f.prompts.facts_.call_ms.push_back({rows, 1, 0, 150 + 0.09 * rows});
  const mqb::andermatt::Book book{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader reader{book, 0.8};
  const std::vector<uint32_t> ids(20000, 1);
  const std::vector<Writing> w{{.request = 1}};
  const Reading p[] = {{.request = 0, .ids = ids}};
  const uint32_t pos[] = {0};
  const Reader::Call c = reader.plan(p, pos, w);
  const auto rate = [&](uint32_t rows) { return rows / book.prompt(rows, rows); };
  CHECK(rate(2560) >= 0.8 * rate(4096) && rate(2048) < 0.8 * rate(4096));
  CHECK_EQ(c.rows, 2560u);
  // what would be left is too little for a call of its own: it goes with these rows
  const std::vector<uint32_t> end(c.rows + 100, 1), more(2 * c.rows, 1);
  const Reading q[] = {{.request = 0, .ids = end}}, two[] = {{.request = 0, .ids = more}};
  CHECK_EQ(reader.plan(q, pos, w).rows, c.rows + 100);
  CHECK_EQ(reader.plan(two, pos, w).rows, c.rows);
  // the same at a cut: its last 100 rows go with those before them
  const std::vector<uint32_t> cut{c.rows + 100};
  const Reading r[] = {{.request = 0, .ids = ids, .points = cut}};
  CHECK_EQ(reader.plan(r, pos, w).rows, c.rows + 100);
  // up to a cut that two calls reach: 1,024 rows take less than those around them, so both take 1,024
  const std::vector<uint32_t> far{2048};
  std::vector<mqb::andermatt::Timed>& ms = f.prompts.facts_.call_ms;
  const std::vector<mqb::andermatt::Timed> plain = ms;
  ms = {{256, 1, 0, 180}, {960, 1, 0, 300}, {1024, 1, 0, 260}, {1088, 1, 0, 340}, {2048, 1, 0, 520}, {4096, 1, 0, 1040}};
  const mqb::andermatt::Book uneven{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader parts{uneven, 0.8};
  const Reading of[] = {{.request = 0, .ids = ids, .points = far}};
  CHECK_EQ(parts.plan(of, pos, w).rows, 1024u);
  ms = plain;
  // 350 ms before the first row: the size that keeps the wait, whatever it is read at
  for (mqb::andermatt::Timed& t : f.prompts.facts_.call_ms) t.ms += 200;
  const mqb::andermatt::Book slow{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader waits{slow, 0.8};
  const Reader::Call least = waits.plan(p, pos, w);
  CHECK_EQ(least.rows, 256u);
  CHECK(slow.prompt(256, 256) <= Reader::kPauseMs);
  std::printf("150 ms before a call's first row: %u rows in %.0f ms beside answers\n", c.rows, book.prompt(c.rows, c.rows));
}

// A prompt pass that names no fewest rows: a call's rest smaller than a step of the grid takes no run of none.
void test_no_least() {
  fake::Fake f{4};
  f.prompts.facts_.least_rows = 0;
  f.prompts.facts_.most_rows = 100;
  f.prompts.facts_.grid = 64;
  const mqb::andermatt::Book book{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader reader{book, 0.8};
  const std::vector<uint32_t> ids(90, 1);
  const std::vector<Reading> p{{.request = 0, .ids = ids, .burst = 1}, {.request = 1, .ids = ids, .burst = 1}};
  for (const uint32_t at : {0u, 70u}) {
    const uint32_t pos[] = {0, at};
    const Reader::Call c = reader.plan(p, pos, {});
    CHECK_EQ(c.runs.size(), size_t(1));
    CHECK_EQ(c.runs[0].ids.size(), size_t(90));
  }
}

struct Times {
  double first, median, last, end, pause = 0;
};
Times chats(uint32_t burst, bool older) {
  fake::Fake f(17);
  f.drafters.facts_.clear();
  fake::Serve s(f, {.copies = false, .plain_share = fake::kShare});
  if (older) s.jobs.push_back({.request = 16, .ids = 6000});
  std::vector<uint32_t> points;
  for (uint32_t p = 2048; p < 17000; p += 2048) points.push_back(p);
  for (uint32_t r = 0; r < 16; ++r)
    s.jobs.push_back({.request = r, .prompt = 17000, .ids = 500, .arrives = older ? 1000.0 : 0.0, .burst = burst,
                      .points = points});
  s.run([] { return false; });
  std::vector<double> first;
  Times t{};
  for (const fake::Job& j : s.jobs) {
    if (j.request == 16) continue;
    CHECK(j.ended);
    first.push_back(j.first_ms / 1000);
    t.end = std::max(t.end, j.end_ms / 1000);
  }
  std::ranges::sort(first);
  t.first = first.front();
  t.median = first[8];
  t.last = first.back();
  if (older) t.pause = s.round.ledger().of[16].pause_ms;
  return t;
}

void test_burst() {
  const Times together = chats(0, false), burst = chats(1, false), older = chats(1, true);
  const auto print = [](const char* what, const Times& t) {
    std::printf("%s: first ids %.1f / %.1f / %.1f s, all done %.1f s\n", what, t.first, t.median, t.last, t.end);
  };
  print("16 prompts of 17,000 ids together", together);
  print("... as a burst", burst);
  print("... as a burst beside an older answer", older);
  CHECK(together.last - together.first < 0.05 * together.last);
  CHECK(burst.first < 0.15 * together.first && burst.median < 0.7 * together.median);
  CHECK(burst.end <= 1.05 * together.end);
  std::printf("the older answer paused %.1f ms at most\n", older.pause);
  CHECK(older.pause <= Reader::kPauseMs + fake::kRoundMs);
}

// A short prompt that comes while a burst of long ones is read starts within two calls, also where the oldest prompt's
// call would take all its rows, and the long ones end no later than its rows and its answer cost.
void test_short() {
  for (const bool reads_on : {false, true}) {
    double end[2] = {0, 0};
    for (const bool with : {false, true}) {
      fake::Fake f(17);
      f.drafters.facts_.clear();
      f.prompts.facts_.reads_on = reads_on;
      fake::Serve s(f, {.copies = false, .plain_share = fake::kShare});
      std::vector<uint32_t> points;
      for (uint32_t p = 2048; p < 17000; p += 2048) points.push_back(p);
      for (uint32_t r = 0; r < 6; ++r)
        s.jobs.push_back({.request = r, .prompt = 17000, .ids = 100, .burst = 1, .points = points});
      if (with) s.jobs.push_back({.request = 6, .prompt = 3000, .ids = 20, .arrives = 100.0, .burst = 2});
      s.run([] { return false; });
      for (uint32_t r = 0; r < 6; ++r) end[with] = std::max(end[with], s.jobs[r].first_ms);
      if (!with) continue;
      const double whole = 20 + 0.09 * (reads_on ? 17000 : f.prompts.facts_.most_rows);
      std::printf("a prompt of 3,000 beside 6 of 17,000 ids%s: first id after %.0f ms, the last long one's after %.0f ms (%.0f "
                  "without it)\n", reads_on ? ", read on" : "", s.jobs[6].first_ms - 100, end[1], end[0]);
      CHECK(s.jobs[6].first_ms - 100 <= 1.5 * whole + whole + 2 * fake::kRoundMs);
      CHECK(end[1] <= 1.15 * end[0]);
    }
  }
}

// Prompts of a length each that come while long ones are read. Of every job: when its prompt started to write.
struct Late {
  uint32_t prompt = 0;
  double arrives = 0;
  uint32_t from = 0;
  bool alone = false;
  double away = -1, back = -1;
};
std::vector<double> late(uint32_t longs, uint32_t ids, const std::vector<Late>& of, bool older) {
  fake::Fake f(uint32_t(longs + of.size() + 1));
  f.drafters.facts_.clear();
  f.prompts.facts_.reads_on = !older;
  fake::Serve s(f, {.copies = false, .plain_share = fake::kShare});
  if (older) s.jobs.push_back({.request = uint32_t(longs + of.size()), .ids = 3000});
  const auto points = [](uint32_t from, uint32_t to) {
    std::vector<uint32_t> of;
    for (uint32_t p = (from / 2048 + 1) * 2048; p < to; p += 2048) of.push_back(p);
    return of;
  };
  for (uint32_t r = 0; r < longs; ++r)
    s.jobs.push_back({.request = r, .prompt = ids, .ids = 60, .burst = 1, .points = points(0, ids)});
  for (uint32_t i = 0; i < of.size(); ++i)
    s.jobs.push_back({.request = longs + i, .prompt = of[i].prompt, .ids = 20, .arrives = of[i].arrives, .burst = 2 + i,
                      .points = points(of[i].from, of[i].prompt), .from = of[i].from, .alone = of[i].alone, .away = of[i].away, .back = of[i].back});
  s.run([] { return false; });   // it holds that the oldest prompt waits for one call at most
  std::vector<double> first;
  for (const fake::Job& j : s.jobs) {
    CHECK(j.ended);
    if (j.request < longs + of.size()) first.push_back(j.first_ms - j.arrives);
  }
  return first;
}

void test_turns() {
  for (const bool older : {false, true}) {
    const char* const beside = older ? " beside an older answer" : "";
    const double plain = std::ranges::max(late(3, 100000, {}, older));
    // one that takes several calls goes before the long ones too, and one that comes behind it and is shorter before it
    const auto two = late(3, 100000, {{20000, 500}, {300, 600}}, older);
    std::printf("20,000 and 300 ids behind 3 of 100,000%s: first ids after %.0f and %.0f ms, the last long one's after %.0f ms "
                "(%.0f without them)\n", beside, two[3], two[4], two[2], plain);
    CHECK(two[3] < 0.3 * plain && two[4] < 2.5 * (20 + 0.09 * 4096));   // the call that runs, the oldest prompt's, its own
    CHECK(two[2] < 1.2 * plain);
    // short ones without an end: the long ones have half the calls, one of 6,000 ids its turn once as many rows have passed it
    std::vector<Late> stream{{6000, 400}};
    for (uint32_t i = 0; i < 300; ++i) stream.push_back({1500, 450.0 + 60 * i});
    const auto all = late(2, 30000, stream, older);
    std::printf("... 300 of 1,500 ids, one each 60 ms, beside 2 of 30,000%s: one of 6,000 after %.0f ms, the last long one's after "
                "%.0f ms\n", beside, all[2], std::max(all[0], all[1]));
    CHECK(all[2] < 0.5 * std::max(all[0], all[1]));
    // most of its ids stand already: what is left of it counts, not its length
    const auto shares = late(3, 30000, {{30000, 300, 29000}, {4000, 300}}, older);
    CHECK(shares[3] < shares[4] && shares[4] < shares[1]);
    // one that reads alone has its turn as the others have
    const auto lone = late(3, 30000, {{2000, 300, 0, true}, {2000, 300}}, older);
    CHECK(lone[3] < lone[0] && lone[4] < lone[1]);
    // one that is paused and comes back reads on, and the others went on meanwhile
    const auto paused = late(3, 100000, {{20000, 300, 0, false, 900, 5000}}, older);
    CHECK(paused[3] > 4700 && paused[3] < 0.5 * plain && paused[2] < 1.2 * plain);
  }
  // a call of one that reads alone holds nobody else
  Rig r;
  const std::vector<uint32_t> ids(20000, 1), few(500, 1);
  const Reading p[] = {{.request = 0, .ids = ids, .burst = 1}, {.request = 1, .ids = few, .burst = 2, .alone = true},
                       {.request = 2, .ids = few, .burst = 3}};
  const uint32_t pos[] = {0, 0, 0};
  const Reader::Call c = r.reader.plan(p, pos, {});
  CHECK(c.runs.size() == 1 && c.prompt[0] == 1 && c.rows == 500);
  const Reader::Call next = r.reader.plan(p, pos, {});
  CHECK_EQ(next.prompt[0], 0u);
}

// A prompt others wait for (Reading::stop): its call ends at that point, beside answers and without, in a burst and alone; the
// next prompt has the rows left of it. Without one nothing changes.
void test_stop() {
  const std::vector<uint32_t> ids(20000, 1), other(19000, 1), points{2048, 3008, 4096, 6144};
  const std::vector<Writing> none, w{{.request = 5}};
  uint32_t filled = 0;
  for (const uint32_t burst : {0u, 1u})
    for (const auto& writing : {none, w})
      for (const uint32_t from : {0u, 2048u, 2944u}) {
        const auto call = [&](uint32_t stop) {
          Rig r;
          const Reading p[] = {{.request = 0, .ids = std::span(ids).subspan(from), .points = points, .stop = stop, .burst = burst},
                               {.request = 1, .ids = other, .burst = burst}};
          const uint32_t pos[] = {from, 0};
          uint32_t at = from, calls = 0;
          Reader::Call c;
          do {   // the calls up to one that reads the first prompt
            c = r.reader.plan(p, pos, writing);
          } while (!std::ranges::contains(c.prompt, 0u) && ++calls < 3);
          const size_t k = size_t(std::ranges::find(c.prompt, 0u) - c.prompt.begin());
          at += uint32_t(c.runs[k].ids.size());
          CHECK(!c.runs[k].last);
          return std::array<size_t, 3>{at, c.runs.size(), k};
        };
        const auto [at, runs, k] = call(3008);
        CHECK(at <= 3008 && at > from);
        if (writing.empty() && burst == 1 && k == 0) {
          CHECK(at == 3008 && runs == 2);
          ++filled;
        }
        CHECK(call(UINT32_MAX) == call(20000));
      }
  CHECK(filled > 0);
  std::printf("a prompt that others wait for ends its call where they go on\n");
}

}  // namespace

int main() {
  test_budget();
  test_least_rate();
  test_no_least();
  test_burst();
  test_short();
  test_turns();
  test_stop();
  std::printf("andermatt reader_test: ok\n");
}
