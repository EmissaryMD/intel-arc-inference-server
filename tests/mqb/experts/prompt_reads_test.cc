// Which chunks of a prompt call copy the experts their card misses ahead of their layers (src/mqb/experts/prompt_reads.h):
// one chunk in flight and two to eight, one card to four, rows below, at and past the settings' bound; every shared copy
// begun by one chunk and let go by one; and which requests' prompts go on. Host arithmetic.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include "check.h"
#include "mqb/experts/prompt_reads.h"

namespace {
using namespace mqb;
using experts::PromptRead;

constexpr experts::Settings settings(uint32_t rows, uint32_t chunks, uint32_t pieces) {
  return {.lend = {}, .ahead = 2, .host = {}, .copy_from_rows = rows, .copy_from_chunks = chunks, .pieces_from_rows = pieces,
          .copy_piece_mb = 24};
}

// Walks of the chunks' rows.
prefill::Plan plan_of(uint32_t cards, uint32_t lanes, const std::vector<std::vector<uint32_t>>& walks, bool split = false) {
  prefill::Plan p;
  p.cards = cards, p.lanes = lanes;
  for (const std::vector<uint32_t>& w : walks) {
    p.walks.push_back({.chunk0 = uint32_t(p.chunks.size()), .chunks = uint32_t(w.size())});
    for (uint32_t i = 0; i < w.size(); ++i) {
      prefill::Chunk c;
      c.walk = uint32_t(p.walks.size() - 1), c.index = i, c.lane = i % lanes, c.of = uint32_t(w.size()), c.rows = w[i];
      c.split = fiber::UbersMeerFiber::whole(cards, w[i]);
      if (split) c.split = {cards, fiber::UbersMeerFiber::Rule{.min_rows = 1, .step = 1}, w[i]};
      p.chunks.push_back(std::move(c));
    }
  }
  return p;
}

void one_in_flight() {
  const experts::Settings s = settings(1280, 2, 8192);
  const prefill::Plan p = plan_of(1, 1, {{2048, 1279, 1280}, {64}});
  const auto ahead = [&](uint32_t c) { return experts::prompt_read(s, p, p.chunks[c]); };
  CHECK(ahead(0) == PromptRead{.ahead = true} && ahead(2) == PromptRead{.ahead = true});   // each by itself
  CHECK(!ahead(1).ahead && !ahead(3).ahead);
  const prefill::Plan narrow = plan_of(1, 1, {{1279, 1279}});
  CHECK(experts::any_read(s, p, p.chunks) && !experts::any_read(s, narrow, narrow.chunks));
  CHECK(!experts::any_read(s, p, std::span(p.chunks).subspan(3)));   // the second walk alone
}

void together() {
  for (const uint32_t cards : {1u, 2u, 3u, 4u})
    for (const uint32_t lanes : {2u, 4u, 8u})
      for (uint32_t chunks = 1; chunks <= lanes + 1; ++chunks)
        for (const uint32_t rows : {64u, 640u, 1279u, 1280u, 2048u, 8192u})
          for (const uint32_t from : {1u, 2u}) {
            const experts::Settings s = settings(1280, from, 8192);
            const prefill::Plan p = plan_of(cards, lanes, {std::vector<uint32_t>(chunks, rows), {rows}});
            const bool want = chunks <= lanes && chunks >= from && chunks * rows >= 1280;
            uint32_t first = 0, last = 0;
            for (uint32_t c = 0; c < chunks; ++c) {
              const PromptRead r = experts::prompt_read(s, p, p.chunks[c]);
              CHECK_EQ(r.ahead, want);
              if (!r.ahead) continue;
              CHECK(r.shared && r.first == (c == 0) && r.last == (c + 1 == chunks));
              CHECK_EQ(r.pieces, cards > 1 && rows >= 8192);
              first += r.first, last += r.last;
            }
            CHECK(first == want && last == want);
            // the next walk, a chunk by itself, is asked by its own rows
            CHECK_EQ(experts::prompt_read(s, p, p.chunks[chunks]).ahead, from == 1 && rows >= 1280);
          }
}

void in_pieces() {
  const auto pieces = [](const experts::Settings& s, uint32_t rows) {
    const prefill::Plan p = plan_of(2, 2, {{rows, 64}});
    return experts::prompt_read(s, p, p.chunks[0]).pieces;
  };
  // where the cards split a chunk's rows the crossings are long, whatever the rows
  const prefill::Plan cut = plan_of(2, 2, {{64, 64}}, true);
  CHECK(cut.chunks[0].split.split() && experts::prompt_read(settings(1, 1, 4096), cut, cut.chunks[0]).pieces);
  CHECK(!pieces(settings(1, 1, 4096), 4095) && pieces(settings(1, 1, 4096), 4096) && pieces(settings(1, 1, 1), 1));
}

void prompts_open() {
  experts::PromptsOpen open;
  const std::vector<uint32_t> ids(100, 7);
  CHECK(!open.any());
  for (uint32_t request = 0; request < 16; ++request) {   // the prompt's middle, then its end stopped short, then its end
    prefill::Run run{.request = request, .ids = ids};
    const auto read = [&](bool last, uint32_t rows) {
      run.last = last;
      open.read({&run, 1}, {&rows, 1});
      return open.any();
    };
    CHECK(read(false, 100) && read(true, 64) && !read(true, 100));
    CHECK(read(false, 100));
    open.left(request);
    CHECK(!open.any());
  }
  // one that goes on beside one that ends
  const prefill::Run runs[] = {{.request = 3, .ids = ids, .last = true}, {.request = 9, .ids = ids}};
  open.read(runs, std::vector<uint32_t>{100, 100});
  CHECK(open.any());
  open.left(3);
  CHECK(open.any());
  open.left(9);
  CHECK(!open.any());
}
}  // namespace

int main() {
  one_in_flight();
  together();
  in_pieces();
  prompts_open();
  std::printf("experts_prompt_reads_test OK\n");
  return 0;
}
