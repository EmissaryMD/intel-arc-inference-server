// What a prompt's chunks read from the host (src/mqb/prefill/inputs.h) on the Level Zero driver that is not there, for calls
// of one to sixteen requests, one to four chunks in flight, chunks joined and apart: every chunk's ids are its parts'; the
// rows of files it holds, and no others, stand at the rows they replace, in bf16 and in fp32; the memory of a chunk is not
// taken again while the chunks in flight behind it still read theirs; and files_over() copies a range of a chunk's rows.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/null_kernels.h"
#include "l0/ze_null.h"
#include "mqb/prefill/inputs.h"

namespace {
using namespace mqb;
constexpr uint32_t kWidth = 3, kChunkRows = 32;

uint32_t id_of(uint32_t request, uint32_t pos) { return request * 1000 + pos; }
// Value `k` of the row at `pos` of request `request`, as bf16 bits.
uint16_t value_of(uint32_t request, uint32_t pos, uint32_t k) { return uint16_t(0x3f80 + request * 64 + pos * kWidth + k); }

// The files of a request: rows [5, 12) and [20, 50) of an odd one, none of an even one.
std::shared_ptr<const media_tower::Placed> files_of(uint32_t request) {
  if (request % 2 == 0) return nullptr;
  auto placed = std::make_shared<media_tower::Placed>();
  for (const auto& [from, end] : {std::pair{5u, 12u}, std::pair{20u, 50u}}) {
    std::vector<uint16_t> rows;
    for (uint32_t pos = from; pos < end; ++pos)
      for (uint32_t k = 0; k < kWidth; ++k) rows.push_back(value_of(request, pos, k));
    placed->files.push_back({from, {.bf16 = std::make_shared<const std::vector<uint16_t>>(std::move(rows))}});
  }
  return placed;
}
bool in_file(uint32_t request, uint32_t pos) { return request % 2 == 1 && ((pos >= 5 && pos < 12) || (pos >= 20 && pos < 50)); }

// The rows of a chunk with its files over them, as its first unit leaves them: 0 where the embedding's stand.
struct ToHost {
  void copy(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
};
template <class T>
void rows_are(const prefill::Chunk& c, uint32_t lo, uint32_t hi) {
  std::vector<T> x(size_t(c.rows) * kWidth, T(0));
  ToHost list;
  prefill::files_over(list, c, x.data(), kWidth * sizeof(T), lo, hi);
  for (const prefill::Part& p : c.parts)
    for (uint32_t i = 0; i < p.rows; ++i)
      for (uint32_t k = 0; k < kWidth; ++k) {
        const uint32_t row = p.row0 + i;
        const bool there = in_file(p.request, p.pos + i) && row >= lo && row < hi;
        const uint32_t bits = there ? value_of(p.request, p.pos + i, k) : 0;
        const T want = sizeof(T) == 2 ? T(bits) : T(bits << 16);
        CHECK(x.at(size_t(row) * kWidth + k) == want);
      }
}

template <class T>
void call(l0::Context& ctx, uint32_t requests, uint32_t lanes, bool joined) {
  std::vector<std::shared_ptr<const media_tower::Placed>> placed;
  std::vector<std::vector<uint32_t>> ids;
  std::vector<prefill::Run> runs;
  std::vector<prefill::RunAt> at;
  for (uint32_t r = 0; r < requests; ++r) {
    placed.push_back(files_of(r));
    std::vector<uint32_t>& own = ids.emplace_back();
    const uint32_t from = r % 3 * 7;   // a prompt that goes on
    for (uint32_t pos = from; pos < from + 40 + r; ++pos) own.push_back(id_of(r, pos));
    at.push_back({.request = r, .pos = from, .n = uint32_t(own.size()), .reach = from + uint32_t(own.size()), .last = true});
  }
  for (uint32_t r = 0; r < requests; ++r) runs.push_back({.request = r, .ids = ids[r], .last = true});
  prefill::Cut cut;
  cut.rows = {{0, kChunkRows}}, cut.lanes = lanes, cut.multiple = 8, cut.runs = requests, cut.joined = joined, cut.grid = 8;
  prefill::Plan plan = prefill::plan({.runs = at, .cards = 1, .room = {.rows = kChunkRows, .requests = requests}, .max_len = 1024},
                                     cut,
                                   [](uint32_t rows, uint32_t) { return fiber::UbersMeerFiber::whole(1, rows); });
  prefill::Inputs inputs(ctx, lanes, kWidth, sizeof(T));
  for (uint32_t round = 0; round < 2; ++round) {   // the memory of a call before is taken again
    inputs.begin(plan, runs);
    uint32_t files = 0;
    for (uint32_t c = 0; c < plan.chunks.size(); ++c) {
      prefill::Chunk& chunk = plan.chunks[c];
      inputs.chunk(chunk, c, [&](uint32_t request) { return placed.at(request).get(); });
      files += uint32_t(chunk.files.size());
      for (const prefill::Part& p : chunk.parts)
        for (uint32_t i = 0; i < p.rows; ++i) CHECK_EQ(chunk.ids[p.row0 + i], id_of(p.request, p.pos + i));
      // this one and those still in flight
      for (uint32_t b = c - std::min(c, 2 * lanes - 1); b <= c; ++b) rows_are<T>(plan.chunks[b], 0, UINT32_MAX);
      rows_are<T>(chunk, chunk.rows / 3, chunk.rows / 2);
    }
    CHECK_EQ(files != 0, requests > 1);
  }
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(1);
  ze_null::whole(true);
  ze_null::make_binaries();
  l0::Context ctx(0);
  for (uint32_t requests = 1; requests <= 16; ++requests)
    for (const uint32_t lanes : {1u, 2u, 4u})
      for (const bool joined : {false, true}) {
        call<uint16_t>(ctx, requests, lanes, joined);
        call<uint32_t>(ctx, requests, lanes, joined);
      }
  std::printf("prompt_inputs_test OK\n");
  return 0;
}
