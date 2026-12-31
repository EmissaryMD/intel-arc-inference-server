// What a chunk's attention over chosen positions is cut into (mqb/blocks/token_attention.h): how many rows choose at once, the
// groups of one request's rows in each of those turns, and which turns take the long slices. Host only.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "check.h"
#include "mqb/blocks/token_attention.h"

namespace {
using mqb::blocks::TokenAttention;
using Rows = std::array<uint32_t, 2>;

// Whole groups of 16 rows, as many as the memory has scores for.
void rows_of_a_turn() {
  constexpr size_t kMem = size_t(64) << 20;
  CHECK_EQ(TokenAttention::turn_rows(kMem, 32768, 128), 128u);
  CHECK_EQ(TokenAttention::turn_rows(kMem, 131072, 128), 128u);
  CHECK_EQ(TokenAttention::turn_rows(kMem, 262144, 128), 64u);
  CHECK_EQ(TokenAttention::turn_rows(kMem, 1048576, 128), 16u);
  CHECK_EQ(TokenAttention::turn_rows(kMem - 4, 262144, 128), 48u);
  CHECK_EQ(TokenAttention::turn_rows(kMem / 8, 1048576, 128), 2u);
}

// A prompt's turn that fills the card with long slices, never a step's rows.
void slices() {
  CHECK(TokenAttention::fills(32, 32768, 16384) && TokenAttention::fills(64, 16384, 16384));
  CHECK(TokenAttention::fills(128, 32768, 65536));   // a slice longer than the row
  CHECK(!TokenAttention::fills(32, 16384, 16384) && !TokenAttention::fills(16, 1048576, 16384));
}

// The turns of three requests' rows, written out: a group ends with its request's rows and with its turn.
void groups() {
  const std::vector<Rows> runs{{0, 20}, {20, 1}, {21, 43}};
  const std::vector<TokenAttention::Turn> t = TokenAttention::turns(runs, 64, 32);
  CHECK_EQ(t.size(), size_t(2));
  CHECK(t[0].row0 == 0 && t[0].rows == 32 && t[1].row0 == 32 && t[1].rows == 32);
  CHECK(t[0].groups == (std::vector<Rows>{{0, 16}, {16, 4}, {20, 1}, {21, 11}}));
  CHECK(t[1].groups == (std::vector<Rows>{{0, 16}, {16, 16}}));
  CHECK(TokenAttention::turns({}, 0, 16).empty());
}

// Every number of requests and rows of a turn: each row of the chunk lies in one group, of one request and one turn.
void covered() {
  for (const uint32_t requests : {1u, 2u, 7u, 16u})
    for (const uint32_t rows : {requests, 100u, 128u, 2048u})
      for (const uint32_t turn : {2u, 16u, 48u, 128u, rows}) {
        std::vector<Rows> runs;
        for (uint32_t q = 0, at = 0; q < requests; ++q) {
          const uint32_t n = q + 1 == requests ? rows - at : std::max(1u, (rows - at) / (requests - q) - (q % 2 ? 0 : (rows > 64 ? 3 : 0)));
          runs.push_back({at, n}), at += n;
        }
        std::vector<uint32_t> seen(rows);
        uint32_t next = 0;
        for (const TokenAttention::Turn& t : TokenAttention::turns(runs, rows, turn)) {
          CHECK(t.row0 == next && t.rows != 0 && t.rows <= turn);
          next += t.rows;
          for (const auto& [row, n] : t.groups) {
            CHECK(n >= 1 && n <= TokenAttention::kGroup && row + n <= t.rows);
            const uint32_t first = t.row0 + row;
            uint32_t of = 0;
            while (first >= runs[of][0] + runs[of][1]) ++of;
            CHECK(first + n <= runs[of][0] + runs[of][1]);
            for (uint32_t r = first; r < first + n; ++r) ++seen[r];
          }
        }
        CHECK_EQ(next, rows);
        CHECK(seen == std::vector<uint32_t>(rows, 1));
      }
}
}  // namespace

int main() {
  rows_of_a_turn();
  slices();
  groups();
  covered();
  std::printf("token_attention_test: turns, groups and slices OK\n");
}
