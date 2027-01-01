// Where a K/V pool's rows lie (mqb/mnemosyne/pool_rows.h), each form a model has: one allocation for all layers with a layer's
// rows together or a kind's, and an allocation a tensor; rows that stand for several positions; layers another card holds.
#include "mqb/mnemosyne/pool_rows.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "check.h"

namespace {
using namespace mqb::mnemosyne;
using Holds = PoolTensor::Holds;

uint8_t* address(uint32_t i) { return reinterpret_cast<uint8_t*>(uintptr_t(i + 1) << 32); }   // never read

constexpr uint32_t kRows = 2 * kKvPage, kPage = kKvPage;

// A layer's K and V in one allocation, a key for four positions in another; the head's rows lie on another card.
void by_layer() {
  const std::vector<PoolTensor> tensors{{.is = RowOf::K, .row_bytes = 8}, {.is = RowOf::V, .row_bytes = 16},
                                        {.is = RowOf::Keys, .row_bytes = 6, .positions = 4, .holds = Holds::Whole}};
  const PoolRows rows(kRows, {{.layers = 3, .tensors = tensors}, {.layers = 1, .tensors = tensors, .here = false, .behind = true}},
                      {{.of = 0, .holds = {RowOf::K, RowOf::V}}, {.of = 0, .holds = {RowOf::Keys}}, {.of = 1, .holds = {RowOf::K, RowOf::V}},
                       {.of = 1, .holds = {RowOf::Keys}}});
  const std::array<void*, 4> at{address(0), address(1), nullptr, nullptr};
  CHECK_EQ(rows.bytes(0), size_t(3) * kRows * 24);
  CHECK_EQ(rows.bytes(1), size_t(3) * kRows / 4 * 6);
  CHECK(rows.bytes(2) == 0 && rows.bytes(3) == 0);
  CHECK_EQ(rows.bytes(), rows.bytes(0) + rows.bytes(1));
  const PoolRows::Layer l = rows.layer(at, 0, 2, 12);
  CHECK(l[RowOf::K] == address(0) + size_t(2) * kRows * 24 + 12 * 8);
  CHECK(l[RowOf::V] == address(0) + size_t(2) * kRows * 24 + size_t(kRows) * 8 + 12 * 16);
  CHECK(l[RowOf::Keys] == address(1) + size_t(2) * kRows / 4 * 6 + 3 * 6);
  CHECK(l[RowOf::KScales] == nullptr && rows.layer(at, 1, 0)[RowOf::K] == nullptr);
  // the image: K and V of a layer, layer after layer, the keys, then the other card's, which keep their places
  const auto image = rows.tensors(at);
  CHECK_EQ(image.size(), size_t(3 * 2 + 3 + 2 + 1));
  CHECK(image[3].base == address(0) + size_t(kRows) * 24 + size_t(kRows) * 8 && image[3].row_bytes == 16);
  CHECK(image[6].positions == 4 && image[6].holds == Holds::Whole && !image[6].behind);
  CHECK(image[9].base == nullptr && image[9].behind && image[9].row_bytes == 8);
  // a page: a layer's parts together, nothing of the other card's
  const auto page = rows.page(at);
  CHECK(page.size() == 9 && page[2].page_bytes == size_t(kPage) / 4 * 6 && page[3].va == address(0) + size_t(kRows) * 24);
  CHECK(rows.page_bytes() == (std::vector<size_t>{kPage * 8, kPage * 16, kPage / 4 * 6, kPage * 8, kPage * 16, kPage / 4 * 6, kPage * 8,
                                                  kPage * 16, kPage / 4 * 6}));
}

// Every layer's K, then their scales; a form without scales has none anywhere.
void by_kind() {
  for (const size_t scale : {size_t(0), size_t(2)}) {
    const PoolRows rows(kRows, {{.layers = 4, .tensors = {{.is = RowOf::K, .row_bytes = 8}, {.is = RowOf::KScales, .row_bytes = scale}}}},
                        {{.holds = {RowOf::K, RowOf::KScales}, .by_layer = false}});
    const std::array<void*, 1> at{address(0)};
    CHECK_EQ(rows.bytes(0), size_t(4) * kRows * (8 + scale));
    const PoolRows::Layer l = rows.layer(at, 0, 3);
    CHECK(l[RowOf::K] == address(0) + size_t(3) * kRows * 8);
    CHECK(l[RowOf::KScales] == (scale ? address(0) + size_t(4) * kRows * 8 + size_t(3) * kRows * 2 : nullptr));
    CHECK_EQ(rows.tensors(at).size(), size_t(scale ? 8 : 4));
    CHECK_EQ(rows.page(at).size(), size_t(scale ? 8 : 4));
  }
}

// An allocation a tensor, numbered layer by layer; a layer on another card has its numbers and no bytes.
void alone() {
  const std::vector<PoolTensor> tensors{{.is = RowOf::K, .row_bytes = 8}, {.is = RowOf::KScales}, {.is = RowOf::Keys, .row_bytes = 4, .turned = 16}};
  const PoolRows rows(kRows, {{.layers = 2, .tensors = tensors}, {.layers = 1, .tensors = tensors, .here = false}});
  CHECK_EQ(rows.memories(), size_t(6));
  CHECK(rows.bytes(0) == size_t(kRows) * 8 && rows.bytes(3) == size_t(kRows) * 4 && rows.bytes(4) == 0);
  std::array<void*, 6> at{};
  for (uint32_t i = 0; i < 4; ++i) at[i] = address(i);
  CHECK(rows.layer(at, 0, 1)[RowOf::K] == address(2) && rows.layer(at, 0, 1)[RowOf::Keys] == address(3));
  const auto image = rows.tensors(at);
  CHECK(image.size() == 6 && image[1].turned == 16 && image[2].base == address(2) && image[4].base == nullptr);
}
}  // namespace

int main() {
  by_layer();
  by_kind();
  alone();
  std::puts("pool_rows_test: ok");
  return 0;
}
