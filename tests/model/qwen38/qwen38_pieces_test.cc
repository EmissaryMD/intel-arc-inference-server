// What a save and a restore of one block of 2,048 positions cost the copier on Qwen3.8 with two cards: the commands
// its lists are given for the K/V tensors (model/qwen38/buffer_sizes.h kv_rows), at a K/V pool of 278 pages a card (18.66 GB of K/V,
// 9.3 GB a tensor, so that over half of the layers lie past the strided copy's reach). A layer's rows take one
// strided copy below the reach and a plain copy plus a strided one through the slices past it, never one a row;
// one card takes one plain copy a layer. And where each tensor of a chat's image lies, with and without scales and the
// MTP head. Host only: the lists count, nothing is copied.
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "check.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace {

struct Counts {
  size_t plain = 0, strided = 0, waits = 0;
};
struct CountList final : mqb::mnemosyne::CopyList {
  Counts& n;
  explicit CountList(Counts& counts) : n(counts) {}
  void copy(void*, const void*, size_t) override { ++n.plain; }
  void copy_rows(void*, size_t, const void*, size_t, size_t, size_t) override { ++n.strided; }
  void zero(void*, size_t) override {}
  bool done() override { return true; }
  void wait() override { ++n.waits; }
  uint8_t* slices() override { return reinterpret_cast<uint8_t*>(uintptr_t(1) << 40); }
  size_t slice_bytes() override { return size_t(8) << 20; }
};

Counts block(uint32_t cards, bool load) {
  constexpr uint32_t kPages = 278;
  const model::ModelDesc& one = model::qwen38();
  const model::ModelDesc& d = cards == 1 ? one : model::tp_card_desc(one);
  const auto lay = model::q38::kv_rows(kPages * mqb::mnemosyne::kKvPage, {model::q38::kv_layers(d, d.fa_layers, mqb::mnemosyne::KvCache::Bf16)});
  // the pool's last page: every layer's rows there lie furthest into the allocation
  const std::vector<uint32_t> pages{kPages - 1};
  std::vector<mqb::mnemosyne::CopyPiece> pieces;
  for (uint32_t r = 0; r < cards; ++r) {   // addresses only: the lists count
    const std::array at{reinterpret_cast<void*>(uintptr_t(1 + 4 * r) << 36), reinterpret_cast<void*>(uintptr_t(3 + 4 * r) << 36)};
    mqb::speculation::kv_pieces({r, cards}, lay.tensors(at), 0, mqb::mnemosyne::kKvPage, pages, load, pieces);
  }
  Counts n;
  mqb::mnemosyne::MQBCopier copier(cards, 1, [&](uint32_t, mqb::mnemosyne::MQBCopier::Kind) {
    return std::unique_ptr<mqb::mnemosyne::CopyList>(std::make_unique<CountList>(n));
  }, [](size_t bytes) { return std::shared_ptr<uint8_t>(new uint8_t[bytes], std::default_delete<uint8_t[]>()); });
  constexpr size_t kImage = size_t(256) << 20;   // the block's image is one part of the ring
  copier.sizes({.buffer = kImage, .part = kImage, .hits = kImage, .saves = kImage, .threads = 2});
  copier.save_beside(true);
  copier.restore_beside(true);
  const std::unique_ptr<uint8_t[]> host(new uint8_t[kImage]());
  if (load) copier.restore(0, pieces, host.get());
  else copier.save(0, /*state=*/false, pieces, host.get());
  copier.restore_wait(0);
  copier.save_wait();
  CHECK_EQ(n.waits, size_t(0));   // nothing stops the caller
  return n;
}

// The image's order: K's rows of every layer, the head's, the scales the same way, then V's; each allocation the
// layers' rows, then their scales.
void tensors(mqb::mnemosyne::KvCache form, bool with_head) {
  using mqb::speculation::CardRows;
  using mqb::mnemosyne::RowOf;
  namespace q38 = model::q38;
  constexpr uint32_t kRows = 4 * mqb::mnemosyne::kKvPage;
  const model::ModelDesc& d = model::qwen38();
  std::vector<mqb::mnemosyne::PoolLayers> groups{q38::kv_layers(d, d.fa_layers, form)};
  if (with_head) groups.push_back(q38::kv_layers(d, 1, form, true));
  const mqb::mnemosyne::PoolRows lay = q38::kv_rows(kRows, groups);
  std::array<void*, 4> at;   // addresses only: K, V, the head's
  for (uint32_t i = 0; i < 4; ++i) at[i] = reinterpret_cast<void*>(uintptr_t(i + 1) << 36);
  const std::vector<CardRows> got = lay.tensors(at);
  const bool int8 = form == mqb::mnemosyne::KvCache::Int8;
  const size_t row = size_t(d.fa_kv_heads) * 256 * (int8 ? 1 : 2), scale = int8 ? size_t(d.fa_kv_heads) * 2 : 0;
  size_t i = 0;
  for (const bool values : {false, true})
    for (const bool scales : {false, true})
      for (uint32_t g = 0; g < groups.size(); ++g) {
        if (scales && !int8) continue;
        for (uint32_t l = 0; l < groups[g].layers; ++l) {
          const CardRows& t = got.at(i++);
          const size_t offset = (scales ? groups[g].layers * row + l * scale : l * row) * kRows;
          CHECK(t.offset == offset && t.base == static_cast<uint8_t*>(at[2 * g + values]) + offset);
          CHECK_EQ(t.row_bytes, scales ? scale : row);
          CHECK(t.behind == (g == 1) && t.holds == (g == 1 ? CardRows::Holds::Whole : CardRows::Holds::Share));
          const RowOf is = values ? (scales ? RowOf::VScales : RowOf::V) : scales ? RowOf::KScales : RowOf::K;
          CHECK(lay.layer(at, g, l, 100)[is] == t.base + 100 * t.row_bytes);
        }
      }
  CHECK_EQ(i, got.size());
  CHECK_EQ(lay.bytes(0), size_t(d.fa_layers) * kRows * (row + scale));
}

}  // namespace

int main() {
  for (const mqb::mnemosyne::KvCache form : {mqb::mnemosyne::KvCache::Bf16, mqb::mnemosyne::KvCache::Int8})
    for (const bool head : {false, true}) tensors(form, head);
  const uint32_t layers = model::qwen38().fa_layers;
  for (const bool load : {false, true}) {
    const Counts one = block(1, load), two = block(2, load);
    // one card: a layer's rows are one run of bytes, K and V
    CHECK_EQ(one.plain, size_t(2) * layers);
    CHECK_EQ(one.strided, size_t(0));
    // two cards: each card's half rows of a layer are one strided copy, K and V, on both cards; the layers past the
    // reach add one plain copy between the card and its slices (2,048 rows of 1,024 bytes are one slice)
    CHECK_EQ(two.strided, size_t(2) * 2 * layers);
    CHECK(two.plain > 0 && two.plain < size_t(2) * 2 * layers);
    std::printf("qwen38 pieces: a block of 2,048 positions %s host memory: one card %zu copies, two cards %zu strided "
                "and %zu plain (%zu a card)\n",
                load ? "from" : "to", one.plain, two.strided, two.plain, (two.strided + two.plain) / 2);
  }
  std::printf("qwen38_pieces_test: ok\n");
  return 0;
}
