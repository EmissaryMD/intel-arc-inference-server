#pragma once
// Where the rows of a K/V pool lie on a card, once for every model. A model states what a position leaves in its layers
// (PoolLayers) and which allocations hold it (PoolMemory). From that follow the allocations' bytes, a layer's pointers for the
// prompt and the step, the tensors of a chat's image, and the parts a page has where the pool grows.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mqb/mnemosyne/kv_elastic.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/speculation/chat_pieces.h"

namespace mqb::mnemosyne {

// What a row is to its layer: keys and values and their scales, and the small keys (with theirs) by which a sparse attention
// chooses. A form that keeps one row for both keys and values, or for both their scales, has it as the keys'.
enum class RowOf : uint8_t { K, V, KScales, VScales, Keys, KeyScales };
inline constexpr size_t kRowsOf = 6;

struct PoolTensor {
  using Holds = speculation::CardRows::Holds;
  RowOf is = RowOf::K;
  size_t row_bytes = 0;     // this card's of a row; 0: the rows' form has none
  uint32_t positions = 1;   // a row stands for
  uint32_t turned = 1;      // CardRows::turned
  Holds holds = Holds::Share;
};
// Layers that keep the same rows.
struct PoolLayers {
  uint32_t layers = 0;
  std::vector<PoolTensor> tensors{};
  bool here = true;         // false: another card holds them, and they keep their place in the image
  bool behind = false;      // a drafting layer's, which need the id behind their position (CardRows::behind)
};
// Rows of the layers `of`. As an allocation: what it holds of all of them, a layer's rows together or a kind's. As a part of a
// chat's image: the same rows, a layer after the other.
struct PoolMemory {
  uint32_t of = 0;
  std::vector<RowOf> holds{};
  bool by_layer = true;
};

class PoolRows {
 public:
  using CardRows = speculation::CardRows;
  // A layer's rows. Null: the form has none, or another card holds the layer.
  struct Layer {
    std::array<uint8_t*, kRowsOf> at{};
    uint8_t* operator[](RowOf is) const { return at[size_t(is)]; }
  };

  // `positions`: the rows there is room for. `memories` empty: every tensor of every layer has memory of its own, numbered in their
  // order. `image` empty: the memories' order, or without them the layers'.
  PoolRows() = default;
  PoolRows(uint32_t positions, std::vector<PoolLayers> layers, std::vector<PoolMemory> memories = {}, std::vector<PoolMemory> image = {})
      : positions_(positions), alone_(memories.empty()), layers_(std::move(layers)), memories_(std::move(memories)), image_(std::move(image)) {
    if (image_.empty()) image_ = memories_;
    if (!alone_) return;
    for (uint32_t g = 0; g < layers_.size(); ++g) {
      PoolMemory all{.of = g};
      for (const PoolTensor& t : layers_[g].tensors) all.holds.push_back(t.is);
      for (uint32_t l = 0; l < layers_[g].layers; ++l)
        for (const PoolTensor& t : layers_[g].tensors)
          if (t.row_bytes != 0) memories_.push_back({.of = g, .holds = {t.is}}), layer_of_.push_back(l);
      if (image_.size() == g) image_.push_back(std::move(all));
    }
  }

  uint32_t positions() const { return positions_; }
  const PoolLayers& layers(uint32_t g) const { return layers_.at(g); }
  // A row's bytes (0: the form has none) and those of a layer's rows.
  size_t row_bytes(uint32_t g, RowOf is) const {
    for (const PoolTensor& t : layers_.at(g).tensors)
      if (t.is == is) return t.row_bytes;
    return 0;
  }
  size_t layer_bytes(uint32_t g, RowOf is) const { return all(tensor(g, is)); }

  size_t memories() const { return memories_.size(); }
  // An allocation's bytes on this card.
  size_t bytes(size_t memory) const {
    const PoolMemory& m = memories_.at(memory);
    return layers_[m.of].here ? (alone_ ? 1 : layers_[m.of].layers) * span(m) : 0;
  }
  size_t bytes() const {
    size_t n = 0;
    for (size_t m = 0; m < memories_.size(); ++m) n += bytes(m);
    return n;
  }

  // The rows of layer `l` of the layers `g`, from position `first` on. `at`: the allocations' starts.
  Layer layer(std::span<void* const> at, uint32_t g, uint32_t l, uint32_t first = 0) const {
    Layer out;
    for (const PoolTensor& t : layers_.at(g).tensors)
      if (uint8_t* const base = rows(at, g, l, t).base) out.at[size_t(t.is)] = base + first / t.positions * t.row_bytes;
    return out;
  }
  // The tensors of a chat's image, in its order.
  std::vector<CardRows> tensors(std::span<void* const> at) const {
    std::vector<CardRows> out;
    for (const PoolMemory& part : image_)
      for (uint32_t l = 0; l < layers_[part.of].layers; ++l)
        for (const RowOf is : part.holds)
          if (const PoolTensor& t = tensor(part.of, is); t.row_bytes != 0) out.push_back(rows(at, part.of, l, t));
    return out;
  }
  // The rows of the layers `g`, a layer's together.
  std::vector<CardRows> by_layer(std::span<void* const> at, uint32_t g) const {
    std::vector<CardRows> out;
    for (uint32_t l = 0; l < layers_.at(g).layers; ++l)
      for (const PoolTensor& t : layers_[g].tensors)
        if (t.row_bytes != 0) out.push_back(rows(at, g, l, t));
    return out;
  }
  // The parts of a page on this card, a layer's together: where the first page's lie and a page's bytes of each.
  std::vector<KvSlice> page(std::span<void* const> at) const {
    std::vector<KvSlice> out;
    for (uint32_t g = 0; g < layers_.size(); ++g) {
      if (!layers_[g].here) continue;
      for (uint32_t l = 0; l < layers_[g].layers; ++l)
        for (const PoolTensor& t : layers_[g].tensors)
          if (t.row_bytes != 0) out.push_back({rows(at, g, l, t).base, kKvPage / t.positions * t.row_bytes});
    }
    return out;
  }
  // ... their bytes, before there is memory.
  std::vector<size_t> page_bytes() const {
    std::vector<size_t> out;
    for (const PoolLayers& g : layers_)
      for (uint32_t l = 0; g.here && l < g.layers; ++l)
        for (const PoolTensor& t : g.tensors)
          if (t.row_bytes != 0) out.push_back(kKvPage / t.positions * t.row_bytes);
    return out;
  }

 private:
  const PoolTensor& tensor(uint32_t g, RowOf is) const {
    for (const PoolTensor& t : layers_.at(g).tensors)
      if (t.is == is) return t;
    throw std::logic_error("PoolRows: an allocation or an image names rows its layers have not");
  }
  size_t all(const PoolTensor& t) const { return size_t(positions_ / t.positions) * t.row_bytes; }   // of a layer
  size_t span(const PoolMemory& m) const {
    size_t n = 0;
    for (const RowOf is : m.holds) n += all(tensor(m.of, is));
    return n;
  }
  // The allocation that holds these rows, and where in it they begin.
  std::pair<size_t, size_t> place(uint32_t g, uint32_t l, const PoolTensor& t) const {
    for (size_t i = 0; i < memories_.size(); ++i) {
      const PoolMemory& m = memories_[i];
      if (m.of != g || (alone_ && layer_of_[i] != l)) continue;
      size_t before = 0;
      for (const RowOf is : m.holds) {
        if (is == t.is) return {i, alone_ ? 0 : m.by_layer ? l * span(m) + before : before * layers_[g].layers + l * all(t)};
        before += all(tensor(g, is));
      }
    }
    throw std::logic_error("PoolRows: no allocation holds a layer's rows");
  }
  CardRows rows(std::span<void* const> at, uint32_t g, uint32_t l, const PoolTensor& t) const {
    if (t.row_bytes == 0) return {};
    const PoolLayers& of = layers_[g];
    const auto [memory, offset] = place(g, l, t);
    return {.base = of.here ? static_cast<uint8_t*>(at[memory]) + offset : nullptr, .row_bytes = t.row_bytes, .offset = offset,
            .holds = t.holds, .positions = t.positions, .behind = of.behind, .turned = t.turned};
  }

  uint32_t positions_ = 0;
  bool alone_ = false;
  std::vector<PoolLayers> layers_;
  std::vector<PoolMemory> memories_, image_;
  std::vector<uint32_t> layer_of_;   // with memory of its own, the layer a tensor is of
};

}  // namespace mqb::mnemosyne
