#pragma once
// The order in which a step's list is recorded, once for every model: the ids' embeddings, the layers in turn, the last norm with
// the head and each row's best id, and behind them what a drafting layer keeps of the rows. A model gives the launches of each
// part; a launch it holds back or folds into the next part's stays its own.
#include <cstdint>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/launches.h"

namespace mqb::engine {

struct NoDrafting {
  void operator()() const {}
};
// `layers`: how many times `layer(i)` is called. `name(i)`: the layer the i-th one is in a profile (l0::CmdList::layer).
template <class Embed, class Layer, class Head, class Drafting, class Name>
void walk_step(l0::CmdList& list, uint32_t layers, Embed&& embed, Layer&& layer, Head&& head, Drafting&& drafting, Name&& name) {
  std::forward<Embed>(embed)();
  for (uint32_t i = 0; i < layers; ++i) {
    list.layer(name(i));
    layer(i);
  }
  list.layer(l0::Launches::kNone);
  std::forward<Head>(head)();
  std::forward<Drafting>(drafting)();
}
template <class Embed, class Layer, class Head, class Drafting = NoDrafting>
void walk_step(l0::CmdList& list, uint32_t layers, Embed&& embed, Layer&& layer, Head&& head, Drafting&& drafting = {}) {
  walk_step(list, layers, std::forward<Embed>(embed), std::forward<Layer>(layer), std::forward<Head>(head), std::forward<Drafting>(drafting),
            [](uint32_t i) { return i; });
}

}  // namespace mqb::engine
