#pragma once
// The cards of a copy, made one after the other and loaded together. A model says how a card's part is made and which table it
// loads; every card's planes are allocated and filled in one pass over the checkpoint (load.h), and an error leaves none of them.
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "mqb/loader/load.h"

namespace mqb::loader {

// `make(r)`: card r's part, a unique_ptr to something whose to_load() is its table. `weights` false: the planes alone, for a
// test without the files.
template <class Make>
std::vector<std::invoke_result_t<Make&, uint32_t>> load_cards(std::span<l0::Context* const> ctx, const Options& options, Make&& make,
                                                              bool weights = true) {
  std::vector<std::invoke_result_t<Make&, uint32_t>> made;
  std::vector<Table*> tables;
  for (uint32_t r = 0; r < ctx.size(); ++r) {
    made.push_back(make(r));
    tables.push_back(&made.back()->to_load());
  }
  if (weights) load(tables, ctx, options);
  else for (size_t r = 0; r < ctx.size(); ++r) allocate(*tables[r], *ctx[r]);
  return made;
}

// The parts as the cards the platform drives.
template <class Family, class Part>
std::vector<std::unique_ptr<Family>> as_cards(std::vector<std::unique_ptr<Part>> made) {
  return {std::make_move_iterator(made.begin()), std::make_move_iterator(made.end())};
}

}  // namespace mqb::loader
