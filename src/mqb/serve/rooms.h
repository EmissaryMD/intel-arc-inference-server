#pragma once
// What a card's share of a copy takes, before anything is allocated: a model states its rooms, their bytes and how often each
// stands (once, for each request, for each chunk of a prompt that is under way), and the sum is made here, for every number of
// cards, requests and pages. The pool with its page tables and the rows a drafter reads are every model's alike. Host arithmetic.
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/model_family.h"
#include "mqb/blocks/gpu_state.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/mnemosyne/pool_rows.h"
#include "mqb/prefill/cut.h"
#include "mqb/speculation/tapped_rows.h"

namespace mqb::serve {

class Rooms {
 public:
  using Memory = model::FamilyCard::Memory;
  using Group = blocks::gpu_state::Group;

  Rooms(const model::Settings& settings, uint32_t cards, uint32_t requests, uint32_t max_len, uint32_t pages)
      : requests_(requests), max_len_(max_len), pages_(pages), lanes_(prefill::lanes_of(settings, cards)) {}

  Rooms& weights(size_t bytes) { return m_.weights += bytes, *this; }
  // The pool's pages and each request's table of them. `beside`: the bytes a position that a drafter keeps on them.
  Rooms& pool(const std::vector<mnemosyne::PoolLayers>& layers, size_t beside = 0) {
    m_.kv += pages_ * (mnemosyne::PoolRows(mnemosyne::kKvPage, layers).bytes() + mnemosyne::kKvPage * beside);
    m_.kv += size_t(requests_) * mnemosyne::kv_pages(max_len_) * sizeof(uint32_t);
    return *this;
  }
  // A struct of bytes by name (gpu_state.h, buffers.h), each in the group it says of itself, a step's scratch with the state; or
  // all of them in one group; or bytes.
  template <class S>
  Rooms& once(const S& sizes) { return add(sizes, 1); }
  template <class S>
  Rooms& each_request(const S& sizes) { return add(sizes, requests_); }
  template <class S>
  Rooms& once(Group g, const S& sizes) { return add(g, sizes, 1); }
  template <class S>
  Rooms& each_request(Group g, const S& sizes) { return add(g, sizes, requests_); }
  template <class S>
  Rooms& each_lane(Group g, const S& sizes) { return add(g, sizes, lanes_); }
  // The rows a drafter reads behind a step's rows and a prompt's.
  Rooms& taps(const speculation::TappedSteps::Facts& steps, const speculation::TappedPrompts::Facts& prompts) {
    return once(Group::Scratch, speculation::TappedSteps::bytes(steps) + speculation::TappedPrompts::bytes(prompts));
  }

  Memory memory() const { return m_; }

 private:
  size_t& of(Group g) { return g == Group::Kv ? m_.kv : g == Group::State ? m_.state : m_.scratch; }
  template <class S>
  Rooms& add(const S& sizes, size_t times) {
    m_.kv += times * blocks::gpu_state::bytes(sizes, Group::Kv);
    m_.state += times * (blocks::gpu_state::bytes(sizes, Group::State) + blocks::gpu_state::bytes(sizes, Group::Scratch));
    return *this;
  }
  template <class S>
  Rooms& add(Group g, const S& sizes, size_t times) {
    if constexpr (std::integral<S>) of(g) += times * sizes;
    else of(g) += times * blocks::gpu_state::bytes(sizes);
    return *this;
  }

  size_t requests_, max_len_, pages_, lanes_;
  Memory m_;
};

}  // namespace mqb::serve
