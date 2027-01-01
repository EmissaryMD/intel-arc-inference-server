#pragma once
// The products of a prompt's chunk with int4 weights (mqb/blocks/prompt_product.h) and what they read of a card beside the weights:
// room for a slab of columns unpacked to bf16 or turned to int8, slabs made at the load, the int8 rows. A model asks for the product of
// a kind with a weight; which of these it reads follows from the settings and the chunk's rows.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>

#include "model/settings.h"
#include "mqb/blocks/prompt_product.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/int8.h"
#include "mqb/prefill/int8_sizes.h"
#include "mqb/prefill/kernels.h"

namespace mqb::prefill {

class Int4Products {
 public:
  struct Card {
    blocks::PromptForms forms{};
    Int8State* int8 = nullptr;                   // of a pass that has a kind in int8: the rows, the rotation, the columns' scales
    uint32_t rows = 0;                           // the rows a chunk's buffers hold
    std::function<void*(size_t bytes)> slab{};   // bf16 room for one slab of a weight, asked for where a product unpacks one
    std::function<const void*(const void* weight, bool int8)> made{};   // a weight's slabs made at the load in that form (null: none)
    uint32_t plain_rows = 2048;                  // a longer chunk walks the tiles columns first and unpacks by block stores: the same bits
    uint32_t turned_columns = 0;                 // of a slab in int8; 0: as many whole slabs as the state has room for
  };
  explicit Int4Products(Card card) : c_(std::move(card)) {}
  const blocks::PromptForms& forms() const { return c_.forms; }
  // fp32 rows as wide as the int8 state's, where a product's activation lies for the next one to turn and round; null: none.
  void* f32_rows() const { return c_.int8 ? c_.int8->f32_rows() : nullptr; }

  // The product of `kind` (none: one that no pass has in int8) with `w` over a chunk of `rows` rows, which lie at `bf16` where they
  // are bf16. `w` is int4, or in another form that the binaries for any number of rows read (ProductFacts::any_form). Of one that is
  // multiplied in int8 the state has the columns' scales already (Int8State::scales): a chunk computes none.
  blocks::PromptProduct of(std::optional<model::ProductKind> kind, const blocks::Matrix& w, uint32_t rows, void* bf16,
                           blocks::ProductFacts facts = {}) const;
  // ... ends in SiLU.
  void silu(Context& cx, KernelCache& kc, blocks::PromptProduct& p, uint32_t rows) const;
  void record(Context& cx, KernelCache& kc, blocks::PromptProduct p, uint32_t rows, void* out) const;

  // Every slab of `w` in the form the long chunks of `kind` read, made now and held from then on, and what it takes.
  void keep(l0::Context& ctx, Context& cx, KernelCache& kc, model::ProductKind kind, const blocks::Matrix& w);
  size_t slabs_bytes(model::ProductKind kind, const blocks::Matrix& w) const { return prefill::slabs_bytes(c_.forms.int8(kind), w.K, w.N); }
  size_t kept_bytes() const;

 private:
  struct Kept {
    bool int8;
    l0::Mem slabs;
  };
  uint32_t turned_columns(const blocks::Matrix& w) const { return c_.turned_columns ? c_.turned_columns : c_.int8->slab_columns(w.K, w.N); }
  Card c_;
  std::map<const void*, Kept> kept_;   // by weight
};

// What the products of `kind` with these weights read of a card in int8, their columns' scales computed now, on `cx`; null where the
// pass has the kind in bf16. `f32_rows`: Int8State's.
std::unique_ptr<Int8State> int8_state(l0::Context& ctx, Context& cx, KernelCache& kc, const blocks::PromptForms& forms, model::ProductKind kind,
                                      std::span<const blocks::Matrix> weights, uint32_t rows, bool f32_rows = false);

// Every slab of `w` made now into `to`, for `made`: int8_sizes.h's slabs_bytes, turned to int8 with that state, or bf16 (null);
// `columns` a launch.
void make_slabs(Context& cx, KernelCache& kc, const blocks::Matrix& w, Int8State* int8, void* to, uint32_t columns = kernels::linear::kPfSlabWidth);

}  // namespace mqb::prefill
