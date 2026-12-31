#pragma once
// The tensors on a K/V pool's pages, a row a position each, in card memory of their own or as address ranges that segments
// of another part's memory are mapped into while the pool borrows them (ElasticKv). One form for the models whose pool is
// a list of such tensors.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/virtual_memory.h"
#include "mqb/mnemosyne/kv_elastic.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/speculation/chat_pieces.h"

namespace mqb::mnemosyne {

class GrowingPool {
 public:
  // `pages` from the start; `segments` of `seg` pages each that it may borrow (0: it does not grow). `beside`: the bytes a
  // position that a drafter keeps on the model's pages (CopyAsk::Taps::row_bytes), this card's share; 0: none.
  GrowingPool(l0::Context& ctx, uint32_t pages, uint32_t seg, uint32_t segments, size_t beside = 0)
      : ctx_(ctx), pages_(pages), seg_(seg), segments_(segments) {
    if (beside != 0) beside_ = tensor(beside);
    beside_row_ = beside;
  }

  // A tensor of `row_bytes` a position, for every page the pool can come to.
  std::unique_ptr<l0::Mem> tensor(size_t row_bytes) const {
    return std::make_unique<l0::Mem>(ctx_, segments_ ? l0::MemKind::Reserved : l0::MemKind::Device,
                                     size_t(pages_ + segments_ * seg_) * kKvPage * row_bytes);
  }
  // Every tensor made: the memory behind them, the pages of the start zeroed.
  void start(std::span<const speculation::CardRows> tensors, l0::CmdList& now) {
    tensors_.assign(tensors.begin(), tensors.end());
    if (beside_) tensors_.push_back({.base = beside_->as<uint8_t>(), .row_bytes = beside_row_});
    std::vector<KvSlice> slices;
    for (const speculation::CardRows& t : tensors_)
      if (t.base) slices.push_back({t.base, kKvPage / t.positions * t.row_bytes});
    page_bytes_ = 0;
    for (const KvSlice& s : slices) page_bytes_ += s.page_bytes;
    if (segments_ != 0) {
      vm_ = std::make_unique<l0::ZeVm>(ctx_);
      elastic_ = std::make_unique<ElasticKv>(*vm_, slices, pages_, seg_, segments_);
    }
    for (const KvSlice& s : slices) now.fill(s.va, 0u, pages_ * s.page_bytes);
  }

  // The tensors of start() with the drafter's behind them: what a chat's rows and a page's lie in
  // (speculation::kv_pieces, page_pieces).
  std::span<const speculation::CardRows> tensors() const { return tensors_; }
  void* beside() const { return beside_ ? beside_->ptr() : nullptr; }

  ElasticKv* elastic() const { return elastic_.get(); }   // null: it does not grow
  uint32_t most_lent() const { return segments_ * seg_; }
  // The bytes of the pages it has now.
  size_t bytes() const { return page_bytes_ * (elastic_ ? elastic_->pages() : pages_); }
  // Whole segments of up to `pages` pages, each once `leaves` moved out what reads it; zeroed. The pages lent.
  uint32_t lend(uint32_t pages, const std::function<void(uint32_t segment)>& leaves, l0::CmdList& now) {
    return elastic_ ? elastic_->lend(pages, leaves, [&](void* p, size_t bytes) { now.fill(p, 0u, bytes); }) : 0;
  }
  void take_back(uint32_t pages, const std::function<void(uint32_t segment)>& back) {
    if (!elastic_) throw std::logic_error("a K/V pool that does not grow is given pages back");
    elastic_->take_back(pages, back);
  }

 private:
  l0::Context& ctx_;
  uint32_t pages_, seg_, segments_;
  size_t page_bytes_ = 0, beside_row_ = 0;
  std::vector<speculation::CardRows> tensors_;
  std::unique_ptr<l0::Mem> beside_;
  std::unique_ptr<l0::ZeVm> vm_;
  std::unique_ptr<ElasticKv> elastic_;
};

}  // namespace mqb::mnemosyne
