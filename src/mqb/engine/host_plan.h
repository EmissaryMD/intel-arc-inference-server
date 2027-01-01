#pragma once
// The copies of one process share their host memory (mqb/loader/load.h). A copy that is asked for what a living one was asked for
// therefore plans with the figures that one planned with: what it has taken since is what both read, and the two plans are
// the same. Any other copy of the same files plans with what is free, and what the model keeps in host memory whatever the start
// is there already.
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "model/model_family.h"

namespace mqb::engine {

class HostPlan {
 public:
  // Settles `ask` and the seats' spare bytes of a copy that is about to load. The copy holds what it returns. Null for a
  // model that keeps nothing in host memory to plan: without experts. Copies load one after the other.
  static std::shared_ptr<const HostPlan> settle(std::span<l0::Context* const> ctx, const model::ModelFamily& family,
                                                const model::CheckpointFacts& checkpoint, model::CopyAsk& ask,
                                                std::span<model::CardSeat> seats);

 private:
  // One copy of the same files on as many cards of one context, with the same options.
  bool same_files(const HostPlan& o) const;
  // ... that asks for the same, and has at least as much room on every card.
  bool same_start(const HostPlan& o) const;

  const model::ModelFamily* family_ = nullptr;
  const void* context_ = nullptr;
  std::string dir_;
  model::CopyAsk ask_;   // without its spans, which are below
  std::vector<uint32_t> tap_layers_;
  std::vector<std::pair<std::string, std::string>> options_;
  std::string weights_cache_;
  std::vector<size_t> spare_;
};

}  // namespace mqb::engine
