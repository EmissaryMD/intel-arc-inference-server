#include "mqb/engine/host_plan.h"

#include <algorithm>
#include <mutex>

#include "mqb/experts/host_room.h"

namespace mqb::engine {

bool HostPlan::same_files(const HostPlan& o) const {
  return family_ == o.family_ && context_ == o.context_ && dir_ == o.dir_ && spare_.size() == o.spare_.size() && options_ == o.options_;
}

bool HostPlan::same_start(const HostPlan& o) const {
  const model::CopyAsk &a = ask_, &b = o.ask_;
  return same_files(o) && std::ranges::equal(spare_, o.spare_, std::ranges::greater_equal{}) && a.max_len == b.max_len &&
         a.requests == b.requests && a.pool_pages == b.pool_pages && a.kv == b.kv && a.pass == b.pass && a.drafter == b.drafter &&
         a.chunk_rows == b.chunk_rows && a.draft_most == b.draft_most && a.draft_trees == b.draft_trees &&
         tap_layers_ == o.tap_layers_ && a.taps.window == b.taps.window && a.taps.row_bytes == b.taps.row_bytes &&
         a.step_rows == b.step_rows && a.vocab == b.vocab && a.tells_next == b.tells_next && a.deterministic == b.deterministic &&
         a.media == b.media && weights_cache_ == o.weights_cache_;
}

std::shared_ptr<const HostPlan> HostPlan::settle(std::span<l0::Context* const> ctx, const model::ModelFamily& family,
                                                 const model::CheckpointFacts& checkpoint, model::CopyAsk& ask,
                                                 std::span<model::CardSeat> seats) {
  if (!family.info().settings || !family.info().settings->experts) return nullptr;
  static std::mutex mutex;
  static std::vector<std::weak_ptr<const HostPlan>> known;
  const std::lock_guard lock(mutex);
  auto plan = std::make_shared<HostPlan>();
  plan->family_ = &family;
  plan->context_ = ctx[0]->handle();
  plan->dir_ = std::string(checkpoint.dir);
  plan->ask_ = ask;
  plan->tap_layers_.assign(ask.taps.layers.begin(), ask.taps.layers.end());
  for (const model::CopyAsk::Option& o : ask.options) plan->options_.emplace_back(o.name, o.value);
  plan->weights_cache_ = std::string(ask.weights_cache);
  for (const model::CardSeat& s : seats) plan->spare_.push_back(s.spare_bytes);
  plan->ask_.taps.layers = {}, plan->ask_.options = {}, plan->ask_.weights_cache = {}, plan->ask_.rows_beside = nullptr;

  std::erase_if(known, [](const auto& k) { return k.expired(); });
  ask.host_free = 0, ask.host_tables = false;
  for (const auto& k : known) {
    const std::shared_ptr<const HostPlan> of = k.lock();
    if (!of || !plan->same_files(*of)) continue;
    if (plan->same_start(*of)) {
      ask.host_free = of->ask_.host_free, ask.host_tables = of->ask_.host_tables;
      for (size_t r = 0; r < seats.size(); ++r) seats[r].spare_bytes = of->spare_[r];
      plan->spare_ = of->spare_;
      break;
    }
    ask.host_tables = true;
  }
  if (ask.host_free == 0) ask.host_free = experts::host_available();
  plan->ask_.host_free = ask.host_free, plan->ask_.host_tables = ask.host_tables;
  known.push_back(plan);
  return plan;
}

}  // namespace mqb::engine
