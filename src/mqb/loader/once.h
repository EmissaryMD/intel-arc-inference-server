#pragma once
// What a plan reads out of a checkpoint, worked out once: a start plans dozens of copies until one fits, and the bytes of a
// card's weights hang on few of the things that change between them. `make` holds nothing of its own, so all it reads is in
// the facts it is handed, and an answer is kept for as long as this checkpoint is open. A `make` that throws keeps none.
#include <memory>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <vector>

#include "mqb/loader/checkpoint.h"

namespace mqb::loader {

// make(files, facts...); `files` null: the sizes without a checkpoint.
template <class Make, class... Facts>
auto once(const std::shared_ptr<const Checkpoint>& files, Make make, const Facts&... facts) {
  static_assert(std::is_empty_v<Make>, "what `make` reads has to be among the facts");
  struct Kept {
    std::weak_ptr<const Checkpoint> files;
    std::tuple<Facts...> facts;
    std::invoke_result_t<Make, const std::shared_ptr<const Checkpoint>&, const Facts&...> answer;
  };
  static std::mutex mutex;
  static std::vector<Kept> all;   // one of its own for each `make`
  const std::lock_guard lock(mutex);
  using Files = std::weak_ptr<const Checkpoint>;
  const auto same = [](const Files& a, const Files& b) { return !a.owner_before(b) && !b.owner_before(a); };
  std::erase_if(all, [&](const Kept& k) { return k.files.expired() && !same(k.files, Files()); });   // closed since
  for (const Kept& k : all)
    if (same(k.files, files) && k.facts == std::tie(facts...)) return k.answer;
  return all.emplace_back(files, std::tuple<Facts...>(facts...), make(files, facts...)).answer;
}

}  // namespace mqb::loader
