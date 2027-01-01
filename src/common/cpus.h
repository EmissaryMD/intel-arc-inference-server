#pragma once
// Which processors of the machine threads of this process are pinned to, so that threads which only carry bytes stay off
// them.
#include <pthread.h>
#include <sched.h>

#include <mutex>
#include <span>
#include <vector>

namespace common {

struct PinnedCpus {
  std::mutex mu;
  std::vector<int> cpus;
  static PinnedCpus& all() {
    static PinnedCpus p;
    return p;
  }
};

inline void pinned_to(std::span<const int> cpus) {
  PinnedCpus& p = PinnedCpus::all();
  const std::lock_guard lock(p.mu);
  p.cpus.insert(p.cpus.end(), cpus.begin(), cpus.end());
}

// The calling thread runs on no processor another is pinned to, where at least `least` others are left; else anywhere.
inline void keep_off_pinned(int least) {
  PinnedCpus& p = PinnedCpus::all();
  cpu_set_t set;
  if (pthread_getaffinity_np(pthread_self(), sizeof set, &set) != 0) return;
  {
    const std::lock_guard lock(p.mu);
    for (const int cpu : p.cpus) CPU_CLR(cpu, &set);
  }
  if (CPU_COUNT(&set) >= least) pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

}  // namespace common
