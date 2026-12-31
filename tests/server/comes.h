#pragma once
// Waiting for a state another thread of a test brings about. The bound is a hang's: on a machine that runs many tests at once a
// thread may not run for seconds.
#include <chrono>
#include <thread>

inline constexpr std::chrono::seconds kHang{120};

// Whether `so()` holds within kHang, asked `every` so long.
template <class So>
bool comes(So&& so, std::chrono::milliseconds every = std::chrono::milliseconds(1)) {
  const auto end = std::chrono::steady_clock::now() + kHang;
  while (!so()) {
    if (std::chrono::steady_clock::now() >= end) return false;
    std::this_thread::sleep_for(every);
  }
  return true;
}
