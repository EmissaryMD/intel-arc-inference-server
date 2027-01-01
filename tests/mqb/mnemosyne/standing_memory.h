#pragma once
// Host memory a machine has taken away: whoever touches it stands until the test gives it back. The thread that made it may
// not touch it meanwhile, as no step may wait for it: then the test ends with an error.
#include <atomic>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include "check.h"

struct StandingMemory {
  explicit StandingMemory(size_t n) : bytes(n) {
    void* const p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    base = static_cast<uint8_t*>(p);
    now = this;
    owner = pthread_self();
    struct sigaction touched {};
    touched.sa_flags = SA_SIGINFO;
    touched.sa_sigaction = [](int, siginfo_t* at, void*) {
      const auto a = static_cast<uint8_t*>(at->si_addr);
      if (!now || a < now->base || a >= now->base + now->bytes) _exit(3);   // a fault of the program's own
      if (pthread_equal(pthread_self(), owner)) {
        static constexpr char kSays[] = "standing_memory: the thread that runs the steps waits for it\n";
        [[maybe_unused]] const ssize_t n = write(2, kSays, sizeof kSays - 1);
        _exit(1);
      }
      ++stood;
      while (out.load()) {
        const timespec t{.tv_sec = 0, .tv_nsec = 200'000};
        nanosleep(&t, nullptr);
      }
      --stood;
    };
    sigaction(SIGSEGV, &touched, &before);
  }
  ~StandingMemory() {
    give();
    sigaction(SIGSEGV, &before, nullptr);
    now = nullptr;
    munmap(base, bytes);
  }
  StandingMemory(const StandingMemory&) = delete;
  StandingMemory& operator=(const StandingMemory&) = delete;
  void take() {
    out = true;
    CHECK_EQ(mprotect(base, bytes, PROT_NONE), 0);
  }
  void give() {
    CHECK_EQ(mprotect(base, bytes, PROT_READ | PROT_WRITE), 0);
    out = false;
  }

  uint8_t* base = nullptr;
  size_t bytes;
  static inline StandingMemory* now = nullptr;
  static inline pthread_t owner;
  static inline std::atomic<bool> out{false};
  static inline std::atomic<uint32_t> stood{0};   // the threads that stand
  struct sigaction before {};
};
