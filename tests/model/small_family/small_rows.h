#pragma once
// The ids of the small family's prompts, brought by the host while the cards read them (mqb/prefill/host_rows.h): a
// position's row is its id, read on a thread of its own a moment later. It writes down what it is asked, and refuses a read
// into memory whose last read nobody has waited for.
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <span>
#include <thread>
#include <vector>

#include "mqb/prefill/host_rows.h"

namespace small {

class IdRows final : public mqb::prefill::HostSource {
 public:
  static constexpr size_t kCached = 200;   // positions
  struct Asked {
    uint32_t request = 0, pos = 0, rows = 0;
    bool operator==(const Asked&) const = default;
  };
  std::vector<Asked> warmed{}, taken{}, expected{};   // warm(), read(), expect() (request 0)
  size_t started = 0;
  uint32_t lost = UINT32_MAX;                         // a read that holds this id fails

  ~IdRows() override { over(); }
  size_t row_bytes() const override { return 4; }
  size_t start(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows, uint8_t* to,
               std::function<void()> there) override;
  void hand(size_t n) override { reads_.at(n).handed = true; }
  void wait(size_t n) override;
  void over() noexcept override;
  void warm(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows) override;
  void read(uint32_t request, uint32_t base, const uint32_t* ids, uint32_t rows) override;
  size_t cached() const override { return kCached; }
  std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from, uint32_t rows) override;

 private:
  struct Read {
    uint8_t* to = nullptr;
    size_t bytes = 0;
    bool handed = false, waited = false;
    std::exception_ptr error{};
    std::thread thread{};
  };
  std::deque<Read> reads_;   // the call's
};

}  // namespace small
