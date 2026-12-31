#include "model/small_family/small_rows.h"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace small {

size_t IdRows::start(uint32_t, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t rows, uint8_t* to,
                     std::function<void()> there) {
  const size_t bytes = size_t(rows) * 4;
  for (const Read& r : reads_)
    if (!r.waited && to < r.to + r.bytes && r.to < to + bytes)
      throw std::logic_error("small family: rows are read into memory a chunk may still read");
  Read& r = reads_.emplace_back();
  r.to = to, r.bytes = bytes;
  r.thread = std::thread([&r, from = ids + (pos - base), rows, wrong = lost, late = started++ % 3, there = std::move(there)] {
    std::this_thread::sleep_for(std::chrono::microseconds(100 * late));
    for (uint32_t i = 0; i < rows; ++i)
      if (from[i] == wrong) r.error = std::make_exception_ptr(std::runtime_error("small family: a row cannot be read"));
    if (!r.error) std::memcpy(r.to, from, r.bytes);
    there();
  });
  return reads_.size() - 1;
}

void IdRows::wait(size_t n) {
  Read& r = reads_.at(n);
  if (!r.handed) throw std::logic_error("small family: rows are waited for whose chunk was never handed to the cards");
  if (r.thread.joinable()) r.thread.join();
  r.waited = true;
  if (r.error) std::rethrow_exception(r.error);
}

void IdRows::over() noexcept {
  for (Read& r : reads_)
    if (r.thread.joinable()) r.thread.join();
  reads_.clear();
}

void IdRows::warm(uint32_t request, uint32_t, const uint32_t*, uint32_t pos, uint32_t rows) { warmed.push_back({request, pos, rows}); }
void IdRows::read(uint32_t request, uint32_t base, const uint32_t*, uint32_t rows) { taken.push_back({request, base, rows}); }

std::shared_ptr<void> IdRows::expect(std::span<const uint32_t>, uint32_t from, uint32_t rows) {
  expected.push_back({0, from, rows});
  return std::make_shared<int>(0);
}

}  // namespace small
