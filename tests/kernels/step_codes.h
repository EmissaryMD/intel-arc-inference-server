#pragma once
// The buffers a kernel of a decode step writes a row's int8 activation into, laid out as mqb/blocks/linear.h's Rows says: codes
// int8 [rows][n], scales fp32 [32], the sums of 256 codes fp32 [n / 256][32], 16 values behind the last two.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "common/bf16.h"
#include "l0/kernel.h"

struct StepCodes {
  static constexpr uint32_t kStride = 32, kBehind = 16;
  static constexpr uint8_t kNone = 0xA5;   // what a byte holds that no kernel wrote
  uint32_t rows = 0, n = 0;
  void *xq = nullptr, *xs = nullptr, *xsum = nullptr;

  template <class Dev>
  StepCodes(Dev& dev, uint32_t rows_, uint32_t n_)
      : rows(rows_), n(n_), xq(dev.up(none(size_t(rows_) * n_))), xs(dev.up(none((kStride + kBehind) * 4))),
        xsum(dev.up(none((size_t(n_ / 256) * kStride + kBehind) * 4))) {}
  static std::vector<uint8_t> none(size_t bytes) { return std::vector<uint8_t>(bytes, kNone); }

  // The kernel's four last arguments, from `at` on.
  void bind(l0::Kernel& k, uint32_t at) const {
    k.arg_ptr(at, xq);
    k.arg_ptr(at + 1, xs);
    k.arg_ptr(at + 2, xsum);
    k.arg(at + 3, kStride);
  }

  // Every row as the bf16 values bf16(q s), [rows][n]; a row nothing was written to reads as words of kNone. `wrong` counts
  // the sums that are not their codes', and what was written where no row lies.
  template <class Dev>
  std::vector<uint16_t> values(Dev& dev, size_t* wrong) const {
    const auto q = dev.template down<int8_t>(xq, size_t(rows) * n);
    const auto s = dev.template down<float>(xs, kStride + kBehind);
    const auto u = dev.template down<float>(xsum, size_t(n / 256) * kStride + kBehind);
    const auto held = [](float f) {
      uint32_t w;
      std::memcpy(&w, &f, 4);
      return w == 0xA5A5A5A5u;
    };
    std::vector<uint16_t> out(size_t(rows) * n, 0xA5A5);
    for (uint32_t m = 0; m < kStride + kBehind; ++m) {
      const bool row = m < rows && !held(s[m]);
      if (!row) *wrong += !held(s[m]);
      for (uint32_t g = 0; g < n / 256 && m < kStride; ++g) {
        const float sum = u[size_t(g) * kStride + m];
        if (!row) {
          *wrong += !held(sum);
          continue;
        }
        int want = 0;
        for (uint32_t i = 0; i < 256; ++i) want += q[size_t(m) * n + g * 256 + i];
        *wrong += sum != float(want);
      }
      for (uint32_t i = 0; m < rows && i < n; ++i) {
        const int8_t c = q[size_t(m) * n + i];
        if (row) out[size_t(m) * n + i] = common::f32_to_bf16(float(c) * s[m]);
        else *wrong += uint8_t(c) != kNone;
      }
    }
    for (uint32_t i = 0; i < kBehind; ++i) *wrong += !held(u[size_t(n / 256) * kStride + i]);
    return out;
  }
};
