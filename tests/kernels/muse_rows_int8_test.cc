// linear/rows_int8_int4_offset.cl on the card: int8 codes times a packed 4-bit weight (common/fq4.h, through the loader's
// layout), at every shape Muse Glimmer 1.5's decode and verify lists launch, one card's and a card of two's.
//
//   - The value: every row against the formula of the kernel's header computed on the host, bit for bit. Of a wide linear a
//     subset of the columns that reaches every lane.
//   - The list: a row's bits are the same alone and as any row of a list, in every binary the build holds. 1 to 16 rows (to
//     32 where the build has that binary) in the smallest shape, 1, 2, 5, 8, 9, 16 (17, 24, 32) in the others; a list's first
//     row is another one at each count. A binary the build holds for one shape is among them.
//   - The interface: the codes, scales and sums lie as mqb::blocks::Rows says, and what lies behind the last row of each is
//     NaN, so a value read from there and used shows.
//   - A window of the columns, as a linear whose outputs are a part of a weight's.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "kernels/linear/int4_offset.h"
#include "kernels/muse_kref.h"
#include "kernels/packed_fq4.h"
#include "mqb/blocks/linear.h"

namespace {
using namespace muse_kref;
using mqb::blocks::Rows;
namespace kl = kernels::linear;

// The rows' form follows from the training and the weights' packing alone.
static_assert([] {
  using mqb::blocks::LinearInputs, mqb::blocks::Matrix;
  return Rows::form_of(LinearInputs::Int8, Matrix::Form::Packed4) == Rows::Form::Int8 &&
         Rows::form_of(LinearInputs::Int8, Matrix::Form::Bf16) == Rows::Form::Bf16 &&
         Rows::form_of(std::nullopt, Matrix::Form::Packed4) == Rows::Form::Bf16;
}());

constexpr uint32_t kMost = Rows::kStride;
std::mt19937 rng(3413);

struct Src {
  uint32_t K, N;
  std::vector<uint8_t> codes;
  std::vector<uint16_t> scale, offset;
  common::Fq4Packed view() const { return {K, N, codes.data(), scale.data(), offset.data()}; }
};
Src make_src(uint32_t K, uint32_t N) {
  Src s{K, N, std::vector<uint8_t>(size_t(N) * K / 2), std::vector<uint16_t>(size_t(N) * K / 256), {}};
  s.offset.resize(s.scale.size());
  std::mt19937_64 r64(rng());
  for (size_t i = 0; i < s.codes.size(); i += 8) {
    const uint64_t r = r64();
    std::memcpy(&s.codes[i], &r, std::min<size_t>(8, s.codes.size() - i));
  }
  std::uniform_real_distribution<float> sc(2e-3f, 2e-2f), of(-15.0f, 0.0f);
  for (size_t i = 0; i < s.scale.size(); ++i) s.scale[i] = f32_to_f16_rne(sc(rng)), s.offset[i] = f32_to_f16_rne(of(rng));
  return s;
}

// kMost rows of K values through the int8 activation, each of another size; one of zeros, one at full codes.
struct Codes {
  std::vector<int8_t> q;       // [kMost][K]
  std::vector<float> s, sum;   // [kMost], [kMost][K / 256]
};
Codes make_codes(uint32_t K) {
  Codes c{std::vector<int8_t>(size_t(kMost) * K), std::vector<float>(kMost), std::vector<float>(size_t(kMost) * K / 256)};
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (uint32_t r = 0; r < kMost; ++r) {
    std::vector<uint16_t> x(K);
    for (uint32_t k = 0; k < K; ++k)
      x[k] = f32_to_bf16(r == 3 ? 0.0f : r == 4 ? (k % 2 ? 2.0f : -2.0f) : 0.25f * float(r + 1) * nd(rng));
    const Act a = act(x);
    std::copy(a.codes.begin(), a.codes.end(), c.q.begin() + size_t(r) * K);
    c.s[r] = a.scale();
    for (uint32_t g = 0; g < K / 256; ++g) {
      int n = 0;
      for (uint32_t k = 0; k < 256; ++k) n += a.codes[g * 256 + k];
      c.sum[size_t(r) * (K / 256) + g] = float(n);
    }
  }
  return c;
}

float reference(const Src& w, const Codes& x, uint32_t r, uint32_t n) {
  const uint32_t G = w.K / 256;
  float sum = 0.0f;
  for (uint32_t j = 0; j < 4; ++j) {
    float p = 0.0f;
    for (uint32_t g = G * j / 4; g < G * (j + 1) / 4; ++g) {
      int acc = 0;
      for (uint32_t k = g * 256; k < (g + 1) * 256; ++k) acc += int(x.q[size_t(r) * w.K + k]) * (int(w.view().code(n, k)) - 8);
      const float sc = f16_to_f32(w.scale[size_t(n) * G + g]), of = f16_to_f32(w.offset[size_t(n) * G + g]);
      const float ob = (of + 8.0f) * sc;
      p = std::fma(x.sum[size_t(r) * G + g], ob, p);
      p = std::fma(float(acc), sc, p);
    }
    sum = j == 0 ? p : sum + p;
  }
  return sum * x.s[r];
}

struct Shape {
  uint32_t K, N;
  const char* name;
};
const Shape kShapes[] = {{2048, 6656, "o_proj, 2 cards"},     {4096, 6656, "o_proj"},
                         {6656, 8704, "q|k|v|g"},             {6656, 4352, "q|k|v|g, 2 cards"},
                         {6656, 39936, "gate|up"},            {6656, 19968, "gate|up, 2 cards"},
                         {19968, 6656, "down"},               {9984, 6656, "down, 2 cards"},
                         {6656, 202048, "the head"},          {6656, 101024, "the head, 2 cards"}};

void shape(Dev& dev, Tally& t, const Shape& s, bool every) {
  const Src src = make_src(s.K, s.N);
  const Codes x = make_codes(s.K);
  const PackedFq4 w = packed_fq4(src.view());
  void *const d_w = dev.up(w.codes), *const d_sc = dev.up(w.scale), *const d_of = dev.up(w.offset);
  const auto Int8 = Rows::Form::Int8;
  void* const d_out = dev.alloc(size_t(kMost + 1) * s.N * 4);
  void* const d_q = dev.alloc(Rows::data_bytes(Int8, kMost, s.K));
  void *const d_s = dev.alloc(Rows::scales_bytes(Int8)), *const d_sum = dev.alloc(Rows::sums_bytes(Int8, s.K));

  // rows [r0, r0 + M) as a list in the binary `mod`: columns [n0, n0 + n)
  const auto run = [&](l0::Module& mod, uint32_t r0, uint32_t M, uint32_t n0, uint32_t n) {
    const float none = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> scales(Rows::scales_bytes(Int8) / 4, none), sums(Rows::sums_bytes(Int8, s.K) / 4, none);
    for (uint32_t r = 0; r < M; ++r) {
      scales[r] = x.s[r0 + r];
      for (uint32_t g = 0; g < s.K / 256; ++g) sums[size_t(g) * Rows::kStride + r] = x.sum[size_t(r0 + r) * (s.K / 256) + g];
    }
    std::vector<int8_t> q(size_t(kMost) * s.K, 0x55);
    std::copy_n(x.q.begin() + size_t(r0) * s.K, size_t(M) * s.K, q.begin());
    dev.put(d_q, q);
    dev.put(d_s, scales);
    dev.put(d_sum, sums);
    dev.put(d_out, std::vector<uint8_t>(size_t(M + 1) * n * 4, 0xA5));
    l0::Kernel k = mod.kernel(kl::kPacked4CodesEntry);
    k.own_group_size();
    uint32_t a = 0;
    for (void* const p : {d_q, d_s, d_sum, d_w, d_sc, d_of, d_out}) k.arg_ptr(a++, p);
    for (const uint32_t v : {M, s.K, n, n0, s.N, Rows::kStride}) k.arg(a++, v);
    dev.run(k, n / 16);
    std::vector<float> out = dev.down<float>(d_out, size_t(M + 1) * n);
    untouched(t, dev.down<uint8_t>(d_out, size_t(M + 1) * n * 4), size_t(M) * n * 4, size_t(n) * 4, 0xA5,
              std::string(s.name) + ": behind the last row");
    out.resize(size_t(M) * n);
    return out;
  };

  std::vector<float> alone;   // [kMost][N], each row by itself in the first binary
  std::vector<std::pair<uint32_t, std::string>> binaries;   // the rows it takes, its name
  for (const uint32_t most : {8u, 16u, 32u}) {
    const std::string any = kl::packed4_codes_variant(most), own = kl::packed4_codes_variant(most, s.K, s.N);
    if (!std::filesystem::exists(kernels::path(any))) continue;
    binaries.emplace_back(most, any);
    if (own != any) binaries.emplace_back(most, own);
  }
  for (const auto& [most, binary] : binaries) {
    l0::Module mod(dev.ctx, kernels::path(binary));
    const std::string what = std::string(s.name) + ", " + binary;
    if (alone.empty())
      for (uint32_t r = 0; r < kMost; ++r) {
        const std::vector<float> o = run(mod, r, 1, 0, s.N);
        alone.insert(alone.end(), o.begin(), o.end());
      }
    size_t apart = 0, rows = 0;
    for (uint32_t M = 1; M <= most; ++M) {
      const uint32_t of[] = {1, 2, 5, 8, 9, 16, 17, 24, 32};
      if (!every && std::ranges::find(of, M) == std::end(of)) continue;
      const uint32_t r0 = kMost - M;
      const std::vector<float> o = run(mod, r0, M, 0, s.N);
      for (uint32_t r = 0; r < M; ++r, ++rows)
        apart += std::memcmp(&o[size_t(r) * s.N], &alone[size_t(r0 + r) * s.N], size_t(s.N) * 4) != 0;
    }
    t.fail(what + ": rows other than alone", apart, rows);
    if (binary != kl::packed4_codes_variant(most)) continue;   // a shape's binary is launched over all its outputs
    const uint32_t n0 = 48, n = s.N - 96;
    const std::vector<float> part = run(mod, 0, most, n0, n);
    apart = 0;
    for (uint32_t r = 0; r < most; ++r) apart += std::memcmp(&part[size_t(r) * n], &alone[size_t(r) * s.N + n0], size_t(n) * 4) != 0;
    t.fail(what + ": rows of a window of the columns", apart, most);
  }
  CHECK(!alone.empty());

  const uint32_t step = std::max(1u, s.N / 4096u) | 1u;   // odd: every lane
  size_t wrong = 0, seen = 0;
  for (uint32_t n = 0; n < s.N; n += step)
    for (uint32_t r = 0; r < kMost; ++r, ++seen) {
      const float want = reference(src, x, r, n), got = alone[size_t(r) * s.N + n];
      if (std::memcmp(&want, &got, 4) != 0 && wrong++ < 4)
        std::fprintf(stderr, "%s: row %u column %u: card %.9g, host %.9g\n", s.name, r, n, double(got), double(want));
    }
  t.fail(std::string(s.name) + ": values", wrong, seen);
  std::printf("%-20s %6u x %6u: %zu values, every list\n", s.name, s.K, s.N, seen);
  dev.release();
}

}  // namespace

int main() {
  Dev dev;
  Tally t;
  for (const Shape& s : kShapes) shape(dev, t, s, &s == kShapes);
  return finish(t, "muse_rows_int8_test");
}
