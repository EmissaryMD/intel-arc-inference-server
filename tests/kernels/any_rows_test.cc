// The kernels whose grid says how many rows they take, on a card against the host, with random weights:
//   1. linear/rows_tiles.cl: within the sum's own error of fp64; the same bits for a row in lists of 1 to 16 rows at any
//      place, and from E4M3 tiles as from bf16 ones that hold the same values; the unpacked matrix value by value; and the
//      rows in front of a weight that is stored for turned ones (experts/rotate_int3.cl), bitwise the host's. Its int4 tiles, packed as a load packs them,
//      for both cards' halves of a weight split by its outputs and by its inputs: each weight of the first and last groups by
//      itself, the product as from bf16 tiles of the host's values and against fp64, in lists of 1 to 16, 32 and 64 rows
//   2. residual/streams.cl: every stream, read, rounded row, LayerNorm and squared ReLU bitwise the host's; the other
//      card's part from a mailbox and from a landed row
//   3. delta/product.cl: the convolution within a bf16 step (its exp), the walk of the rows bitwise the host's; rows of
//      two requests, a draft tree against its branches one by one, what a request keeps of a tree; the same of a walk
//      that cuts a head between its value rows, where the build holds one. A prompt's rows through the state against fp64, and
//      the same bits wherever the prompt is cut on a block's end and whatever rows are read beside it. delta/product_blocks.cl:
//      the same, for runs that begin and end inside a block too, and what its first launch leaves empty
//   4. sparse_attention/tokens.cl: the stored codes bitwise; the choice the host makes from the card's scores, with ties
//      at the cut, 2,048 positions and fewer; the read against fp64; a row alone and among sixteen the same bits
//   5. experts/latent.cl: the plan, every launch bitwise the host's, which is the CPU's; its share left out
//   6. experts/latent_prompt.cl behind the sort of a prompt's rows: a row's experts within rounding of 5's
//   7. where the build holds them, each against the launches it stands for, word for word: a product of sixteen rows a
//      work-group and the one for few columns, the choice by the largest of eight scores, the experts' rows laid in the sort's order, and a chunk's
//      products that end in the squared ReLU or in a sum
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "common/repack.h"
#include "kernels/kernels.h"
#include "kernels/latent_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/mistral5/cpu_expert.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/row_lists.h"
#include "mqb/blocks/row_words.h"
#include "mqb/blocks/streams.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"

namespace {

using common::bf16_to_f32;
using common::f32_to_bf16;
using mqb::blocks::RowWords;
using mqb::prefill::arg_val;
using mqb::prefill::KernelArg;
using mqb::prefill::PtrArg;
std::mt19937 rng(5400);
std::string rows_dir;   // a real prompt's rows in front of the delta net's state

float rf(float v) { return bf16_to_f32(f32_to_bf16(v)); }
std::vector<float> normal(size_t n, float sd) {
  std::normal_distribution<float> of(0.0f, sd);
  std::vector<float> v(n);
  for (float& x : v) x = of(rng);
  return v;
}
std::vector<uint16_t> normal16(size_t n, float sd) {
  std::vector<uint16_t> v(n);
  const std::vector<float> f = normal(n, sd);
  for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(f[i]);
  return v;
}

struct Dev {
  l0::Context ctx{0};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  mqb::prefill::Context cx{ctx};
  mqb::prefill::KernelCache kc{ctx};
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 64));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), 0u, bytes);
    return m;
  }
  template <class T>
  std::vector<T> rd(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
  void go(const std::string& v, const char* entry, uint32_t gx, uint32_t gy, std::initializer_list<KernelArg> args) {
    cx.launch(kc(v, entry), gx, gy, 1, args);
    cx.wait();
  }
};
PtrArg p(const l0::Mem& m) { return PtrArg(m.ptr()); }
PtrArg none() { return PtrArg(nullptr); }

template <class T>
void same(const char* what, const std::vector<T>& got, const std::vector<T>& want) {
  CHECK_EQ(got.size(), want.size());
  size_t off = 0, first = 0;
  for (size_t i = got.size(); i-- > 0;)
    if (std::memcmp(&got[i], &want[i], sizeof(T))) ++off, first = i;
  if (off) std::fprintf(stderr, "%s: %zu of %zu differ, the first at %zu: %.9g for %.9g\n", what, off, got.size(), first,
                        double(got[first]), double(want[first]));
  CHECK_EQ(off, 0u);
}

// A sub-group's sum of a value a lane, as the compiler builds it: halves added, sixteen to one.
float lanes16(const float* v) {
  float s[16];
  std::copy_n(v, 16, s);
  for (int n = 8; n > 0; n /= 2)
    for (int i = 0; i < n; ++i) s[i] += s[i + n];
  return s[0];
}

// `rows` rows of `x`, K values each at `pitch`, times `w`, by a binary of linear_rows_tiles, eight rows a work-group; and the
// same words by the binaries RowsLinear::bind takes in its place, where the build has them.
std::vector<float> product(Dev& dv, const std::string& name, uint32_t K, uint32_t N, uint32_t rows, const l0::Mem& w, PtrArg x,
                           PtrArg scales = none(), uint32_t pitch = 0) {
  const auto by = [&](const std::string& binary, uint32_t each) {
    const l0::Mem out = dv.zeros(size_t(rows) * N * 4);
    dv.go(binary, "linear_rows_tiles", N / 16, (rows + each - 1) / each,
          {p(w), x, p(out), arg_val(rows), arg_val(K), arg_val(N), scales, arg_val(pitch != 0 ? pitch : K)});
    return dv.rd<float>(out, size_t(rows) * N);
  };
  const std::vector<float> out = by(name, 8);
  if (mqb::blocks::KernelSet::built(name + "_R16")) same("sixteen rows a work-group", by(name + "_R16", 16), out);
  if (mqb::blocks::KernelSet::built(name + "_N512")) same("the form for few columns", by(name + "_N512", 8), out);
  return out;
}

// ---- 1. the linears ------------------------------------------------------------------------------------------------
void linears(Dev& dv) {
  for (const auto& [K, N] : {std::pair{768u, 3072u}, std::pair{3072u, 512u}}) {
    ExpertFpMatrix w{common::ExpertFpFormat::Mxfp8, K, N, std::vector<uint32_t>(size_t(N / 16) * (K / 64) * 264)};
    for (size_t t = 0; t < w.words.size(); t += 264)
      for (unsigned i = 0; i < 264; ++i) {
        w.words[t + i] = i < 256 ? rng() : 0x70707070u + (rng() & 0x07070707u);
        if (i < 256)
          for (unsigned b = 0; b < 4; ++b)   // no code for infinity
            if ((w.words[t + i] >> (8 * b) & 127u) == 127u) w.words[t + i] ^= 1u << (8 * b);
      }
    std::vector<uint16_t> wide(size_t(N) * K);
    for (unsigned n = 0; n < N; ++n)
      for (unsigned k = 0; k < K; ++k) wide[size_t(n / 16) * K * 16 + k * 16 + n % 16] = w.block_bf16(n, k);
    const std::vector<uint16_t> x = normal16(16 * K, 1.0f);
    const l0::Mem w8 = dv.up(w.words), w16 = dv.up(wide);
    const auto run = [&](const char* name, const l0::Mem& m, uint32_t first, uint32_t rows) {
      const l0::Mem in = dv.up(std::vector<uint16_t>(x.begin() + first * K, x.begin() + (first + rows) * K));
      return product(dv, name, K, N, rows, m, p(in));
    };
    const std::vector<float> all = run("linear_rows_tiles_bf16", w16, 0, 16);
    same("the product from E4M3", run("linear_rows_tiles_fp8", w8, 0, 16), all);
    for (const auto& [first, rows] : {std::pair{0u, 1u}, std::pair{13u, 3u}, std::pair{5u, 11u}, std::pair{7u, 8u}})
      for (const bool fp8 : {false, true})
        same("a shorter list", fp8 ? run("linear_rows_tiles_fp8", w8, first, rows) : run("linear_rows_tiles_bf16", w16, first, rows),
             std::vector<float>(all.begin() + first * N, all.begin() + (first + rows) * N));
    double worst = 0;
    for (unsigned r = 0; r < 16; r += 5)
      for (unsigned n = 0; n < N; ++n) {
        double s = 0, a = 0;
        for (unsigned k = 0; k < K; ++k) {
          const double v = double(w.block_f32(n, k)) * bf16_to_f32(x[r * K + k]);
          s += v;
          a += std::fabs(v);
        }
        worst = std::max(worst, std::fabs(all[r * N + n] - s) / a);
      }
    CHECK(worst < 1e-6);
    const uint32_t n0 = N / 4, n = N / 2;
    const l0::Mem slab = dv.zeros(size_t(K) * n * 2);
    dv.go("linear_rows_tiles_fp8", "linear_rows_unpack", n / 16, K / 16, {p(w8), p(slab), arg_val(n0), arg_val(n), arg_val(K)});
    std::vector<uint16_t> want(size_t(K) * n);
    for (unsigned k = 0; k < K; ++k)
      for (unsigned c = 0; c < n; ++c) want[size_t(k) * n + c] = w.block_bf16(n0 + c, k);
    same("the unpacked matrix", dv.rd<uint16_t>(slab, want.size()), want);
    // int8 rows with a scale each: the sum of the same values, times the scale
    std::vector<int8_t> i8(size_t(N) * K);
    std::vector<uint16_t> as16(size_t(N) * K);
    for (unsigned n = 0; n < N; ++n)
      for (unsigned k = 0; k < K; ++k) {
        const int8_t v = int8_t(int(rng() % 255) - 127);
        i8[size_t(n / 16) * K * 16 + k * 16 + n % 16] = v;
        as16[size_t(n / 16) * K * 16 + k * 16 + n % 16] = f32_to_bf16(float(v));
      }
    const std::vector<float> scales = normal(N, 0.01f);
    const l0::Mem wi = dv.up(i8), wa = dv.up(as16), sc = dv.up(scales), in = dv.up(x);
    // the same rows as a part of wider ones
    std::vector<uint16_t> padded(size_t(16) * 2 * K);
    for (unsigned m = 0; m < 16; ++m) std::copy_n(x.begin() + size_t(m) * K, K, padded.begin() + size_t(m) * 2 * K + K);
    const l0::Mem wd = dv.up(padded);
    std::vector<float> scaled = run("linear_rows_tiles_bf16", wa, 0, 16);
    for (size_t i = 0; i < scaled.size(); ++i) scaled[i] *= scales[i % N];
    same("the product from int8", product(dv, "linear_rows_tiles_int8", K, N, 16, wi, p(in), p(sc)), scaled);
    same("the product over a part of wider rows",
         product(dv, "linear_rows_tiles_int8", K, N, 16, wi, PtrArg(wd.as<uint16_t>() + K), p(sc), 2 * K), scaled);
    std::printf("linear %u x %u: a row's bits the same in every list, E4M3 as bf16; %.2g of the terms' sum off fp64\n", K, N, worst);
  }
}

// Int4 in groups of 64 inputs: a weight is its code times the group's f16 scale, rounded to bf16. A half is packed from the
// file's words as a card's share is.
void int4_linears(Dev& dv) {
  constexpr uint32_t kRows = 64;
  for (const bool outputs : {true, false}) {   // which of the two is dealt to the cards
    const uint32_t K = outputs ? 3072 : 1536, N = outputs ? 18432 : 3072, G = K / 64;
    std::vector<uint32_t> words(size_t(K / 8) * N);
    for (uint32_t& w : words) w = rng();
    std::vector<uint16_t> scales(size_t(G) * N);
    for (size_t i = 0; i < scales.size(); ++i) {   // the first and the last group's stand out
      const uint32_t g = uint32_t(i / N);
      scales[i] = common::f32_to_f16((0.001f + 1e-6f * float(rng() % 4096)) * (g == 0 ? 7.0f : g + 1 == G ? 0.15f : 1.0f));
    }
    const auto value = [&](uint32_t n, uint32_t k) {
      const int code = int(words[size_t(k / 8) * N + n] >> (4 * (k % 8)) & 15u) - 8;
      return f32_to_bf16(float(code) * common::f16_to_f32(scales[size_t(k / 64) * N + n]));
    };
    for (const uint32_t card : {0u, 1u}) {
      const uint32_t k = outputs ? K : K / 2, n = outputs ? N / 2 : N, k0 = outputs ? 0 : card * k, n0 = outputs ? card * n : 0;
      std::vector<uint32_t> own(size_t(k / 8) * n), tiles(size_t(n / 16) * (k / 64) * 136);
      std::vector<uint16_t> own_scales(size_t(k / 64) * n), wide(size_t(k) * n);
      for (uint32_t j = 0; j < k / 8; ++j) std::copy_n(&words[size_t(k0 / 8 + j) * N + n0], n, &own[size_t(j) * n]);
      for (uint32_t g = 0; g < k / 64; ++g) std::copy_n(&scales[size_t(k0 / 64 + g) * N + n0], n, &own_scales[size_t(g) * n]);
      common::repack_int4_layout1(own.data(), own_scales.data(), k, n, tiles.data());
      for (uint32_t c = 0; c < n; ++c)
        for (uint32_t i = 0; i < k; ++i) wide[size_t(c / 16) * k * 16 + i * 16 + c % 16] = value(n0 + c, k0 + i);
      const uint32_t ones[] = {0, 1, 62, 63, 64, k - 64, k - 2, k - 1};   // the first rows: one input each
      std::vector<uint16_t> x = normal16(size_t(kRows) * k, 1.0f);
      std::fill_n(x.begin(), std::size(ones) * k, uint16_t(0));
      for (size_t r = 0; r < std::size(ones); ++r) x[r * k + ones[r]] = f32_to_bf16(1.0f);
      const l0::Mem w4 = dv.up(tiles), w16 = dv.up(wide);
      const auto run = [&](const char* name, const l0::Mem& m, uint32_t first, uint32_t rows) {
        const l0::Mem in = dv.up(std::vector<uint16_t>(x.begin() + size_t(first) * k, x.begin() + size_t(first + rows) * k));
        return product(dv, name, k, n, rows, m, p(in));
      };
      const std::vector<float> all = run("linear_rows_tiles_int4", w4, 0, kRows);
      for (size_t r = 0; r < std::size(ones); ++r)
        for (uint32_t c = 0; c < n; ++c) CHECK_EQ(all[r * n + c], bf16_to_f32(value(n0 + c, k0 + ones[r])));
      same("the product from int4", all, run("linear_rows_tiles_bf16", w16, 0, kRows));
      double worst = 0;
      for (const uint32_t r : {8u, 41u, 63u})
        for (uint32_t c = 0; c < n; ++c) {
          double s = 0, a = 0;
          for (uint32_t i = 0; i < k; ++i) {
            const double v = double(bf16_to_f32(wide[size_t(c / 16) * k * 16 + i * 16 + c % 16])) * bf16_to_f32(x[size_t(r) * k + i]);
            s += v;
            a += std::fabs(v);
          }
          worst = std::max(worst, std::fabs(all[size_t(r) * n + c] - s) / a);
        }
      CHECK(worst < 1e-6);
      for (uint32_t rows = 1; rows <= 32; rows = rows < 16 ? rows + 1 : 2 * rows) {
        const uint32_t first = 8 + (5 * rows) % 17;
        same("a shorter list from int4", run("linear_rows_tiles_int4", w4, first, rows),
             std::vector<float>(all.begin() + size_t(first) * n, all.begin() + size_t(first + rows) * n));
      }
      const uint32_t wide_n = 1024;   // the columns a prompt's product reads: the first ones, then the last ones
      for (const uint32_t at : {0u, n - wide_n}) {
        const l0::Mem slab = dv.zeros(size_t(k) * wide_n * 2);
        dv.go("linear_rows_tiles_int4", "linear_rows_unpack", wide_n / 16, k / 16, {p(w4), p(slab), arg_val(at), arg_val(wide_n), arg_val(k)});
        std::vector<uint16_t> want(size_t(k) * wide_n);
        for (uint32_t i = 0; i < k; ++i)
          for (uint32_t c = 0; c < wide_n; ++c) want[size_t(i) * wide_n + c] = value(n0 + at + c, k0 + i);
        same("the unpacked int4 matrix", dv.rd<uint16_t>(slab, want.size()), want);
      }
      std::printf("linear %u x %u in int4, card %u: as from bf16 tiles in every list; %.2g of the terms' sum off fp64\n", k, n, card, worst);
    }
  }
}

// x R, R Hadamard's matrix over the root of 128 for each block of 128 values: the stages at strides 1 to 64 in fp32, the
// factor once behind them.
void turned_rows(Dev& dv) {
  constexpr uint32_t M = 9, kBlock = mqb::blocks::HadamardRows::kBlock;
  for (const uint32_t K : {768u, 3072u}) {
    const std::vector<uint16_t> x = normal16(size_t(M) * K, 1.0f);
    std::vector<uint16_t> want(x.size());
    for (size_t at = 0; at < x.size(); at += kBlock) {
      float v[kBlock];
      for (uint32_t i = 0; i < kBlock; ++i) v[i] = bf16_to_f32(x[at + i]);
      for (uint32_t s = 1; s < kBlock; s *= 2)
        for (uint32_t i = 0; i < kBlock; ++i)
          if ((i & s) == 0) {
            const float a = v[i], b = v[i + s];
            v[i] = a + b;
            v[i + s] = a - b;
          }
      for (uint32_t i = 0; i < kBlock; ++i) want[at + i] = f32_to_bf16(v[i] * 0x1.6a09e6p-4f);
    }
    const l0::Mem in = dv.up(x), out = dv.zeros(x.size() * 2);
    dv.go(mqb::blocks::HadamardRows::binary(K), "experts_rotate_int3_x", K / kBlock, M, {p(in), p(out)});
    same("turned rows", dv.rd<uint16_t>(out, x.size()), want);
  }
}

// ---- 2. the streams ------------------------------------------------------------------------------------------------
constexpr uint32_t kD = 3072;
// The sum over a row of a value a column: a lane's twelve, its sub-group's, then the sub-groups' in turn.
template <class F>
float row_sum(uint32_t d, F&& v) {
  const uint32_t each = d / 256;
  float t = 0;
  for (uint32_t sg = 0; sg < 16; ++sg) {
    float lane[16];
    for (uint32_t l = 0; l < 16; ++l) {
      lane[l] = 0;
      for (uint32_t i = 0; i < each; ++i) lane[l] += v(sg * each * 16 + i * 16 + l);
    }
    t += lanes16(lane);
  }
  return t;
}
std::vector<uint16_t> to_fp8(std::vector<uint16_t> v) {
  common::fp8_round_act(v.data(), uint32_t(v.size()));
  return v;
}
void streams(Dev& dv) {
  const std::string k = "residual_streams_D3072";
  constexpr uint32_t M = 5;
  const std::vector<uint16_t> embed = normal16(M * kD, 0.3f), start = normal16(M * 3 * kD, 0.8f);
  std::vector<float> part = normal(M * kD, 0.4f), part2 = normal(M * kD, 0.4f), other = normal(M * kD, 0.4f);
  const std::vector<float> gain{0.9f, 1.3f, 0.41f}, keep{0.8f, 1.0f, 0.63f}, mix_a{0.5f, 0.71f, 0.2f}, mix_b{0.33f, 0.1f, 0.9f};
  std::vector<float> norm_a = normal(kD, 0.2f), norm_b = normal(kD, 0.1f);
  for (float& v : norm_a) v += 1.0f;
  for (uint32_t c = 0; c < 64; ++c) part[c] = part2[c] = other[c] = 0.0f;
  enum Case { Embed, Own, Both, Landed, Mail, Read };
  for (const Case c : {Embed, Own, Both, Landed, Mail, Read}) {
    const l0::Mem s = dv.up(start), e = dv.up(embed), p1 = dv.up(part), p2 = dv.up(part2), g = dv.up(gain), kp = dv.up(keep),
                  ma = dv.up(mix_a), mb = dv.up(mix_b), na = dv.up(norm_a), nb = dv.up(norm_b), state = dv.zeros(4096),
                  raw_a = dv.zeros(M * kD * 2), fp8_a = dv.zeros(M * kD * 2), fp8_b = dv.zeros(M * kD * 2), sent = dv.zeros(M * kD * 4);
    std::vector<uint32_t> words(M * kD);
    for (size_t i = 0; i < words.size(); ++i) words[i] = ~std::bit_cast<uint32_t>(other[i]);
    std::vector<uint16_t> landed(M * kD);
    for (size_t i = 0; i < landed.size(); ++i) landed[i] = f32_to_bf16(other[i]);
    std::vector<uint16_t> own(M * kD);
    for (size_t i = 0; i < own.size(); ++i) own[i] = f32_to_bf16(part[i]);
    const l0::Mem box = dv.up(words), peer = dv.up(landed), mine = dv.up(own);
    const bool write = c != Embed && c != Read;
    dv.go(k, "residual_streams_step", 1, M,
          {p(s), c == Embed ? p(e) : none(), none(), write && c != Landed ? p(p1) : none(), c == Both || c == Mail ? p(p2) : none(),
           c == Mail ? p(sent) : none(), c == Mail ? p(box) : none(), p(state), arg_val(1000u), c == Landed ? p(mine) : none(), c == Landed ? p(peer) : none(),
           write ? p(g) : none(), write ? p(kp) : none(), p(ma), p(na), p(raw_a), p(fp8_a), p(mb), c == Own ? none() : p(nb),
           none(), p(fp8_b)});
    std::vector<uint16_t> want = start, raw(M * kD), rounded_a(M * kD), rounded_b(M * kD);
    std::vector<uint32_t> out(M * kD);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t i = 0; i < kD; ++i) {
        const size_t at = size_t(m) * kD + i;
        float u = part[at];
        if (c == Both || c == Mail) u += part2[at];
        out[at] = ~std::bit_cast<uint32_t>(u);
        if (c == Landed) u = rf(u) + bf16_to_f32(landed[at]);
        if (c == Mail) u += other[at];
        for (uint32_t q = 0; q < 3; ++q) {
          uint16_t& v = want[(size_t(m) * 3 + q) * kD + i];
          if (c == Embed) v = embed[at];
          if (write) v = f32_to_bf16(std::fma(rf(u), gain[q], bf16_to_f32(v) * keep[q]));
        }
      }
      const auto read = [&](const std::vector<float>& mix, const std::vector<float>& norm) {
        std::vector<float> v(kD);
        const uint16_t* r = want.data() + size_t(m) * 3 * kD;
        for (uint32_t i = 0; i < kD; ++i)
          v[i] = rf(std::fma(mix[2], bf16_to_f32(r[2 * kD + i]), std::fma(mix[1], bf16_to_f32(r[kD + i]), mix[0] * bf16_to_f32(r[i]))));
        const float inv = 1.0f / std::sqrt(row_sum(kD, [&](uint32_t i) { return v[i] * v[i]; }) / float(kD) + 1e-5f);
        std::vector<uint16_t> y(kD);
        for (uint32_t i = 0; i < kD; ++i) y[i] = f32_to_bf16(v[i] * inv * norm[i]);
        return y;
      };
      const std::vector<uint16_t> a = read(mix_a, norm_a), fa = to_fp8(a), fb = to_fp8(read(mix_b, norm_b));
      std::copy(a.begin(), a.end(), raw.begin() + m * kD);
      std::copy(fa.begin(), fa.end(), rounded_a.begin() + m * kD);
      if (c != Own) std::copy(fb.begin(), fb.end(), rounded_b.begin() + m * kD);
    }
    same("the streams", dv.rd<uint16_t>(s, want.size()), want);
    same("the read", dv.rd<uint16_t>(raw_a, raw.size()), raw);
    same("the read, rounded", dv.rd<uint16_t>(fp8_a, raw.size()), rounded_a);
    same("the second read", dv.rd<uint16_t>(fp8_b, raw.size()), rounded_b);
    if (c == Mail) {
      same("the words sent", dv.rd<uint32_t>(sent, out.size()), out);
      same("the box taken", dv.rd<uint32_t>(box, out.size()), std::vector<uint32_t>(out.size()));
      same("no time-out", dv.rd<uint32_t>(state, 16), std::vector<uint32_t>(16));
    }
  }
  const std::vector<float> weight = normal(kD, 0.5f), bias = normal(kD, 0.1f);
  const l0::Mem x = dv.up(start), w = dv.up(weight), b = dv.up(bias), y = dv.zeros(M * kD * 2);
  dv.go(k, "residual_streams_index_norm", 1, M, {p(x), p(w), p(b), p(y)});
  std::vector<uint16_t> want;
  for (uint32_t m = 0; m < M; ++m) {
    std::vector<float> v(kD);
    for (uint32_t i = 0; i < kD; ++i) v[i] = bf16_to_f32(start[m * kD + i]);
    const float mean = row_sum(kD, [&](uint32_t i) { return v[i]; }) / float(kD);
    for (float& e : v) e -= mean;
    const float inv = 1.0f / std::sqrt(row_sum(kD, [&](uint32_t i) { return v[i] * v[i]; }) / float(kD) + 1e-6f);
    std::vector<uint16_t> r(kD);
    for (uint32_t i = 0; i < kD; ++i) r[i] = f32_to_bf16(std::fma(v[i] * inv, weight[i], bias[i]));
    r = to_fp8(r);
    want.insert(want.end(), r.begin(), r.end());
  }
  same("the LayerNorm", dv.rd<uint16_t>(y, want.size()), want);
  const uint32_t n = 2048;
  const std::vector<float> in = normal(size_t(M) * n, 9.0f);
  const l0::Mem from = dv.up(in), to = dv.zeros(size_t(M) * n * 2);
  dv.go(k, "residual_streams_relu2", n / 256, M, {p(from), p(to), arg_val(n)});
  std::vector<uint16_t> act(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    const float c = common::clamped_tanh(in[i]);
    act[i] = f32_to_bf16(c * c);
  }
  same("the squared ReLU", dv.rd<uint16_t>(to, act.size()), to_fp8(act));

  // the plain residual: a row of a table by its number, a sum behind it, two reads of it before it is rounded
  const std::vector<uint32_t> ids{4, 0, 2, 2, 1}, places{3, 4, 0, 1, 2};
  const l0::Mem table = dv.up(embed), id = dv.up(ids), at = dv.up(places), p1 = dv.up(part), p2 = dv.up(part2), na = dv.up(norm_a),
                nb = dv.up(norm_b), sum = dv.zeros(M * kD * 2), raw = dv.zeros(M * kD * 2), rounded = dv.zeros(M * kD * 2),
                other_raw = dv.zeros(M * kD * 2);
  for (const bool both : {true, false}) {
    dv.go(k, "residual_streams_plain", 1, M, {p(table), p(id), both ? p(p1) : none(), both ? p(p2) : none(), p(sum), arg_val(kD), p(na), p(raw), p(at),
                                  p(rounded), p(nb), p(other_raw)});
    std::vector<uint16_t> want_sum(M * kD), want_raw(M * kD), want_fp8(M * kD), want_other(M * kD);
    for (uint32_t m = 0; m < M; ++m) {
      std::vector<float> v(kD);
      for (uint32_t i = 0; i < kD; ++i) {
        v[i] = (both ? rf(part[m * kD + i] + part2[m * kD + i]) : 0.0f) + bf16_to_f32(embed[ids[m] * kD + i]);
        want_sum[m * kD + i] = f32_to_bf16(v[i]);
      }
      const float inv = 1.0f / std::sqrt(row_sum(kD, [&](uint32_t i) { return v[i] * v[i]; }) / float(kD) + 1e-5f);
      std::vector<uint16_t> a(kD);
      for (uint32_t i = 0; i < kD; ++i) {
        a[i] = f32_to_bf16(rf(v[i] * inv) * norm_a[i]);
        want_other[m * kD + i] = f32_to_bf16(rf(v[i] * inv) * norm_b[i]);
      }
      std::copy(a.begin(), a.end(), want_raw.begin() + places[m] * kD);
      a = to_fp8(a);
      std::copy(a.begin(), a.end(), want_fp8.begin() + m * kD);
    }
    same("the plain sum", dv.rd<uint16_t>(sum, want_sum.size()), want_sum);
    same("its read", dv.rd<uint16_t>(raw, want_raw.size()), want_raw);
    same("its read, rounded", dv.rd<uint16_t>(rounded, want_fp8.size()), want_fp8);
    same("its second read", dv.rd<uint16_t>(other_raw, want_other.size()), want_other);
  }
  dv.go(k, "residual_streams_sum", 1, M, {p(p1), p(p2), p(sum)});
  std::vector<uint16_t> added(M * kD);
  for (size_t i = 0; i < added.size(); ++i) added[i] = f32_to_bf16(part[i] + part2[i]);
  same("a sum of rows", dv.rd<uint16_t>(sum, added.size()), added);
  const std::vector<uint32_t> moves{2, 0, ~0u, 1, 4, 3};
  const l0::Mem mt = dv.up(moves);
  dv.go(k, "residual_streams_copy", 1, 3, {p(table), p(sum), p(mt)});
  std::copy_n(embed.begin() + 2 * kD, kD, added.begin());
  std::copy_n(embed.begin() + 4 * kD, kD, added.begin() + 3 * kD);
  same("copied rows", dv.rd<uint16_t>(sum, added.size()), added);
  std::printf("streams: writes, reads, norms and roundings bitwise\n");
}

// ---- 3. the gated delta --------------------------------------------------------------------------------------------
namespace delta {
constexpr uint32_t H = 12, KD = 128, VD = 64, U = 3, CH = H * (KD + U * (KD + VD)), YN = CH + H * VD, GN = H * (1 + U),
                   RN = KD + U * (KD + VD);
constexpr const char* kName = "delta_product_H12_KD128_VD64_U3";
float dot(const float* s, const float* k) {
  float lane[16];
  for (uint32_t l = 0; l < 16; ++l) {
    lane[l] = 0;
    for (uint32_t i = 0; i < KD / 16; ++i) lane[l] = std::fma(s[i * 16 + l], k[i * 16 + l], lane[l]);
  }
  return lanes16(lane);
}
// One token of one head: state s [VD][KD] onwards; out [VD].
void token(float* s, const uint16_t* row, const float* g, uint16_t* out) {
  std::vector<float> k(KD), q(KD);
  for (uint32_t i = 0; i < VD * KD; ++i) s[i] *= g[0];
  for (uint32_t u = 0; u < U; ++u) {
    for (uint32_t i = 0; i < KD; ++i) k[i] = bf16_to_f32(row[(1 + u) * KD + i]);
    for (uint32_t a = 0; a < VD; ++a) {
      const float e = (bf16_to_f32(row[(1 + U) * KD + u * VD + a]) - dot(s + a * KD, k.data())) * g[1 + u];
      for (uint32_t i = 0; i < KD; ++i) s[a * KD + i] = std::fma(e, k[i], s[a * KD + i]);
    }
  }
  if (!out) return;
  for (uint32_t i = 0; i < KD; ++i) q[i] = bf16_to_f32(row[i]) * 0.08838834764831845f;
  for (uint32_t a = 0; a < VD; ++a) out[a] = f32_to_bf16(dot(s + a * KD, q.data()));
}
struct Out {
  std::vector<uint16_t> mixed, out, to;
  std::vector<float> g;
};
struct Setup {
  std::vector<float> small, state;   // of two requests
  std::vector<uint16_t> kept;
};
struct Run {
  uint32_t first, rows, request, write;
};
}  // namespace delta

// `scan`: the walk's binary, a head in `pieces` work-groups of its value rows.
void walked(Dev& dv, const std::string& scan, uint32_t pieces) {
  using namespace delta;
  Setup su;
  su.small = normal(size_t(CH) * 4, 0.5f);
  for (uint32_t h = 0; h < H; ++h) su.small.push_back(-std::exp(0.5f + 0.1f * float(h)));
  for (uint32_t h = 0; h < H; ++h) su.small.push_back(-4.0f + 0.2f * float(h));
  for (const float v : normal(H * VD, 0.2f)) su.small.push_back(1.0f + v);
  su.state = normal(size_t(2) * H * VD * KD, 0.3f);
  su.kept = normal16(size_t(2) * 3 * CH, 1.0f);
  const std::vector<float> y = normal(size_t(12) * YN, 1.0f), gates = normal(size_t(12) * GN, 1.0f);

  // `ids[i]`: which of the twelve random rows stands at place i
  const auto run = [&](const std::vector<RowWords>& words, const std::vector<Run>& runs, const std::vector<uint32_t>& ids,
                       const std::vector<uint8_t>* path, Setup& s) {
    const uint32_t n = uint32_t(words.size());
    std::vector<float> yy, gg;
    for (const uint32_t i : ids) {
      yy.insert(yy.end(), y.begin() + size_t(i) * YN, y.begin() + size_t(i + 1) * YN);
      gg.insert(gg.end(), gates.begin() + size_t(i) * GN, gates.begin() + size_t(i + 1) * GN);
    }
    const l0::Mem w = dv.up(words), r = dv.up(runs), ym = dv.up(yy), gm = dv.up(gg), sm = dv.up(s.small), kept = dv.up(s.kept),
                  state = dv.up(s.state), raw = dv.zeros(size_t(n) * CH * 2), mixed = dv.zeros(size_t(n) * H * RN * 2),
                  g = dv.zeros(size_t(n) * H * 16), out = dv.zeros(size_t(n) * H * VD * 2), to = dv.zeros(size_t(n) * H * VD * 2);
    dv.go(kName, "delta_product_rows", H, n, {p(w), p(ym), p(gm), p(sm), p(kept), p(raw), p(mixed), p(g)});
    const uint32_t nr = uint32_t(runs.size());
    if (!path) {
      dv.go(scan, "delta_product_scan", H * pieces, nr, {p(w), p(r), none(), p(mixed), p(g), p(state), p(out)});
      dv.go(kName, "delta_product_out", H, n, {p(out), p(ym), p(sm), p(to)});
      if (runs[0].write) dv.go(kName, "delta_product_tail", (CH + 255) / 256, nr, {p(w), p(r), none(), p(raw), p(kept)});
    } else {
      const l0::Mem pm = dv.up(*path);
      dv.go(scan, "delta_product_scan", H * pieces, nr, {p(w), p(r), p(pm), p(mixed), p(g), p(state), none()});
      dv.go(kName, "delta_product_tail", (CH + 255) / 256, nr, {p(w), p(r), p(pm), p(raw), p(kept)});
    }
    s.state = dv.rd<float>(state, s.state.size());
    s.kept = dv.rd<uint16_t>(kept, s.kept.size());
    return Out{dv.rd<uint16_t>(mixed, size_t(n) * H * RN), dv.rd<uint16_t>(out, size_t(n) * H * VD),
               dv.rd<uint16_t>(to, size_t(n) * H * VD), dv.rd<float>(g, size_t(n) * H * 4)};
  };
  // rows [first, first + n) of a request, one behind the other
  const auto chain = [](std::vector<RowWords>& words, uint32_t request, uint32_t n) {
    const uint32_t first = uint32_t(words.size());
    for (uint32_t i = 0; i < n; ++i) {
      RowWords w;
      w.request = request;
      w.parent = i ? first + i - 1 : RowWords::kNone;
      for (uint32_t b = 0; b < 3; ++b) w.back[b] = i > b ? first + i - 1 - b : RowWords::kKept | (2 - (b - i));
      words.push_back(w);
    }
  };

  // two requests, seven rows and five
  std::vector<RowWords> words;
  chain(words, 1, 7);
  chain(words, 0, 5);
  std::vector<uint32_t> ids(12);
  std::iota(ids.begin(), ids.end(), 0u);
  Setup s = su;
  const Out got = run(words, {{0, 7, 1, 1}, {7, 5, 0, 1}}, ids, nullptr, s);

  const float* const neg_a = su.small.data() + size_t(CH) * 4;
  int worst = 0;
  std::vector<uint16_t> tails = su.kept;
  const auto input = [&](uint32_t request, uint32_t first, int m, uint32_t c) {   // row m of a request's, before its first: kept
    return m < 0 ? su.kept[(size_t(request) * 3 + 3 + m) * CH + c] : f32_to_bf16(y[size_t(first + m) * YN + c]);
  };
  for (const auto& [request, first, n] : {std::tuple{1u, 0u, 7}, std::tuple{0u, 7u, 5}}) {
    for (int m = 0; m < n; ++m) {
      std::vector<float> mix(CH);
      for (uint32_t c = 0; c < CH; ++c) {
        float acc = 0;
        for (int j = 0; j < 4; ++j) acc += bf16_to_f32(input(request, first, m - 3 + j, c)) * su.small[size_t(c) * 4 + j];
        mix[c] = rf(acc / (1.0f + std::exp(-acc)));
      }
      for (uint32_t h = 0; h < H; ++h) {
        const uint16_t* r = got.mixed.data() + (size_t(first + m) * H + h) * RN;
        const auto unit = [&](const float* v, const uint16_t* at) {
          double len = 0;
          for (uint32_t i = 0; i < KD; ++i) len += double(v[i]) * v[i];
          for (uint32_t i = 0; i < KD; ++i)
            worst = std::max(worst, ulps16(f32_to_bf16(float(v[i] / std::sqrt(len + 1e-6))), at[i]));
        };
        unit(&mix[h * KD], r);
        for (uint32_t u = 0; u < U; ++u) unit(&mix[H * KD + (h * U + u) * KD], r + (1 + u) * KD);
        for (uint32_t i = 0; i < U * VD; ++i)
          worst = std::max(worst, ulps16(f32_to_bf16(mix[H * (1 + U) * KD + h * U * VD + i]), r[(1 + U) * KD + i]));
        const float* g = got.g.data() + (size_t(first + m) * H + h) * 4;
        const float* raw = gates.data() + size_t(first + m) * GN;
        const double t = double(raw[h]) + neg_a[H + h];
        CHECK_NEAR(g[0], std::exp(double(neg_a[h]) * std::log1p(std::exp(t))), 3e-6);
        for (uint32_t u = 0; u < U; ++u) CHECK_NEAR(g[1 + u], 1.0 / (1.0 + std::exp(-double(raw[H + h * U + u]))), 3e-7);
      }
    }
    for (int j = 0; j < 3; ++j)
      for (uint32_t c = 0; c < CH; ++c) tails[(size_t(request) * 3 + j) * CH + c] = input(request, first, n - 3 + j, c);
  }
  CHECK(worst <= 1);
  same("the kept rows", s.kept, tails);
  // the walk, from the card's own keys and gates
  std::vector<float> state = su.state;
  std::vector<uint16_t> out(got.out.size());
  for (const auto& [request, first, n] : {std::tuple{1u, 0u, 7u}, std::tuple{0u, 7u, 5u}})
    for (uint32_t m = first; m < first + n; ++m)
      for (uint32_t h = 0; h < H; ++h)
        token(state.data() + (size_t(request) * H + h) * VD * KD, got.mixed.data() + (size_t(m) * H + h) * RN,
              got.g.data() + (size_t(m) * H + h) * 4, out.data() + (size_t(m) * H + h) * VD);
  same("the walk's rows", got.out, out);
  same("the state", s.state, state);
  double off = 0;
  for (uint32_t m = 0; m < 12; ++m)
    for (uint32_t h = 0; h < H; ++h) {
      std::vector<double> v(VD);
      double ss = 0;
      for (uint32_t i = 0; i < VD; ++i) {
        const double gate = y[size_t(m) * YN + CH + h * VD + i];
        v[i] = bf16_to_f32(out[(size_t(m) * H + h) * VD + i]) * gate / (1 + std::exp(-gate));
        ss += v[i] * v[i];
      }
      for (uint32_t i = 0; i < VD; ++i) {
        const double want = v[i] / std::sqrt(ss / VD + 1e-5) * su.small[size_t(CH) * 4 + 2 * H + h * VD + i];
        off = std::max(off, double(ulps16(got.to[(size_t(m) * H + h) * VD + i], f32_to_bf16(float(want)))));
      }
    }
  CHECK(off <= 1);

  // a tree of request 0: 0 - 1 - 2, 0 - 3 - 4, 5 beside 0; each row the bits of its branch walked alone
  const std::vector<int> parent{-1, 0, 1, 0, 3, -1};
  std::vector<RowWords> tree;
  for (const int up : parent) {
    RowWords w;
    w.parent = up < 0 ? RowWords::kNone : uint32_t(up);
    int at = up, kept = 2;
    for (uint32_t& b : w.back) {
      b = at >= 0 ? uint32_t(at) : RowWords::kKept | uint32_t(kept--);
      if (at >= 0) at = parent[at];
    }
    tree.push_back(w);
  }
  ids.resize(parent.size());
  Setup ts = su;
  const Out all = run(tree, {{0, 6, 0, 0}}, ids, nullptr, ts);
  same("a tree leaves the state", ts.state, su.state);
  for (const std::vector<uint32_t>& branch : {std::vector<uint32_t>{0, 1, 2}, {0, 3, 4}, {5}}) {
    std::vector<RowWords> line;
    chain(line, 0, uint32_t(branch.size()));
    Setup ls = su;
    const Out one = run(line, {{0, uint32_t(branch.size()), 0, 1}}, branch, nullptr, ls);
    for (size_t i = 0; i < branch.size(); ++i)
      same("a tree's row", std::vector<uint16_t>(all.to.begin() + branch[i] * H * VD, all.to.begin() + (branch[i] + 1) * H * VD),
           std::vector<uint16_t>(one.to.begin() + i * H * VD, one.to.begin() + (i + 1) * H * VD));
    std::vector<uint8_t> path(64);
    std::copy(branch.begin(), branch.end(), path.begin());
    Setup ks = su;
    run(tree, {{0, uint32_t(branch.size()), 0, 1}}, ids, &path, ks);
    same("the state kept of a tree", ks.state, ls.state);
    same("the rows kept of a tree", ks.kept, ls.kept);
  }
  std::printf("delta, a head in %u: the walk bitwise over two requests, a tree and what is kept of it; the convolution within %d bf16 step\n",
              pieces, worst);
}

namespace delta {
constexpr double kBar = 1.5e-5;   // how far a row, beyond its rounding, and a state may be off fp64's
// How a prompt's rows go through the state: product.cl's walk, one behind the other, a head in `pieces` work-groups; or
// product_blocks.cl's.
struct Walk {
  std::string scan{};   // the first's binary; empty: the second
  uint32_t pieces = 1;
  std::string name() const { return scan.empty() ? "in blocks" : "a head in " + std::to_string(pieces); }
};
constexpr const char* kBlocksName = "delta_product_blocks_H12_KD128_VD64_U3_C16";
constexpr uint32_t kTokens = 16, kUpdates = U * kTokens, kMade = (kUpdates + kTokens) * kUpdates;
// A chunk's tables.
struct Tables {
  std::vector<RowWords> words;
  std::vector<mqb::blocks::RunWords> runs;
  std::vector<mqb::blocks::BlockWords> blocks;
  std::vector<mqb::blocks::BlockSpan> spans;
  // `n` rows more of `request`, from position `pos` on
  void add(uint32_t request, uint32_t pos, uint32_t n, bool write = true) {
    const uint32_t row0 = uint32_t(words.size());
    words.resize(row0 + n);
    mqb::blocks::chain_words(words, row0, n, request, pos, 0);
    runs.push_back({row0, n, request, write});
    spans.push_back(mqb::blocks::run_blocks(blocks, runs.back(), uint32_t(runs.size() - 1), pos, kTokens));
  }
};
// What the blocks' first launch made, where they are walked in blocks.
std::vector<float> walk(Dev& dv, const Walk& by, const Tables& t, const l0::Mem& mixed, const l0::Mem& g, const l0::Mem& state,
                        const l0::Mem* out, bool made_back = false) {
  const l0::Mem runs = dv.up(t.runs);
  const uint32_t n = uint32_t(t.runs.size());
  const PtrArg to = out ? p(*out) : none();
  if (!by.scan.empty()) {
    const l0::Mem words = dv.up(t.words);
    dv.go(by.scan, "delta_product_scan", H * by.pieces, n, {p(words), p(runs), none(), p(mixed), p(g), p(state), to});
    return {};
  }
  const l0::Mem blocks = dv.up(t.blocks), spans = dv.up(t.spans);
  const std::vector<float> dirt(std::max<size_t>(t.blocks.size(), 1) * H * kMade, 7.0f);   // the first launch writes every word
  const l0::Mem made = dv.up(dirt);
  if (!t.blocks.empty()) dv.go(kBlocksName, "delta_product_blocks", H, uint32_t(t.blocks.size()), {p(blocks), p(mixed), p(g), p(made)});
  dv.go(kBlocksName, "delta_product_walk", H * 4, n, {p(runs), p(spans), p(blocks), p(mixed), p(g), p(made), p(state), to});
  return made_back ? dv.rd<float>(made, dirt.size()) : std::vector<float>{};
}
}  // namespace delta

// How far `got` is from `want`, over the length of `want`; of bf16 values only what their rounding does not explain.
double off_by(std::span<const float> got, std::span<const double> want, bool bf16) {
  double off = 0, all = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double half = bf16 && got[i] != 0 ? std::ldexp(1.0, std::ilogb(got[i]) - 8) : 0.0;
    const double e = std::max(0.0, std::abs(got[i] - want[i]) - half);
    off += e * e, all += want[i] * want[i];
  }
  return std::sqrt(off / all);
}

namespace delta {
// The worst a row and a head's state are off fp64's, which takes the rows one behind the other.
struct Off {
  double row = 0, state = 0;
};
// `n` rows of a request from their first one's `mixed` and `g` on, from the states `start` [H][VD][KD] on: `state` and `out`
// [n][H][VD] as a card made them.
Off off_exact(uint32_t n, const uint16_t* mixed, const float* g, const float* start, const float* state, const uint16_t* out) {
  Off off;
  for (uint32_t h = 0; h < H; ++h) {
    const size_t at = size_t(h) * VD * KD;
    std::vector<double> s(start + at, start + at + VD * KD);
    const auto dot64 = [&](uint32_t a, const uint16_t* k) {
      double sum = 0;
      for (uint32_t i = 0; i < KD; ++i) sum += s[a * KD + i] * bf16_to_f32(k[i]);
      return sum;
    };
    for (uint32_t m = 0; m < n; ++m) {
      const uint16_t* const row = mixed + (size_t(m) * H + h) * RN;
      const float* const gate = g + (size_t(m) * H + h) * 4;
      for (double& x : s) x *= gate[0];
      for (uint32_t u = 0; u < U; ++u)
        for (uint32_t a = 0; a < VD; ++a) {
          const uint16_t* const k = row + (1 + u) * KD;
          const double e = (bf16_to_f32(row[(1 + U) * KD + u * VD + a]) - dot64(a, k)) * gate[1 + u];
          for (uint32_t i = 0; i < KD; ++i) s[a * KD + i] += e * bf16_to_f32(k[i]);
        }
      std::array<double, VD> want;
      std::array<float, VD> got;
      for (uint32_t a = 0; a < VD; ++a) {
        want[a] = dot64(a, row) / std::sqrt(128.0);
        got[a] = bf16_to_f32(out[(size_t(m) * H + h) * VD + a]);
      }
      off.row = std::max(off.row, off_by(got, want, true));
    }
    off.state = std::max(off.state, off_by({state + at, VD * KD}, s, false));
  }
  return off;
}

// `n` rows [n][H][RN]: a query and keys of length 1, values; and their gates [n][H][4].
std::pair<std::vector<uint16_t>, std::vector<float>> made_up(uint32_t n) {
  std::vector<float> v = normal(size_t(n) * H * RN, 1.0f), g;
  for (size_t at = 0; at < v.size(); at += RN)
    for (uint32_t k = 0; k <= U; ++k) {
      const std::span<float> key{v.data() + at + k * KD, KD};
      const float len = std::sqrt(std::inner_product(key.begin(), key.end(), key.begin(), 0.0f));
      for (float& x : key) x /= len;
    }
  std::uniform_real_distribution<float> part(0.0f, 1.0f);
  for (size_t i = 0; i < size_t(n) * H; ++i)
    for (const float x : {i % 97 == 5 ? 0.0f : 1.0f - 0.1f * part(rng), part(rng), part(rng), part(rng)}) g.push_back(x);   // a decay may be 0
  std::vector<uint16_t> mixed(v.size());
  std::ranges::transform(v, mixed.begin(), [](float x) { return f32_to_bf16(x); });
  return {std::move(mixed), std::move(g)};
}
}  // namespace delta

// Two prompts' rows through their states as a prompt pass sends them. One goes on from position 1,003, in the middle of a
// block, the other from 64.
void prompt_walked(Dev& dv, const delta::Walk& by) {
  using namespace delta;
  constexpr std::array<uint32_t, 2> kPos{1003, 64}, kRows{530, 200};
  std::array<std::vector<uint16_t>, 2> mixed;
  std::array<std::vector<float>, 2> g;
  for (uint32_t r = 0; r < 2; ++r) std::tie(mixed[r], g[r]) = made_up(kRows[r]);
  const std::vector<float> start = normal(size_t(2) * H * VD * KD, 0.3f);

  struct Piece {
    uint32_t request, first, rows;   // of its prompt's rows
  };
  struct Read {
    std::array<std::vector<uint16_t>, 2> rows;
    std::vector<float> state;
  };
  // the prompts read in these calls, each the pieces that lie side by side in it
  const auto read = [&](const std::vector<std::vector<Piece>>& calls) {
    Read got;
    for (uint32_t r = 0; r < 2; ++r) got.rows[r].resize(size_t(kRows[r]) * H * VD);
    const l0::Mem state = dv.up(start);
    for (const std::vector<Piece>& call : calls) {
      Tables t;
      std::vector<uint16_t> m;
      std::vector<float> gates;
      for (const Piece& c : call) {
        t.add(c.request, kPos[c.request] + c.first, c.rows);
        m.append_range(std::span(mixed[c.request]).subspan(size_t(c.first) * H * RN, size_t(c.rows) * H * RN));
        gates.append_range(std::span(g[c.request]).subspan(size_t(c.first) * H * 4, size_t(c.rows) * H * 4));
      }
      const l0::Mem mm = dv.up(m), gm = dv.up(gates), to = dv.zeros(t.words.size() * H * VD * 2);
      walk(dv, by, t, mm, gm, state, &to);
      const std::vector<uint16_t> rows = dv.rd<uint16_t>(to, t.words.size() * H * VD);
      for (size_t i = 0; i < call.size(); ++i)
        std::copy_n(rows.begin() + size_t(t.runs[i].row0) * H * VD, size_t(call[i].rows) * H * VD,
                    got.rows[call[i].request].begin() + size_t(call[i].first) * H * VD);
    }
    got.state = dv.rd<float>(state, start.size());
    return got;
  };

  const Read whole = read({{{0, 0, kRows[0]}}, {{1, 0, kRows[1]}}});
  Off worst;
  for (uint32_t r = 0; r < 2; ++r) {
    const size_t at = size_t(r) * H * VD * KD;
    const Off off = off_exact(kRows[r], mixed[r].data(), g[r].data(), start.data() + at, whole.state.data() + at, whole.rows[r].data());
    worst = {std::max(worst.row, off.row), std::max(worst.state, off.state)};
  }
  std::printf("a prompt's rows through the state, %s, against fp64: a row off by %.2g beyond its rounding, a state by %.2g\n",
              by.name().c_str(), worst.row, worst.state);
  CHECK(worst.row <= kBar && worst.state <= kBar);

  const auto alike = [&](const char* what, const std::vector<std::vector<Piece>>& calls, const Read& want) {
    const Read got = read(calls);
    for (uint32_t r = 0; r < 2; ++r) same(what, got.rows[r], want.rows[r]);
    same(what, got.state, want.state);
  };
  // cuts on multiples of 16 positions: 1,008, 1,024, 1,072 and 1,520; 80 and 208
  alike("a prompt cut between blocks", {{{0, 0, 5}}, {{0, 5, 16}}, {{0, 21, 48}}, {{0, 69, 448}}, {{0, 517, 13}}, {{1, 0, 16}}, {{1, 16, 128}}, {{1, 144, 56}}},
        whole);
  alike("two prompts side by side", {{{1, 0, 200}, {0, 0, 530}}}, whole);
  alike("cut prompts side by side", {{{0, 0, 5}, {1, 0, 144}}, {{1, 144, 56}, {0, 5, 512}}, {{0, 517, 13}}}, whole);
  // the state kept one id before a prompt's end parts the last block there, of one row or more: a prompt that goes on from it
  // reads what the one that kept it read
  const Read cold = read({{{0, 0, 529}}, {{0, 529, 1}}, {{1, 0, 199}}, {{1, 199, 1}}});
  alike("a prompt from the state one id before its end", {{{0, 0, 69}, {1, 0, 80}}, {{1, 80, 119}, {0, 69, 460}}, {{0, 529, 1}, {1, 199, 1}}}, cold);
  std::printf("  the same bits cut between blocks, beside another prompt, and behind a state kept one id before the end\n");
}

// 8,192 rows of a prompt as the model's layers 0 and 11 hand them over (card 0 of two), from an empty state: `rows` holds a
// layer's keys and values, its gates, and what fp64 makes of them, the rows rounded to bf16, the states to fp32.
void real_rows(Dev& dv, const delta::Walk& by) {
  using namespace delta;
  constexpr uint32_t kRows = 8192;
  const auto of = [&]<class T>(const std::string& name, size_t n, T) {
    std::vector<T> v(n);
    std::ifstream f(rows_dir + "/" + name, std::ios::binary);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(T)));
    CHECK(f && f.peek() == EOF);
    return v;
  };
  for (const char* layer : {"0", "11"}) {
    const std::string name = layer;
    const std::vector<uint16_t> want = of(name + ".out", size_t(kRows) * H * VD, uint16_t{});
    const l0::Mem mixed = dv.up(of(name + ".mixed", size_t(kRows) * H * RN, uint16_t{})), g = dv.up(of(name + ".gates", size_t(kRows) * H * 4, 0.0f)),
                  state = dv.zeros(size_t(H) * VD * KD * 4), out = dv.zeros(want.size() * 2);
    std::array<double, 2> off{};
    for (uint32_t from = 0, i = 0; const uint32_t to : {2048u, kRows}) {
      Tables t;
      t.words.resize(from);   // the rows are counted from the first one of all
      t.add(0, from, to - from);
      walk(dv, by, t, mixed, g, state, &out);
      const std::vector<float> got = dv.rd<float>(state, size_t(H) * VD * KD), s = of(name + ".state" + std::to_string(to), got.size(), 0.0f);
      const std::vector<double> exact(s.begin(), s.end());
      for (uint32_t h = 0; h < H; ++h) {
        const size_t at = size_t(h) * VD * KD;
        off[i] = std::max(off[i], off_by(std::span(got).subspan(at, VD * KD), std::span(exact).subspan(at, VD * KD), false));
      }
      from = to, ++i;
    }
    const std::vector<uint16_t> got = dv.rd<uint16_t>(out, want.size());
    size_t differ = 0;
    double worst = 0;
    for (size_t at = 0; at < want.size(); at += VD) {
      std::array<float, VD> row;
      std::array<double, VD> exact;
      for (uint32_t a = 0; a < VD; ++a) {
        differ += got[at + a] != want[at + a];
        row[a] = bf16_to_f32(got[at + a]), exact[a] = bf16_to_f32(want[at + a]);
      }
      if (std::ranges::any_of(exact, [](double x) { return x != 0; })) worst = std::max(worst, off_by(row, exact, false));
    }
    std::printf("  layer %s's rows, %s: the state off fp64's by %.2g after 2,048 rows and %.2g after 8,192; %.3f %% of the rows' words"
                " differ, a row by %.2g at most\n", layer, by.name().c_str(), off[0], off[1], 100.0 * double(differ) / double(want.size()), worst);
    CHECK(off[0] <= 1.5e-5 && off[1] <= 1.5e-5 && 1000 * differ <= 3 * want.size() && worst <= 4.5e-3);   // a row's: its rounding
  }
}

void deltas(Dev& dv) {
  using namespace delta;
  const bool real = std::filesystem::exists(rows_dir + "/0.mixed");
  if (!real) std::printf("  no rows of a real prompt here\n");
  walked(dv, kName, 1);
  prompt_walked(dv, {kName, 1});
  if (real) real_rows(dv, {kName, 1});
  for (uint32_t pieces = 2; pieces <= VD / 4; pieces *= 2)   // the binary of a build that cuts a head (mqb/blocks/delta_product.h)
    if (const std::string cut = std::string(kName) + "_R" + std::to_string(VD / pieces); std::filesystem::exists(kernels::path(cut))) {
      walked(dv, cut, pieces), prompt_walked(dv, {cut, pieces});
      if (real) real_rows(dv, {cut, pieces});
    }
}

// Runs that begin at position 11, in the middle of a block, side by side, each a request's: in blocks against fp64.
void short_runs(Dev& dv, std::span<const uint32_t> runs) {
  using namespace delta;
  Tables t;
  for (const uint32_t n : runs) t.add(uint32_t(t.runs.size()), 11, n);
  const size_t rows = t.words.size(), one = size_t(H) * VD * KD;
  const auto [mixed, g] = made_up(uint32_t(rows));
  const std::vector<float> start = normal(runs.size() * one, 0.3f);
  const l0::Mem mm = dv.up(mixed), gm = dv.up(g), sm = dv.up(start), om = dv.zeros(rows * H * VD * 2);
  const std::vector<float> made = walk(dv, {}, t, mm, gm, sm, &om, true), state = dv.rd<float>(sm, start.size());
  const std::vector<uint16_t> out = dv.rd<uint16_t>(om, rows * H * VD);
  for (size_t i = 0; i < runs.size(); ++i) {
    if (runs[i] == 0) {   // its state stays
      CHECK(std::equal(state.begin() + i * one, state.begin() + (i + 1) * one, start.begin() + i * one));
      continue;
    }
    const size_t at = size_t(t.runs[i].row0) * H;
    const Off off = off_exact(runs[i], mixed.data() + at * RN, g.data() + at * 4, start.data() + i * one, state.data() + i * one, out.data() + at * VD);
    std::printf("  a run of %u rows in blocks: a row off fp64's by %.2g beyond its rounding, a state by %.2g\n", runs[i], off.row, off.state);
    CHECK(off.row <= kBar && off.state <= kBar);
  }
  // the words of no update are 0: over the diagonals, and past a block's tokens
  for (size_t b = 0; b < t.blocks.size() * H; ++b) {
    const uint32_t n = t.blocks[b / H].rows;
    for (uint32_t r = 0; r < kUpdates + kTokens; ++r)
      for (uint32_t c = 0; c < kUpdates; ++c) {
        const float v = made[b * kMade + r * kUpdates + c];
        const bool there = r < kUpdates ? r < U * n && c <= r : r - kUpdates < n && c < U * (r - kUpdates + 1);
        CHECK(there ? r != c || v == 1.0f : v == 0.0f);
      }
  }
}
void delta_blocks(Dev& dv) {
  using namespace delta;
  short_runs(dv, std::array{5u});
  short_runs(dv, std::array{1u, 5u, 0u, 16u, 17u, 40u});
  const auto [mixed, g] = made_up(79);
  const std::vector<float> start = normal(size_t(6) * H * VD * KD, 0.3f);
  // nobody reads the rows, and a run that leaves its state
  Tables quiet;
  quiet.add(0, 11, 40, false), quiet.add(1, 11, 39);
  const l0::Mem mm = dv.up(mixed), gm = dv.up(g), state = dv.up(start), out = dv.zeros(size_t(79) * H * VD * 2), again = dv.up(start);
  walk(dv, {}, quiet, mm, gm, state, nullptr), walk(dv, {}, quiet, mm, gm, again, &out);
  const std::vector<float> left = dv.rd<float>(state, start.size());
  same("a walk whose rows nobody reads", left, dv.rd<float>(again, start.size()));
  const size_t one = size_t(H) * VD * KD;
  CHECK(std::equal(left.begin(), left.begin() + one, start.begin()) && !std::equal(left.begin() + one, left.begin() + 2 * one, start.begin() + one) &&
        std::equal(left.begin() + 2 * one, left.end(), start.begin() + 2 * one));
  // a row does not read those behind it in its block
  Tables eight, sixteen;
  eight.add(0, 0, 8), sixteen.add(0, 0, 16);
  const l0::Mem few = dv.zeros(size_t(16) * H * VD * 2), all = dv.zeros(size_t(16) * H * VD * 2), s8 = dv.up(start), s16 = dv.up(start);
  walk(dv, {}, eight, mm, gm, s8, &few), walk(dv, {}, sixteen, mm, gm, s16, &all);
  same("eight rows, alone and in front of eight more", dv.rd<uint16_t>(few, size_t(8) * H * VD), dv.rd<uint16_t>(all, size_t(8) * H * VD));
  std::printf("  a state that is not written, rows nobody reads, a row whatever follows it in its block\n");
  prompt_walked(dv, {});
  if (std::filesystem::exists(rows_dir + "/0.mixed")) real_rows(dv, {});
}

// ---- 4. the token attention ----------------------------------------------------------------------------------------
namespace token_at {
constexpr uint32_t QH = 16, HD = 256, IH = 4, ID = 128, TOP = 2048, YN = QH * HD + 2 * HD, KW = 144, LIST = TOP + 16,
                   PAGE = 2048;
constexpr const char* kName = "sparse_attention_tokens_fp8";
}  // namespace token_at

void token_attention(Dev& dv) {
  using namespace token_at;
  constexpr uint32_t kPages = 6, kCap = kPages * PAGE;
  // request 0 holds 9,000 positions on five pages in no order, request 1 has 700 on the sixth
  const std::vector<uint32_t> pages{4, 0, 5, 2, 1, 3};
  const uint32_t len[2] = {9000, 700}, first_page[2] = {0, 5};
  const l0::Mem pm = dv.up(pages), kv = dv.zeros(size_t(kCap) * 2 * HD), kvs = dv.zeros(size_t(kCap) * 4),
                keys = dv.zeros(size_t(kCap) * ID), ks = dv.zeros(kCap);
  std::vector<float> norm = normal(2 * ID, 0.2f);
  for (uint32_t i = 0; i < ID; ++i) norm[i] += 1.0f;
  const l0::Mem nm = dv.up(norm);

  std::map<std::pair<uint32_t, uint32_t>, std::vector<float>> k_of, v_of;   // what the pool holds, decoded by the twin
  const auto store = [&](const std::vector<RowWords>& words, std::vector<float> y, const std::vector<float>& kw, const std::vector<float>& iq,
                         bool check) {
    const uint32_t n = uint32_t(words.size());
    struct Asked {
      l0::Mem q, iq, iw;
    } a{dv.zeros(size_t(n) * QH * HD * 2), dv.zeros(size_t(n) * IH * ID * 2), dv.zeros(size_t(n) * IH * 4)};
    const l0::Mem w = dv.up(words), ym = dv.up(y), km = dv.up(kw), im = dv.up(iq);
    dv.go(kName, "sparse_attention_tokens_store", 1, n, {p(w), p(pm), p(ym), p(km), p(im), p(nm), p(kv), p(kvs), p(keys), p(ks), p(a.q), p(a.iq), p(a.iw)});
    for (uint32_t m = 0; m < n; ++m)
      for (uint32_t half = 0; half < 2; ++half) {
        std::vector<float> row(HD);
        for (uint32_t g = 0; g < 2; ++g) {
          float top = 0;
          const float* from = y.data() + size_t(m) * YN + QH * HD + half * HD + g * 128;
          for (uint32_t i = 0; i < 128; ++i) top = std::fmax(top, std::fabs(rf(from[i])));
          const float scale = common::fp8_row_scale(top);
          for (uint32_t i = 0; i < 128; ++i) row[g * 128 + i] = common::fp8_over(rf(from[i]), scale) * scale;
        }
        (half ? v_of : k_of)[{words[m].request, words[m].pos}] = row;
      }
    if (check) {
      const std::vector<uint8_t> codes = dv.rd<uint8_t>(kv, size_t(kCap) * 2 * HD), scales = dv.rd<uint8_t>(kvs, size_t(kCap) * 4);
      for (uint32_t m = 0; m < n; ++m) {
        const size_t at = size_t(pages[words[m].pages + words[m].pos / PAGE]) * PAGE + words[m].pos % PAGE;
        for (uint32_t i = 0; i < 2 * HD; ++i) {
          const float got = common::expert_fp_block_f32(common::ExpertFpFormat::Mxfp8, codes[at * 2 * HD + i], scales[at * 4 + i / 128]);
          const auto& kept = i < HD ? k_of : v_of;
          CHECK_EQ(got, kept.at({words[m].request, words[m].pos})[i % HD]);
        }
      }
      const std::vector<uint16_t> q = dv.rd<uint16_t>(a.q, size_t(n) * QH * HD), qi = dv.rd<uint16_t>(a.iq, size_t(n) * IH * ID);
      const std::vector<float> qw = dv.rd<float>(a.iw, size_t(n) * IH);
      for (uint32_t m = 0; m < n; ++m) {
        for (uint32_t i = 0; i < QH * HD; ++i) CHECK_EQ(q[size_t(m) * QH * HD + i], f32_to_bf16(y[size_t(m) * YN + i]));
        for (uint32_t h = 0; h < IH; ++h) {
          CHECK_EQ(qw[m * IH + h], rf(kw[size_t(m) * KW + ID + h]) * 0.044194173824159216f);
          float top = 0;
          const float* from = iq.data() + (size_t(m) * IH + h) * ID;
          for (uint32_t i = 0; i < ID; ++i) top = std::fmax(top, std::fabs(rf(from[i])));
          const float scale = common::fp8_row_scale(top);
          for (uint32_t i = 0; i < ID; ++i)
            CHECK_EQ(bf16_to_f32(qi[(size_t(m) * IH + h) * ID + i]), common::fp8_over(rf(from[i]), scale) * scale);
        }
      }
    }
    return a;
  };
  const auto row_at = [&](uint32_t request, uint32_t pos) {
    RowWords w;
    w.request = request;
    w.pos = pos;
    w.seen = pos + 1;
    w.pages = first_page[request];
    return w;
  };
  // the keys of a few hundred texts, so that many positions score the same
  const std::vector<float> texts = normal(size_t(300) * KW, 1.0f);
  for (uint32_t request = 0; request < 2; ++request)
    for (uint32_t at = 0; at < len[request]; at += 500) {
      std::vector<RowWords> words;
      const uint32_t n = std::min(500u, len[request] - at);
      std::vector<float> kw(size_t(n) * KW);
      for (uint32_t i = 0; i < n; ++i) {
        words.push_back(row_at(request, at + i));
        std::copy_n(texts.begin() + size_t(rng() % 300) * KW, KW, kw.begin() + size_t(i) * KW);
      }
      store(words, normal(size_t(n) * YN, 1.0f), kw, normal(size_t(n) * IH * ID, 1.0f), at == 0);
    }

  // the questions: twelve rows behind request 0's, the last four a tree's, and four of request 1
  std::vector<RowWords> words;
  for (uint32_t i = 0; i < 8; ++i) words.push_back(row_at(0, len[0] + i));
  for (uint32_t i = 0; i < 4; ++i) {   // siblings behind row 7
    RowWords w = row_at(0, len[0] + 8 + i);
    w.seen = len[0] + 8;
    w.mask[0] = 1u << i;
    words.push_back(w);
  }
  for (uint32_t i = 0; i < 4; ++i) words.push_back(row_at(1, len[1] + i));
  const uint32_t n = uint32_t(words.size()), stride = 12288;
  const std::vector<float> y = normal(size_t(n) * YN, 1.0f), iq = normal(size_t(n) * IH * ID, 1.0f);
  std::vector<float> kw = normal(size_t(n) * KW, 1.0f);
  struct Answer {
    std::vector<float> scores;
    std::vector<uint32_t> list;
    std::vector<uint16_t> out;
  };
  const auto ask = [&](uint32_t from, uint32_t rows, bool check) {
    const std::vector<RowWords> w(words.begin() + from, words.begin() + from + rows);
    const auto part = [&](const std::vector<float>& v, size_t each) {
      return std::vector<float>(v.begin() + from * each, v.begin() + (from + rows) * each);
    };
    const auto a = store(w, part(y, YN), part(kw, KW), part(iq, IH * ID), check);
    std::vector<uint32_t> groups;
    for (uint32_t i = 0; i < rows;) {
      uint32_t c = 1;
      while (i + c < rows && c < 16 && w[i + c].request == w[i].request) ++c;
      groups.insert(groups.end(), {i, c});
      i += c;
    }
    const l0::Mem wm = dv.up(w), gm = dv.up(groups), scores = dv.zeros(size_t(rows) * stride * 4), hist = dv.zeros(size_t(rows) * 3 * 2048 * 4),
                  counts = dv.zeros(size_t(rows) * (stride / 4096) * 8), list = dv.zeros(size_t(rows) * LIST * 4),
                  out = dv.zeros(size_t(rows) * QH * HD * 2);
    dv.go(kName, "sparse_attention_tokens_score", stride / 256, uint32_t(groups.size() / 2),
          {p(wm), p(pm), p(gm), p(a.iq), p(a.iw), p(keys), p(ks), p(scores), arg_val(stride), p(hist)});
    for (uint32_t pass = 0; pass < 3; ++pass)
      dv.go(kName, "sparse_attention_tokens_hist", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), arg_val(pass)});
    dv.go(kName, "sparse_attention_tokens_count", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts)});
    dv.go(kName, "sparse_attention_tokens_list", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts), p(list)});
    if (mqb::blocks::KernelSet kernels(dv.ctx, false); kernels.has(kName, "sparse_attention_tokens_pick")) {
      const l0::Mem again = dv.zeros(size_t(rows) * stride * 4), tops = dv.zeros(size_t(rows) * (stride / 8) * 4), picked = dv.zeros(size_t(rows) * LIST * 4);
      dv.go(kName, "sparse_attention_tokens_score_tops", stride / 256, uint32_t(groups.size() / 2),
            {p(wm), p(pm), p(gm), p(a.iq), p(a.iw), p(keys), p(ks), p(again), arg_val(stride), p(hist), p(tops)});
      dv.go(kName, "sparse_attention_tokens_pick", 1, rows, {p(wm), p(again), arg_val(stride), p(tops), p(picked)});
      same("the scores beside the largest of each eight", dv.rd<uint32_t>(again, size_t(rows) * stride), dv.rd<uint32_t>(scores, size_t(rows) * stride));
      same("the choice by the largest of each eight", dv.rd<uint32_t>(picked, size_t(rows) * LIST), dv.rd<uint32_t>(list, size_t(rows) * LIST));
    }
    dv.go(kName, "sparse_attention_tokens_read", 1, rows, {p(wm), p(pm), p(a.q), p(list), p(kv), p(kvs), p(out)});
    return Answer{dv.rd<float>(scores, size_t(rows) * stride), dv.rd<uint32_t>(list, size_t(rows) * LIST),
                  dv.rd<uint16_t>(out, size_t(rows) * QH * HD)};
  };
  const Answer all = ask(0, n, true);
  uint32_t ties = 0;
  double worst = 1.0;
  for (uint32_t m = 0; m < n; ++m) {
    const RowWords& w = words[m];
    const float* s = all.scores.data() + size_t(m) * stride;
    const uint32_t end = w.pos + 1;
    std::vector<uint32_t> seen;
    for (uint32_t at = 0; at < end; ++at)
      if (at < w.seen || (w.mask[0] >> (at - w.seen) & 1u)) seen.push_back(at);
    if (end > TOP) {
      for (uint32_t at = 0; at < end; ++at) CHECK_EQ(std::isinf(s[at]), !std::binary_search(seen.begin(), seen.end(), at));
      std::stable_sort(seen.begin(), seen.end(), [&](uint32_t a, uint32_t b) { return s[a] > s[b]; });
      ties += s[seen[TOP - 1]] == s[seen[TOP]];
      seen.resize(TOP);
      std::sort(seen.begin(), seen.end());
    }
    const uint32_t* list = all.list.data() + size_t(m) * LIST;
    CHECK_EQ(list[TOP], seen.size());
    same("the chosen positions", std::vector<uint32_t>(list, list + seen.size()), seen);
    for (uint32_t h = 0; h < QH; h += 5) {
      std::vector<double> e(seen.size());
      double top = -INFINITY, total = 0;
      for (size_t i = 0; i < seen.size(); ++i) {
        const std::vector<float>& k = k_of[{w.request, seen[i]}];
        for (uint32_t c = 0; c < HD; ++c) e[i] += double(rf(y[size_t(m) * YN + h * HD + c])) * k[c] / 16.0;
        top = std::max(top, e[i]);
      }
      std::vector<double> acc(HD);
      for (size_t i = 0; i < seen.size(); ++i) {
        const double pr = std::exp(e[i] - top);
        total += pr;
        const std::vector<float>& v = v_of[{w.request, seen[i]}];
        for (uint32_t c = 0; c < HD; ++c) acc[c] += pr * v[c];
      }
      std::vector<uint16_t> want(HD);
      for (uint32_t c = 0; c < HD; ++c) want[c] = f32_to_bf16(float(acc[c] / total));
      double ab = 0, aa = 0, bb = 0;
      for (uint32_t c = 0; c < HD; ++c) {
        const double a = acc[c] / total, b = bf16_to_f32(all.out[(size_t(m) * QH + h) * HD + c]);
        ab += a * b;
        aa += a * a;
        bb += b * b;
      }
      worst = std::min(worst, ab / std::sqrt(aa * bb));
    }
  }
  CHECK(ties > 0);
  CHECK(worst > 0.999);   // E4M3's own rounding of the output is most of it
  for (const auto& [from, rows] : {std::pair{0u, 1u}, std::pair{7u, 1u}, std::pair{3u, 5u}, std::pair{12u, 4u}}) {
    const Answer some = ask(from, rows, false);
    for (uint32_t m = 0; m < rows; ++m)
      same("a shorter list's row", std::vector<uint16_t>(some.out.begin() + size_t(m) * QH * HD, some.out.begin() + size_t(m + 1) * QH * HD),
           std::vector<uint16_t>(all.out.begin() + size_t(from + m) * QH * HD, all.out.begin() + size_t(from + m + 1) * QH * HD));
  }
  // the kept path of the tree: rows 7, 9 and 11 of the list, a run of five from row 7 on
  {
    const std::vector<uint32_t> runs{7, 3, 0, 0, 0, 0, 0, 0};
    std::vector<uint8_t> path(128);
    path[1] = 2, path[2] = 4;
    ask(0, n, false);   // the rows written again
    const l0::Mem wm = dv.up(words), rm = dv.up(runs), pp = dv.up(path);
    dv.go(kName, "sparse_attention_tokens_keep", 1, 2, {p(wm), p(pm), p(rm), p(pp), p(kv), p(kvs), p(keys), p(ks)});
    const std::vector<uint8_t> codes = dv.rd<uint8_t>(kv, size_t(kCap) * 2 * HD), scales = dv.rd<uint8_t>(kvs, size_t(kCap) * 4);
    for (uint32_t d = 0; d < 3; ++d) {
      const uint32_t pos = len[0] + 7 + d, from = len[0] + 7 + path[d];
      const size_t at = size_t(pages[pos / PAGE]) * PAGE + pos % PAGE;
      for (uint32_t i = 0; i < 2 * HD; ++i) {
        const auto& kept = i < HD ? k_of : v_of;
        CHECK_EQ(common::expert_fp_block_f32(common::ExpertFpFormat::Mxfp8, codes[at * 2 * HD + i], scales[at * 4 + i / 128]),
                 kept.at({0, from})[i % HD]);
      }
    }
  }
  std::printf("token attention: the host's choice from the scores (%u rows with a tie at the cut), cosine %.6f to fp64 at least\n", ties, worst);
}

// ---- the best ids ---------------------------------------------------------------------------------------------------
void best_ids(Dev& dv) {
  constexpr uint32_t V = 131072, M = 5;
  std::vector<float> logits = normal(size_t(M) * V, 3.0f);
  logits[size_t(2) * V + 70000] = logits[size_t(2) * V + 999] = 40.0f;   // the lower of two
  const l0::Mem l = dv.up(logits), parts = dv.zeros(size_t(M) * V / 1024 * 16), out = dv.zeros(M * 16);
  dv.go("head_rows_best_V131072", "head_rows_best_parts", V / 1024, M, {p(l), p(parts), arg_val(1u)});
  dv.go("head_rows_best_V131072", "head_rows_best_rows", 1, M, {p(parts), p(out), arg_val(V)});
  const std::vector<uint32_t> got = dv.rd<uint32_t>(out, M * 4);
  for (uint32_t m = 0; m < M; ++m) {
    const auto row = logits.begin() + size_t(m) * V;
    const auto best = std::max_element(row, row + V);
    CHECK_EQ(got[m], V + uint32_t(best - row));
    CHECK_EQ(std::bit_cast<float>(got[M + m]), *best);
    double s = 0;
    for (auto v = row; v < row + V; ++v) s += std::exp(double(*v) - *best);
    CHECK_NEAR(std::bit_cast<float>(got[2 * M + 2 * m + 1]) / s, 1.0, 1e-5);
  }
  std::printf("best ids: %u rows, the lower of two equal ones, the softmax's normaliser\n", M);
}

// ---- 5. and 6. the experts -----------------------------------------------------------------------------------------
void experts(Dev& dv) {
  constexpr uint32_t E = 512, T = 10, L = latent_ref::kHidden, I = latent_ref::kInter, IN = E + L, RW = 32, SETS = 16, PAIRS = SETS + 4 * 640;
  constexpr uint32_t kMats = 24;   // different ones; an expert e reads the pair e % kMats
  std::vector<ExpertFpMatrix> up, down;
  std::vector<l0::Mem> mem;
  std::vector<uint64_t> table(2 * E);
  for (uint32_t i = 0; i < kMats; ++i) {
    up.push_back(latent_ref::matrix(L, I, rng));
    down.push_back(latent_ref::matrix(I, L, rng));
    for (const ExpertFpMatrix* m : {&up.back(), &down.back()}) {
      mem.push_back(dv.up(m->words));
      for (uint32_t e = i; e < E; e += kMats) table[(m == &down.back() ? E : 0) + e] = reinterpret_cast<uint64_t>(mem.back().ptr());
    }
  }
  const l0::Mem tm = dv.up(table);
  constexpr uint32_t M = 23;
  std::vector<float> y = normal(size_t(M) * IN, 1.0f), bias = normal(E, 0.05f), norm = normal(L, 0.1f);
  for (float& v : norm) v += 1.0f;
  for (uint32_t m = 0; m < M; ++m)   // some experts many rows go to, and equal logits at the cut
    for (uint32_t e = 0; e < 14; ++e) y[size_t(m) * IN + e * 3] = 4.0f;
  bias[6] = bias[9];
  const l0::Mem ym = dv.up(y), bm = dv.up(bias), nm = dv.up(norm);

  struct Out {
    std::vector<uint16_t> x, inner, sum;
    std::vector<uint32_t> route, plan;
    std::vector<float> parts;
  };
  const auto run = [&](uint32_t rows) {
    const std::string k = "experts_latent_E512_T10_L768_I2048";
    const l0::Mem x = dv.zeros(size_t(rows) * L * 2), route = dv.zeros(rows * RW * 4), plan = dv.zeros((PAIRS + 640) * 4),
                  inner = dv.zeros(size_t(rows) * T * I * 2), parts = dv.zeros(size_t(rows) * T * L * 4), state = dv.zeros(4096),
                  sum = dv.zeros(size_t(rows) * L * 2);
    dv.go(k, "experts_latent_in", 1, rows, {p(ym), p(x)});
    dv.go(k, "experts_latent_route", 1, rows, {p(ym), p(bm), p(route)});
    dv.go(k, "experts_latent_plan", 1, rows, {p(route), p(plan)});
    dv.go(k, "experts_latent_up", I / 64, rows * T, {p(plan), p(x), p(tm), p(inner)});
    dv.go(k, "experts_latent_down", L / 32, rows * T, {p(plan), p(inner), PtrArg(tm.as<uint64_t>() + E), p(parts)});
    dv.go(k, "experts_latent_finish", 1, rows, {p(route), p(parts), none(), none(), p(state), arg_val(0u), arg_val(0u), p(nm), p(sum)});
    return Out{dv.rd<uint16_t>(x, size_t(rows) * L), dv.rd<uint16_t>(inner, size_t(rows) * T * I), dv.rd<uint16_t>(sum, size_t(rows) * L),
               dv.rd<uint32_t>(route, rows * RW), dv.rd<uint32_t>(plan, PAIRS + 640), dv.rd<float>(parts, size_t(rows) * T * L)};
  };
  const Out got = run(M);
  std::vector<uint16_t> x(size_t(M) * L);
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t c = 0; c < L; ++c) x[size_t(m) * L + c] = f32_to_bf16(y[size_t(m) * IN + E + c]);
  same("the experts' input", got.x, to_fp8(x));
  std::vector<uint32_t> order;   // the experts in the order they come up
  std::map<uint32_t, std::vector<uint32_t>> pairs;
  for (uint32_t m = 0; m < M; ++m) {
    std::vector<double> key(E);
    for (uint32_t e = 0; e < E; ++e) key[e] = float(1.0f / (1.0f + std::exp(-y[size_t(m) * IN + e]))) + bias[e];
    std::vector<uint32_t> ids(E);
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return key[a] > key[b]; });
    double sum = 0;
    for (uint32_t s = 0; s < T; ++s) sum += 1.0 / (1.0 + std::exp(-double(y[size_t(m) * IN + ids[s]])));
    for (uint32_t s = 0; s < T; ++s) {
      const uint32_t e = got.route[m * RW + s];
      CHECK_EQ(e, ids[s]);
      CHECK_NEAR(std::bit_cast<float>(got.route[m * RW + T + s]), 3.16 / (1.0 + std::exp(-double(y[size_t(m) * IN + e]))) / sum, 3e-7);
      if (pairs[e].empty()) order.push_back(e);
      pairs[e].push_back(m * T + s);
    }
  }
  CHECK_EQ(got.plan[0], order.size());
  uint32_t first = 0;
  for (size_t i = 0; i < order.size(); ++i) {
    const std::vector<uint32_t>& pr = pairs[order[i]];
    const uint32_t* s = got.plan.data() + SETS + 4 * i;
    CHECK(s[0] == order[i] && s[1] == first && s[2] == pr.size() && s[3] == 0);
    same("an expert's rows", std::vector<uint32_t>(got.plan.begin() + PAIRS + first, got.plan.begin() + PAIRS + first + pr.size()), pr);
    first += uint32_t(pr.size());
  }
  // every product, on the host's twin and on the CPU as it takes part
  std::vector<float> parts(got.parts.size());
  for (const uint32_t e : order)
    for (const uint32_t pair : pairs[e]) {
      const uint16_t* in = got.x.data() + size_t(pair / T) * L;
      if (pair < 3 * T)
        same("an inner row", std::vector<uint16_t>(got.inner.begin() + size_t(pair) * I, got.inner.begin() + size_t(pair + 1) * I),
             latent_ref::inner(up[e % kMats], in));
      mqb::experts::cpu::Job j;
      j.up = up[e % kMats].words.data();
      j.down = down[e % kMats].words.data();
      j.n = 1;
      j.x[0] = in;
      j.out[0] = parts.data() + size_t(pair) * L;
      model::mistral5::cpu_expert().run(&j, 1, nullptr, mqb::experts::cpu::Isa::Avx2);
    }
  same("the experts' sums", got.parts, parts);
  std::vector<uint16_t> want(size_t(M) * L);
  std::vector<float> total(size_t(M) * L);
  for (uint32_t m = 0; m < M; ++m) {
    std::vector<float> v(L);
    for (uint32_t c = 0; c < L; ++c) {
      float t = 0;
      for (uint32_t s = 0; s < T; ++s) t = std::fma(std::bit_cast<float>(got.route[m * RW + T + s]), parts[(size_t(m) * T + s) * L + c], t);
      total[size_t(m) * L + c] = t;
      v[c] = rf(t);
    }
    // a lane's three columns stand 256 apart
    float all = 0;
    for (uint32_t sg = 0; sg < 16; ++sg) {
      float lane[16];
      for (uint32_t l = 0; l < 16; ++l) {
        lane[l] = 0;
        for (uint32_t i = 0; i < L / 256; ++i) lane[l] += v[i * 256 + sg * 16 + l] * v[i * 256 + sg * 16 + l];
      }
      all += lanes16(lane);
    }
    const float inv = 1.0f / std::sqrt(all / float(L) + 1e-5f);
    for (uint32_t c = 0; c < L; ++c) want[size_t(m) * L + c] = f32_to_bf16(rf(v[c] * inv) * norm[c]);
  }
  same("the experts' row", got.sum, want);
  const Out one = run(1);
  same("a row alone", one.sum, std::vector<uint16_t>(want.begin(), want.begin() + L));

  // the CPU takes the first three distinct experts that lie in host memory; here: all of the first eight matrices
  {
    const std::string k = "experts_latent_E512_T10_L768_I2048_CPU";
    constexpr uint32_t R = 4;
    std::vector<uint64_t> at = table;
    const uint64_t host = 1ull << 40;
    for (uint32_t e = 0; e < E; ++e)
      if (e % kMats < 8) at[e] = host + e * 4096ull;
    std::vector<uint32_t> share(64, 0);
    for (uint32_t i = 0; i < 64; ++i) share[i] = std::min(i, 3u);
    std::vector<float> host_y(size_t(R) * T * L, 7.0f);
    const l0::Mem am = dv.up(at), sm = dv.up(share), hy = dv.up(host_y), x4 = dv.zeros(size_t(R) * L * 2), hx = dv.zeros(size_t(R) * L * 2),
                  route = dv.zeros(R * RW * 4), hr = dv.zeros(R * RW * 4), plan = dv.zeros((PAIRS + 640) * 4),
                  parts4 = dv.zeros(size_t(R) * T * L * 4), inner = dv.zeros(size_t(R) * T * I * 2);
    dv.go(k, "experts_latent_in", 1, R, {p(ym), p(x4)});
    dv.go(k, "experts_latent_route", 1, R, {p(ym), p(bm), p(route), p(x4), p(hx), p(hr)});
    dv.go(k, "experts_latent_plan", 1, R, {p(route), p(plan), p(am), arg_val(host), arg_val(uint64_t(E) * 4096), p(sm)});
    same("the CPU's rows", dv.rd<uint16_t>(hx, size_t(R) * L), std::vector<uint16_t>(got.x.begin(), got.x.begin() + size_t(R) * L));
    same("the CPU's route", dv.rd<uint32_t>(hr, R * RW), std::vector<uint32_t>(got.route.begin(), got.route.begin() + R * RW));
    const std::vector<uint32_t> pl = dv.rd<uint32_t>(plan, PAIRS + 640);
    uint32_t taken = 0;
    std::set<uint32_t> cpu;
    for (uint32_t i = 0; i < pl[0]; ++i) {
      const uint32_t* s = pl.data() + SETS + 4 * i;
      const bool mine = s[0] % kMats < 8 && taken < 3;
      CHECK_EQ(s[3], uint32_t(mine));
      if (mine) ++taken, cpu.insert(s[0]);
    }
    CHECK_EQ(taken, 3u);
    dv.go(k, "experts_latent_up", I / 64, R * T, {p(plan), p(x4), p(tm), p(inner)});
    dv.go(k, "experts_latent_down", L / 32, R * T, {p(plan), p(inner), PtrArg(tm.as<uint64_t>() + E), p(parts4), p(hy)});
    const std::vector<float> mixed = dv.rd<float>(parts4, size_t(R) * T * L);
    for (uint32_t pair = 0; pair < R * T; ++pair) {
      const bool mine = cpu.contains(got.route[pair / T * RW + pair % T]);
      for (uint32_t c = 0; c < L; ++c) CHECK_EQ(mixed[size_t(pair) * L + c], mine ? 7.0f : parts[size_t(pair) * L + c]);
    }
  }
  std::printf("experts: %zu distinct ones of %u rows, every launch bitwise the host's and the CPU's\n", order.size(), M);

  // 6. the same rows as a prompt's
  {
    const std::string k = "experts_latent_prompt_E512_T10_L768_I2048", sort = "experts_prompt_sort_E512_T10";
    const uint32_t blocks = (M + 63) / 64, tmax = (M * T + E * 31) / 32 + (M + 31) / 32, items = (M * T + E * 63) / 64 + (M + 63) / 64;
    const l0::Mem route = dv.up(got.route), xm = dv.up(got.x), cnt = dv.zeros(size_t(blocks) * E * 4), hdr = dv.zeros((8 + E) * 4),
                  tiles = dv.zeros(size_t(tmax) * 8), row_tok = dv.zeros(size_t(tmax) * 32 * 4), it = dv.zeros(size_t(items) * 16),
                  pair_row = dv.zeros(size_t(M) * T * 4), inner = dv.zeros(size_t(tmax) * 32 * I * 2), out = dv.zeros(size_t(tmax) * 32 * L * 4),
                  part = dv.zeros(size_t(M) * L * 2), zero = dv.zeros(size_t(M) * L * 2), row = dv.zeros(size_t(M) * L * 2);
    dv.go(sort, "experts_prompt_sort_hist", blocks, 1, {p(route), p(cnt), arg_val(M)});
    dv.go(sort, "experts_prompt_sort_scan", 1, 1, {p(cnt), p(hdr), p(tiles), p(row_tok), p(it), arg_val(M), arg_val(tmax), arg_val(items)});
    dv.go(sort, "experts_prompt_sort_scatter", blocks, 1, {p(route), p(cnt), p(row_tok), p(pair_row), arg_val(M)});
    dv.go(k, "experts_latent_prompt_up", I / 128, items, {p(it), p(row_tok), p(xm), p(tm), p(inner)});
    dv.go(k, "experts_latent_prompt_down", L / 128, items, {p(it), p(inner), p(tm), p(out)});
    dv.go(k, "experts_latent_prompt_sum", 1, M, {p(route), p(pair_row), p(out), p(part)});
    if (const std::string laid = k + "_LAID"; mqb::blocks::KernelSet::built(laid)) {   // the rows in the sort's order first
      const l0::Mem in_order = dv.zeros(size_t(tmax) * 32 * L * 4), inner2 = dv.zeros(size_t(tmax) * 32 * I * 2);
      dv.go(laid, "experts_latent_prompt_lay", 1, items, {p(it), p(row_tok), p(xm), p(in_order)});
      dv.go(laid, "experts_latent_prompt_up", I / 128, items, {p(it), p(row_tok), p(in_order), p(tm), p(inner2)});
      same("the first product over rows in order", dv.rd<uint16_t>(inner2, size_t(tmax) * 32 * I), dv.rd<uint16_t>(inner, size_t(tmax) * 32 * I));
      std::puts("experts of a prompt: the first product over rows in the sort's order, every word that in place");
    }
    const std::vector<uint16_t> pt = dv.rd<uint16_t>(part, size_t(M) * L);
    double worst = 0;
    for (uint32_t m = 0; m < M; ++m) {
      double err = 0, size = 0;
      for (uint32_t c = 0; c < L; ++c) {
        const double a = total[size_t(m) * L + c], b = bf16_to_f32(pt[size_t(m) * L + c]);
        err += (a - b) * (a - b);
        size += a * a;
      }
      worst = std::max(worst, std::sqrt(err / size));
    }
    CHECK(worst < 0.004);   // bf16's own rounding is 0.002
    for (const bool peer : {false, true}) {   // an empty part of the other card changes nothing
      dv.go(k, "experts_latent_prompt_norm", 1, M, {p(part), peer ? p(zero) : none(), p(nm), p(row)});
      const std::vector<uint16_t> r = dv.rd<uint16_t>(row, size_t(M) * L);
      double ab = 0, aa = 0, bb = 0;
      for (size_t i = 0; i < r.size(); ++i) {
        const double a = bf16_to_f32(want[i]), b = bf16_to_f32(r[i]);
        ab += a * b;
        aa += a * a;
        bb += b * b;
      }
      CHECK(ab / std::sqrt(aa * bb) > 0.99999);
    }
    std::printf("experts of a prompt: a row's sum %.2g off the step's\n", worst);
  }
}

// The choice by a binary whose work-groups take more positions of a row (`_S<positions>`, where the build has one): the
// histograms and the lists are those of the short slices word for word, the counts theirs added up. Many scores are alike, so
// rows end among equals; rows see little, some and all of the stride.
void long_slices(Dev& dv) {
  using namespace token_at;
  uint32_t checked = 0;
  for (uint32_t positions = 8192; positions <= 1u << 20; positions *= 2) {
    const std::string wide = kName + ("_S" + std::to_string(positions));
    if (!mqb::blocks::KernelSet::built(wide)) continue;
    for (const uint32_t stride : {8192u, 12288u, 16384u, 32768u, 65536u})
      for (const uint32_t rows : {17u, 32u, 128u}) {
        std::vector<float> s = normal(size_t(rows) * stride, 1.0f);
        for (size_t i = 0; i < s.size(); ++i) s[i] = i / stride % 3 == 0 ? std::fabs(s[i]) : std::round(std::fabs(s[i]) * 32.0f) / 32.0f;
        std::vector<RowWords> w(rows);
        for (uint32_t m = 0; m < rows; ++m) w[m].seen = m % 4 == 0 ? stride : m % 4 == 1 ? stride - 1 - m : m % 4 == 2 ? 2049 + 37 * m : 1 + 5 * m, w[m].pos = w[m].seen - 1;
        const l0::Mem wm = dv.up(w), scores = dv.up(s);
        const auto chosen = [&](const std::string& binary, uint32_t n) {
          const l0::Mem hist = dv.zeros(size_t(rows) * 3 * 2048 * 4), counts = dv.zeros(size_t(rows) * n * 8), list = dv.zeros(size_t(rows) * LIST * 4);
          for (uint32_t pass = 0; pass < 3; ++pass)
            dv.go(binary.c_str(), "sparse_attention_tokens_hist", n, rows, {p(wm), p(scores), arg_val(stride), p(hist), arg_val(pass)});
          dv.go(binary.c_str(), "sparse_attention_tokens_count", n, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts)});
          dv.go(binary.c_str(), "sparse_attention_tokens_list", n, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts), p(list)});
          std::vector<uint32_t> sums(size_t(rows) * 2);
          const std::vector<uint32_t> c = dv.rd<uint32_t>(counts, size_t(rows) * n * 2);
          for (size_t i = 0; i < c.size(); ++i) sums[i / (size_t(n) * 2) * 2 + i % 2] += c[i];
          return std::tuple{dv.rd<uint32_t>(hist, size_t(rows) * 3 * 2048), sums, dv.rd<uint32_t>(list, size_t(rows) * LIST)};
        };
        CHECK(chosen(wide, (stride + positions - 1) / positions) == chosen(kName, stride / 4096));
        ++checked;
      }
  }
  std::printf("long slices: %u choices as by the short ones\n", checked);
}

// The choice by the largest score of each eight positions, where the build has it: the lists of the launches that read every
// score, word for word. Rows of few and of all of the positions, among equals, one whose scores are all 0.
void choice_by_tops(Dev& dv) {
  using namespace token_at;
  mqb::blocks::KernelSet kernels(dv.ctx, false);
  if (!kernels.has(kName, "sparse_attention_tokens_pick")) return void(std::puts("choice by the largest of eight: not in this build"));
  constexpr uint32_t rows = 64;
  for (const uint32_t stride : {4096u, 32768u, 65536u, 122880u}) {
    std::vector<float> s = normal(size_t(rows) * stride, 1.0f);
    for (size_t i = 0; i < s.size(); ++i) {
      const size_t kind = i / stride % 4;
      s[i] = kind == 0 ? std::fabs(s[i]) : kind == 1 ? std::round(std::fabs(s[i]) * 32.0f) / 32.0f : kind == 2 ? std::max(s[i] - 1.5f, 0.0f) : 0.0f;
    }
    std::vector<RowWords> w(rows);
    for (uint32_t m = 0; m < rows; ++m) {
      w[m].seen = m / 4 % 4 == 0 ? stride : m / 4 % 4 == 1 ? stride - 1 - m : m / 4 % 4 == 2 ? 2049 + 31 * m : 1 + 5 * m;
      w[m].pos = w[m].seen - 1;
    }
    std::vector<uint32_t> tops(size_t(rows) * (stride / 8));
    for (size_t i = 0; i < s.size(); ++i) {   // in the order of the numbers
      const uint32_t b = std::bit_cast<uint32_t>(s[i]);
      tops[i / 8] = std::max(tops[i / 8], b ^ (b >> 31 ? ~0u : 1u << 31));
    }
    const l0::Mem wm = dv.up(w), scores = dv.up(s), tm = dv.up(tops), hist = dv.zeros(size_t(rows) * 3 * 2048 * 4),
                  counts = dv.zeros(size_t(rows) * (stride / 4096) * 8), list = dv.zeros(size_t(rows) * LIST * 4), picked = dv.zeros(size_t(rows) * LIST * 4);
    for (uint32_t pass = 0; pass < 3; ++pass)
      dv.go(kName, "sparse_attention_tokens_hist", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), arg_val(pass)});
    dv.go(kName, "sparse_attention_tokens_count", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts)});
    dv.go(kName, "sparse_attention_tokens_list", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts), p(list)});
    dv.go(kName, "sparse_attention_tokens_pick", 1, rows, {p(wm), p(scores), arg_val(stride), p(tm), p(picked)});
    same("the choice by the largest of each eight", dv.rd<uint32_t>(picked, size_t(rows) * LIST), dv.rd<uint32_t>(list, size_t(rows) * LIST));
  }
  std::puts("choice by the largest of eight: the lists of the choice over every score, 4,096 to 122,880 positions");
}

// A chunk's product that ends in the squared ReLU or in the sum with another product's rows, where the build has it: the words
// of the product and the launch behind it.
void endings(Dev& dv) {
  using namespace mqb::blocks;
  using End = DenseProduct::End;
  constexpr uint32_t K = 768, N = 3072, rows = 700, M = 768;   // the last tile of rows is not full
  KernelSet kernels(dv.ctx, false);
  const Launch launch{dv.imm};
  const Streams streams{.hidden = N};
  const l0::Mem x = dv.up(normal16(size_t(M) * K, 1.0f)), slab = dv.up(normal16(size_t(K) * N, 0.3f)), add = dv.up(normal(size_t(M) * N, 8.0f)),
                sums = dv.zeros(size_t(M) * N * 4), want = dv.zeros(size_t(M) * N * 2), got = dv.zeros(size_t(M) * N * 2);
  DenseProduct{.K = K}.record(kernels, launch, rows, M, x.ptr(), slab.ptr(), N, sums.ptr(), N);
  for (const End end : {End::SquaredRelu, End::Added}) {
    const char* const what = end == End::Added ? "a product that ends in a sum" : "a product that ends in the squared ReLU";
    if (!KernelSet::built(DenseProduct::ending(end))) {
      std::printf("%s: not in this build\n", what);
      continue;
    }
    if (end == End::Added) streams.sum(kernels, launch, rows, add.ptr(), sums.ptr(), want.ptr());
    else streams.squared_relu(kernels, launch, rows, N, sums.ptr(), want.ptr());
    DenseProduct{.K = K, .out = Sums::Bf16, .end = end, .add = end == End::Added ? add.as<float>() : nullptr}.record(
        kernels, launch, rows, M, x.ptr(), slab.ptr(), N, got.ptr(), N);
    same(what, dv.rd<uint16_t>(got, size_t(rows) * N), dv.rd<uint16_t>(want, size_t(rows) * N));
    std::printf("%s: every word the two launches'\n", what);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;   // any_rows_test [part] [--delta-rows <dir>]
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--delta-rows" && i + 1 < argc) rows_dir = argv[++i];
    else only = argv[i];
  }
  Dev dv;
  const auto part = [&](const char* name, void (*fn)(Dev&)) {
    if (only.empty() || only == name) fn(dv);
  };
  part("linears", linears);
  part("int4", int4_linears);
  part("turned", turned_rows);
  part("streams", streams);
  part("deltas", deltas);
  part("delta blocks", delta_blocks);
  if (only == "one block") short_runs(dv, std::array{5u});
  part("tokens", token_attention);
  part("long slices", long_slices);
  part("tops", choice_by_tops);
  part("endings", endings);
  part("best", best_ids);
  part("experts", experts);
  std::puts("any_rows_test: OK");
}
