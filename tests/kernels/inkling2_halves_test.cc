// card 0: Inkling 2 Mini's decode attention far into a chat (attention/step_window_halves.cl), random q, K, V and scales, one
// card's heads and a card's of two, the bf16 cache and the int8 one:
//   - a row's partial sums against the rules the kernel's header states, computed on the host but for the matrix unit's single
//     steps and exp (kernels/halves_steps.cl): every word
//   - a row's partial sums alone, at every place of a run of 2 to 8, in lists of up to 16 rows beside other requests, as a chain
//     given as a draft tree and in trees that branch: every word; on both sides of a page, of a block length's step and of the
//     position the engine takes the form from
//   - a row that is not the form's keeps what stands in its place
//   - what attention_step_window_reduce makes of them against the other form's: the cosine of a head, the furthest bf16 step
// --against <dir>: the partial sums of the binaries the engine loads against those of <dir>/<name>.bin, every word.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/attention/kernels.h"
#include "kernels/kernels.h"
#include "kernels/shapes.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "mqb/blocks/batch_rows.h"
#include "mqb/blocks/control.h"
#include "mqb/draft_tree/rows.h"

namespace {
using D = kernels::InklingDesc;
using mqb::draft_tree::TreeRow;
constexpr uint32_t HD = D::head_dim, REL = D::relative_dim, kBlocks = kernels::attention::kWindowPartitions, PART = HD + 2;
constexpr uint32_t kPage = 2048, kTable = 64, kPool = 24, kSlots = 3;   // a request's pages repeat past the pool's
constexpr float kUntouched = -7.0f;

uint32_t page_of(uint32_t slot, uint32_t i) { return (7 * (slot * kTable + i) + 3) % kPool; }
size_t cache_row(uint32_t slot, uint32_t p) { return size_t(page_of(slot, p / kPage)) * kPage + p % kPage; }

struct Random {
  uint32_t x;
  explicit Random(uint32_t seed) : x(seed * 2654435761u + 1) {}
  float operator()(float scale) {
    x = x * 1664525u + 1013904223u;
    return (float((x >> 8) & 0xFFFF) / 32768.f - 1.f) * scale;
  }
};

float half(uint16_t h) {   // a positive normal fp16
  return std::ldexp(float(0x400 | (h & 0x3FF)), int(h >> 10) - 25);
}

struct Gpu {
  l0::Context ctx{0};
  l0::CmdList list = l0::CmdList::immediate(ctx);
  std::map<std::string, std::unique_ptr<l0::Module>> mods;
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 64));
    if (!v.empty()) list.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  template <class... A>
  void run(const std::string& file, const char* entry, uint32_t group, uint32_t gx, uint32_t gy, uint32_t gz, A... a) {
    auto& m = mods[file];
    if (!m) m = std::make_unique<l0::Module>(ctx, file);
    auto k = m->kernel(entry);
    k.group_size(group);
    uint32_t i = 0;
    ([&] {
      if constexpr (std::is_pointer_v<A>) k.arg_ptr(i++, a);
      else k.arg(i++, a);
    }(), ...);
    list.launch(k, gx, gy, gz);
  }
  // acc += the products of a and b, 16 items a group (halves_steps.cl).
  void matrix_step(std::vector<float>& acc, const std::vector<uint16_t>& a, const l0::Mem& b) {
    const l0::Mem sum = up(acc), rows = up(a);
    run(kernels::path("halves_steps"), "matrix_step", 16, uint32_t(acc.size() / 16), 1, 1, sum.ptr(), rows.ptr(), b.ptr());
    list.copy(acc.data(), sum.ptr(), acc.size() * 4);
  }
  void exp(std::vector<float>& x) {
    const size_t n = x.size();
    x.resize((n + 15) / 16 * 16);
    const l0::Mem m = up(x);
    run(kernels::path("halves_steps"), "exp_of", 16, uint32_t(x.size() / 16), 1, 1, m.ptr());
    list.copy(x.data(), m.ptr(), x.size() * 4);
    x.resize(n);
  }
};

struct Run {
  uint32_t slot, pos;                    // its first row's
  uint32_t rows;
  std::vector<uint8_t> parent{};         // a draft tree; none: a chain
  bool far = true;
  uint32_t salt = 0;                     // of a chain's q (q_of)
};

struct Shape {
  uint32_t Q, KV;
  bool kv8;
  size_t kv_words() const { return KV * HD; }
  std::string name() const { return (Q == D::q_heads ? "one card, " : "a card of two, ") + std::string(kv8 ? "int8" : "bf16") + " cache"; }
};

struct Bench {
  Gpu& g;
  Shape s;
  std::vector<uint8_t> k, v;             // the pool: bf16 words or int8 codes
  std::vector<uint16_t> ks, vs;          // fp16
  std::vector<float> table;
  l0::Mem kd, vd, ksd, vsd, td, pages;
  size_t row_bytes() const { return s.kv_words() * (s.kv8 ? 1 : 2); }

  Bench(Gpu& gpu, const Shape& shape)
      : g(gpu), s(shape), k(random_pool(shape, 11)), v(random_pool(shape, 12)), ks(random_scales(shape, 13)), vs(random_scales(shape, 14)),
        table(REL * 1024), kd(g.up(k)), vd(g.up(v)), ksd(g.up(ks)), vsd(g.up(vs)), td(g.ctx, l0::MemKind::Device, REL * 1024 * 4),
        pages(g.ctx, l0::MemKind::Device, kSlots * kTable * 4) {
    Random r(15);
    for (float& x : table) x = r(.5f);
    g.list.copy(td.ptr(), table.data(), table.size() * 4);
    std::vector<uint32_t> t(kSlots * kTable);
    for (uint32_t i = 0; i < t.size(); ++i) t[i] = page_of(i / kTable, i % kTable);
    g.list.copy(pages.ptr(), t.data(), t.size() * 4);
  }
  static std::vector<uint8_t> random_pool(const Shape& s, uint32_t seed) {
    const size_t n = size_t(kPool) * kPage * s.kv_words();
    std::vector<uint8_t> out(n * (s.kv8 ? 1 : 2));
    Random r(seed);
    for (size_t i = 0; i < n; ++i) {
      const float f = r(1.f);
      if (s.kv8) {
        out[i] = uint8_t(int8_t(f * 127));
      } else {
        const uint16_t w = common::f32_to_bf16(f);
        std::memcpy(out.data() + 2 * i, &w, 2);
      }
    }
    return out;
  }
  static std::vector<uint16_t> random_scales(const Shape& s, uint32_t seed) {
    std::vector<uint16_t> out(s.kv8 ? size_t(kPool) * kPage * s.KV : 0);
    Random r(seed);
    for (uint16_t& x : out) x = uint16_t(0x2000 + (std::bit_cast<uint32_t>(r(1.f)) >> 9 & 0x3FF));   // about 1 / 127
    return out;
  }

  // What a row reads beside the cache follows from its request and position, whatever list it is in.
  std::vector<float> q_of(uint32_t slot, uint32_t pos, uint32_t salt) const {
    std::vector<float> out(s.Q * HD);
    Random r(1000 * salt + 200'000 * slot + pos);
    for (uint32_t i = 0; i < out.size(); ++i) out[i] = r(i / HD % 3 == 2 ? 12.f : i / HD % 3 == 1 ? 3.f : .5f);   // flat heads and sharp ones
    return out;
  }
  std::vector<float> rel_of(uint32_t slot, uint32_t pos) const {
    std::vector<float> out(s.Q * REL);
    Random r(7'000'000 + 200'000 * slot + pos);
    for (float& x : out) x = r(.5f);
    return out;
  }

  struct Listed {
    uint32_t slot, pos, depth;
  };
  static std::vector<Listed> listed(std::span<const Run> runs, std::vector<TreeRow>* tree) {
    std::vector<Listed> out;
    for (const Run& r : runs) {
      std::vector<TreeRow> t(r.rows);
      mqb::draft_tree::tree_rows(r.parent, r.rows, t.data());
      for (uint32_t i = 0; i < r.rows; ++i) out.push_back({r.slot, r.pos + t[i].depth, t[i].depth});
      if (tree) tree->insert(tree->end(), t.begin(), t.end());
    }
    return out;
  }

  // The partial sums [Q][32][M][130] of a list of runs, and with `merged` what the fold makes of them; `row_form`: the other form's.
  std::vector<float> partials(std::span<const Run> runs, uint32_t M, bool tree, const std::string& dir = "", std::vector<uint16_t>* merged = nullptr,
                              bool row_form = false) {
    std::vector<TreeRow> nodes;
    const std::vector<Listed> rows = listed(runs, &nodes);
    nodes.resize(M);
    std::vector<float> q, rel, sinks(size_t(M) * 64), gate(size_t(M) * s.Q * HD);
    std::vector<mqb::blocks::BatchRow> t(M);
    uint32_t launched = 0, at = 0;
    for (const Run& r : runs) launched += (r.rows + 7) / 8;
    for (const Run& r : runs)
      for (uint32_t i = 0; i < r.rows; ++i, ++at) {
        const Listed& l = rows[at];
        const std::vector<float> a = q_of(l.slot, l.pos, r.parent.empty() ? r.salt : salt_of(r, i)), b = rel_of(l.slot, l.pos);
        q.insert(q.end(), a.begin(), a.end()), rel.insert(rel.end(), b.begin(), b.end());
        t[at].pos = l.pos, t[at].kv_base = l.slot * kTable * kPage, t[at].slot = l.slot, t[at].pend = r.far;
        Random g1(l.pos + 5), g2(l.pos + 6);
        for (uint32_t c = 0; c < 64; ++c) sinks[size_t(at) * 64 + c] = g1(1.f);
        for (uint32_t c = 0; c < s.Q * HD; ++c) gate[size_t(at) * s.Q * HD + c] = g2(1.f);
      }
    q.resize(size_t(M) * s.Q * HD), rel.resize(size_t(M) * s.Q * REL);
    std::vector<mqb::blocks::Control> ctl(1);
    ctl[0].n_active = at;
    std::vector<float> out(size_t(s.Q) * kBlocks * M * PART, kUntouched);
    const l0::Mem cd = g.up(ctl), qd = g.up(q), rd = g.up(rel), pd = g.up(out), bd = g.up(t), nd = g.up(nodes);
    const std::string fold = s.Q == D::q_heads ? kernels::attention::step_window_rows(M, false, s.kv8)
                                               : kernels::attention::tp_step_window_rows(M, false, s.kv8);
    if (row_form) {
      const uint32_t no_ring = 0;
      const auto walk = [&](const auto&... scales) {
        g.run(kernels::path(fold), "attention_step_window", 128, s.KV, kBlocks, launched, cd.ptr(), qd.ptr(), kd.ptr(), vd.ptr(), scales...,
              pd.ptr(), rd.ptr(), td.ptr(), bd.ptr(), no_ring, pages.ptr());
      };
      if (s.kv8) walk(ksd.ptr(), vsd.ptr());
      else walk();
    } else {
      const std::string name = kernels::attention::step_window_halves(M, s.Q != D::q_heads, s.kv8, tree);
      const auto walk = [&](const auto&... scales) {
        const std::string file = dir.empty() ? kernels::path(name) : dir + "/" + name + ".bin";
        if (tree)
          g.run(file, "attention_rows_halves", kernels::attention::kHalvesGroup, launched, s.KV, kBlocks, cd.ptr(), qd.ptr(), kd.ptr(), vd.ptr(),
                scales..., pd.ptr(), rd.ptr(), td.ptr(), bd.ptr(), pages.ptr(), nd.ptr());
        else
          g.run(file, "attention_rows_halves", kernels::attention::kHalvesGroup, launched, s.KV, kBlocks, cd.ptr(), qd.ptr(), kd.ptr(), vd.ptr(),
                scales..., pd.ptr(), rd.ptr(), td.ptr(), bd.ptr(), pages.ptr());
      };
      if (s.kv8) walk(ksd.ptr(), vsd.ptr());
      else walk();
    }
    g.list.copy(out.data(), pd.ptr(), out.size() * 4);
    if (merged) {
      const l0::Mem sd = g.up(sinks), gd = g.up(gate), od(g.ctx, l0::MemKind::Device, size_t(M) * s.Q * HD * 2);
      g.run(kernels::path(fold), "attention_step_window_reduce", 128, s.Q, at, 1, cd.ptr(), pd.ptr(), od.ptr(), sd.ptr(), gd.ptr(), bd.ptr());
      merged->resize(size_t(at) * s.Q * HD);
      g.list.copy(merged->data(), od.ptr(), merged->size() * 2);
    }
    return out;
  }
  // Rows of one depth in a tree are different rows: a row off its depth's place has a q of its own.
  static uint32_t salt_of(const Run& r, uint32_t i) {
    std::vector<TreeRow> t(r.rows);
    mqb::draft_tree::tree_rows(r.parent, r.rows, t.data());
    return t[i].depth == i ? 0 : i;
  }

  // Row `row` of a list of M: its blocks, [Q][nb][130].
  std::vector<float> row_of(const std::vector<float>& parts, uint32_t M, uint32_t row, uint32_t pos) const {
    std::vector<float> out;
    const uint32_t nb = pos / keys_a_block(pos) + 1;
    for (uint32_t h = 0; h < s.Q; ++h)
      for (uint32_t b = 0; b < nb; ++b) {
        const float* const at = parts.data() + ((size_t(h) * kBlocks + b) * M + row) * PART;
        out.insert(out.end(), at, at + PART);
      }
    return out;
  }
  static uint32_t keys_a_block(uint32_t pos) { return std::max(64u, ((pos + 1 + kBlocks - 1) / kBlocks + 63) & ~63u); }

  float value(const std::vector<uint8_t>& of, uint32_t slot, uint32_t x, uint32_t j, uint32_t n) const {
    const size_t i = cache_row(slot, x) * s.kv_words() + j * HD + n;
    if (s.kv8) return float(int8_t(of[i]));
    uint16_t w;
    std::memcpy(&w, of.data() + 2 * i, 2);
    return common::bf16_to_f32(w);
  }

  // The rules, for the row at `pos` and kv head `j`: [3][nb][130].
  std::vector<float> by_rule(uint32_t slot, uint32_t pos, uint32_t j) {
    const uint32_t S = keys_a_block(pos), nb = pos / S + 1;
    const std::vector<float> q = q_of(slot, pos, 0), rel = rel_of(slot, pos);
    struct Tile {
      uint32_t block, t0;
    };
    std::vector<Tile> tiles;             // block after block
    for (uint32_t b = 0; b < nb; ++b)
      for (uint32_t t0 = b * S; t0 <= pos && t0 < (b + 1) * S; t0 += 64) tiles.push_back({b, t0});
    const size_t T = tiles.size();
    const auto halves = [](float x) {
      const uint16_t hi = common::f32_to_bf16(x);
      return std::pair{hi, common::f32_to_bf16(x - common::bf16_to_f32(hi))};
    };
    // 1. the scores [3][T][64]
    std::vector<float> dot(3 * T * 64);
    for (uint32_t a = 0; a < HD / 16; ++a) {
      std::vector<uint16_t> hi(3 * T * 4 * 16), lo(hi.size()), keys(3 * T * 64 * 16);
      for (uint32_t h = 0; h < 3; ++h)
        for (size_t t = 0; t < T; ++t)
          for (uint32_t x = 0; x < 64; ++x) {
            const size_t item = (h * T + t) * 64 + x;
            std::tie(hi[item], lo[item]) = halves(q[(3 * j + h) * HD + 16 * a + x % 16]);   // 16 dims a group of 16 keys
            for (uint32_t n = 0; n < 16; ++n)
              keys[item * 16 + n] = tiles[t].t0 + x > pos ? 0 : common::f32_to_bf16(value(k, slot, tiles[t].t0 + x, j, 16 * a + n));
          }
      const l0::Mem b = g.up(keys);
      g.matrix_step(dot, hi, b), g.matrix_step(dot, lo, b);
    }
    // 2. to 5.: the bias, the mask, the maxima, the weights
    std::vector<float> P(dot.size()), corr(3 * T), last(3 * T);
    std::vector<bool> stands(3 * T);
    for (uint32_t h = 0; h < 3; ++h)
      for (size_t t = 0; t < T; ++t) {
        float top = -INFINITY;
        const float before = tiles[t].t0 % S == 0 ? -INFINITY : last[h * T + t - 1];
        std::array<float, 64> sc;
        for (uint32_t i = 0; i < 64; ++i) {
          const uint32_t x = tiles[t].t0 + i;
          sc[i] = -INFINITY;
          if (x > pos) continue;
          float d = dot[(h * T + t) * 64 + i], bias = 0.f;
          if (s.kv8) d = d * half(ks[cache_row(slot, x) * s.KV + j]);
          if (pos - x < 1024)
            for (uint32_t r = 0; r < REL; ++r) bias = std::fma(rel[(3 * j + h) * REL + r], table[r * 1024 + pos - x], bias);
          sc[i] = std::fma(d, 0.08838834764831845f, bias);
          top = std::max(top, sc[i]);
        }
        const float now = std::max(before, top), safe = now == -INFINITY ? 0.f : now;
        last[h * T + t] = now, stands[h * T + t] = before == now, corr[h * T + t] = before - safe;
        for (uint32_t i = 0; i < 64; ++i) P[(h * T + t) * 64 + i] = sc[i] - safe;
      }
    g.exp(P), g.exp(corr);
    std::vector<float> out(size_t(3) * nb * PART);
    const auto at = [&](uint32_t h, uint32_t b) { return out.data() + (size_t(h) * nb + b) * PART; };
    std::vector<uint16_t> ph(P.size()), pl(P.size());
    for (uint32_t h = 0; h < 3; ++h)
      for (size_t t = 0; t < T; ++t) {
        float* const o = at(h, tiles[t].block);
        if (stands[h * T + t]) corr[h * T + t] = 1.f;
        const float* const p = P.data() + (h * T + t) * 64;
        for (uint32_t i = 0; i < 64; ++i) {
          const uint32_t x = tiles[t].t0 + i;
          const float pv = s.kv8 && x <= pos ? p[i] * half(vs[cache_row(slot, x) * s.KV + j]) : p[i];
          std::tie(ph[(h * T + t) * 64 + i], pl[(h * T + t) * 64 + i]) = halves(pv);
        }
        // 6. l
        std::array<float, 16> u;
        for (uint32_t i = 0; i < 16; ++i) u[i] = ((p[i] + p[16 + i]) + p[32 + i]) + p[48 + i];
        for (uint32_t w = 8; w > 0; w /= 2)
          for (uint32_t i = 0; i < w; ++i) u[i] += u[i + w];
        o[0] = last[h * T + t], o[1] = std::fma(o[1], corr[h * T + t], u[0]);
      }
    // 7. O, the blocks' tiles side by side, one after the other in each
    for (uint32_t n = 0; n < S / 64; ++n) {
      std::vector<size_t> here;
      for (size_t t = 0; t < T; ++t)
        if ((tiles[t].t0 - tiles[t].block * S) / 64 == n) here.push_back(t);
      if (here.empty()) break;
      std::vector<float> acc(3 * here.size() * HD);
      const auto each = [&](auto&& f) {
        for (uint32_t h = 0; h < 3; ++h)
          for (size_t i = 0; i < here.size(); ++i)
            for (uint32_t d = 0; d < HD; ++d) f(h, here[i], d, (h * here.size() + i) * HD + d);
      };
      each([&](uint32_t h, size_t t, uint32_t d, size_t item) { acc[item] = at(h, tiles[t].block)[2 + d] * corr[h * T + t]; });
      for (uint32_t b = 0; b < 4; ++b) {
        std::vector<uint16_t> hi(acc.size()), lo(acc.size()), values(acc.size() * 16);
        each([&](uint32_t h, size_t t, uint32_t d, size_t item) {
          hi[item] = ph[(h * T + t) * 64 + 16 * b + d % 16], lo[item] = pl[(h * T + t) * 64 + 16 * b + d % 16];
          for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t x = tiles[t].t0 + 16 * b + i;
            values[item * 16 + i] = x > pos ? 0 : common::f32_to_bf16(value(v, slot, x, j, d));
          }
        });
        const l0::Mem vb = g.up(values);
        g.matrix_step(acc, hi, vb), g.matrix_step(acc, lo, vb);
      }
      each([&](uint32_t h, size_t t, uint32_t d, size_t item) { at(h, tiles[t].block)[2 + d] = acc[item]; });
    }
    return out;
  }

  // The cache's row at `to` of a request holds what `from` holds in `of`.
  void lay(uint32_t slot, uint32_t to, uint32_t from) {
    const size_t b = row_bytes(), a = cache_row(slot, to), f = cache_row(slot, from);
    g.list.copy(static_cast<std::byte*>(kd.ptr()) + a * b, k.data() + f * b, b);
    g.list.copy(static_cast<std::byte*>(vd.ptr()) + a * b, v.data() + f * b, b);
    if (!s.kv8) return;
    g.list.copy(static_cast<uint16_t*>(ksd.ptr()) + a * s.KV, ks.data() + f * s.KV, s.KV * 2);
    g.list.copy(static_cast<uint16_t*>(vsd.ptr()) + a * s.KV, vs.data() + f * s.KV, s.KV * 2);
  }
};

void same(const std::vector<float>& a, const std::vector<float>& b, const std::string& what) {
  CHECK_EQ(a.size(), b.size());
  size_t off = 0, first = a.size();
  for (size_t i = 0; i < a.size(); ++i)
    if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) ++off, first = std::min(first, i);
  if (off == 0) return;
  std::fprintf(stderr, "%s: %zu of %zu words differ, the first is word %zu of block %zu: %a and %a\n", what.c_str(), off, a.size(),
               first % PART, first / PART, a[first], b[first]);
  CHECK_EQ(off, size_t(0));
}

// Two pages meet at 2,048; a block's length steps at 2,048 and 65,536; the engine takes the form from 16,384 on.
constexpr uint32_t kPositions[] = {40, 2047, 2048, 16'384, 20'000, 65'535, 65'536, 100'001};

void against_the_rules(Bench& b) {
  for (const uint32_t pos : {40u, 2'048u, 16'384u, 20'000u, 65'536u}) {
    const Run one{1, pos, 1};
    const std::vector<float> parts = b.partials({&one, 1}, 8, false), row = b.row_of(parts, 8, 0, pos);
    const size_t head = row.size() / b.s.Q;
    for (const uint32_t j : {0u, b.s.KV - 1}) {
      const std::vector<float> want = b.by_rule(1, pos, j);
      same({row.begin() + std::ptrdiff_t(3 * j * head), row.begin() + std::ptrdiff_t(3 * (j + 1) * head)}, want,
           b.s.name() + ", the row at " + std::to_string(pos) + " against the rules");
    }
  }
}

void in_every_list(Bench& b) {
  uint32_t lists = 0;
  for (const uint32_t pos : kPositions) {
    const Run one{1, pos, 1};
    const std::vector<float> want = b.row_of(b.partials({&one, 1}, 8, false), 8, 0, pos);
    const auto check = [&](const std::vector<Run>& runs, uint32_t M, bool tree) {
      const std::vector<float> parts = b.partials(runs, M, tree);
      ++lists;
      uint32_t at = 0;
      for (const Run& r : runs)
        for (uint32_t i = 0; i < r.rows; ++i, ++at)
          if (!r.far)
            CHECK(std::ranges::all_of(b.row_of(parts, M, at, r.pos + i), [](float x) { return x == kUntouched; }));
          else if (r.slot == 1 && r.pos + i == pos)
            same(b.row_of(parts, M, at, pos), want, b.s.name() + ", the row at " + std::to_string(pos) + " as row " + std::to_string(at) +
                 " of a list of " + std::to_string(M) + (tree ? ", a tree" : ""));
    };
    for (const uint32_t rows : {2u, 3u, 8u})
      for (uint32_t before = 0; before < rows; ++before) check({{1, pos - before, rows}}, 8, false);
    const Run near{2, 500, 2, {}, false}, other{0, 30'000, 3};
    check({near, {1, pos - 2, 8}, other}, 16, false);
    check({other, {1, pos - 10, 12}}, 16, false);   // two runs, the row in the second
    const std::vector<uint8_t> line{0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    check({{1, pos - 3, 8, {line.begin(), line.begin() + 8}}}, 8, true);
    check({{1, pos - 10, 12, line}, {0, 30'000, 4, {0, 0, 0, 1}}}, 16, true);
  }
  std::printf("%s: a row's words are the same in %u lists\n", b.s.name().c_str(), lists);
}

// Each row of a tree against the same row alone at the end of a chat whose last rows are its ancestors.
void in_trees(Bench& b) {
  for (const uint32_t root : {20'478u, 40'000u})   // the first on two pages
    for (const Run& tree : {Run{1, root, 8, {0, 0, 0, 1, 2, 2, 4, 5}}, Run{1, root, 12, {0, 0, 0, 1, 2, 2, 4, 5, 7, 7, 8, 10}}}) {
      const uint32_t M = tree.rows <= 8 ? 8 : 16;
      const std::vector<float> parts = b.partials({&tree, 1}, M, true);
      std::vector<TreeRow> t(tree.rows);
      mqb::draft_tree::tree_rows(tree.parent, tree.rows, t.data());
      for (uint32_t r = 0; r < tree.rows; ++r) {
        for (uint32_t d = 0; d <= t[r].depth; ++d) b.lay(1, root + d, root + t[r].path[d]);
        const Run one{.slot = 1, .pos = root + t[r].depth, .rows = 1, .salt = Bench::salt_of(tree, r)};
        const std::vector<float> want = b.row_of(b.partials({&one, 1}, 8, false), 8, 0, one.pos);
        for (uint32_t d = 0; d <= t[r].depth; ++d) b.lay(1, root + d, root + d);
        same(b.row_of(parts, M, r, one.pos), want, b.s.name() + ", row " + std::to_string(r) + " of a tree of " + std::to_string(tree.rows) +
             " from " + std::to_string(root));
      }
    }
}

void against_the_other_form(Bench& b) {
  double least = 1;
  uint32_t furthest = 0;
  const auto place = [](uint16_t w) { return w & 0x8000 ? -int(w & 0x7FFF) : int(w); };
  for (const uint32_t pos : kPositions) {
    const Run chain{1, pos - 7, 8};
    std::vector<uint16_t> halves, whole;
    (void)b.partials({&chain, 1}, 8, false, "", &halves);
    (void)b.partials({&chain, 1}, 8, false, "", &whole, true);
    for (size_t h = 0; h < halves.size(); h += HD) {
      double ab = 0, aa = 0, bb = 0;
      for (size_t i = h; i < h + HD; ++i) {
        const double x = common::bf16_to_f32(halves[i]), y = common::bf16_to_f32(whole[i]);
        ab += x * y, aa += x * x, bb += y * y;
        furthest = std::max(furthest, uint32_t(std::abs(place(halves[i]) - place(whole[i]))));
      }
      least = std::min(least, ab / std::sqrt(aa * bb));
    }
  }
  std::printf("%s: against the form near the start 1 - cosine is at most %.2g, the furthest word %u bf16 steps off\n", b.s.name().c_str(),
              1 - least, furthest);
  CHECK(least > 1 - 1e-5);
}

void against_binaries(Bench& b, const std::string& dir) {
  const std::vector<uint8_t> line{0, 0, 1, 2, 3, 4, 5, 6}, branched{0, 0, 0, 1, 2, 2, 4, 5};
  for (const uint32_t pos : kPositions)
    for (const uint32_t M : {8u, 16u}) {
      for (const uint32_t rows : {1u, 4u, 8u}) {
        std::vector<Run> runs{{1, pos, rows}};
        if (M == 16) runs.push_back({0, 30'000, 7});
        same(b.partials(runs, M, false), b.partials(runs, M, false, dir), b.s.name() + ", against the other binary at " + std::to_string(pos));
      }
      for (const std::vector<uint8_t>& parent : {line, branched}) {
        std::vector<Run> runs{{1, pos, 8, parent}};
        if (M == 16) runs.push_back({0, 30'000, 8, branched});
        same(b.partials(runs, M, true), b.partials(runs, M, true, dir), b.s.name() + ", a tree against the other binary at " + std::to_string(pos));
      }
    }
  std::printf("%s: every word is %s's\n", b.s.name().c_str(), dir.c_str());
}
}  // namespace

int main(int argc, char** argv) {
  const std::string against = argc > 2 && std::strcmp(argv[1], "--against") == 0 ? argv[2] : "";
  Gpu g;
  for (const bool half : {false, true})
    for (const bool kv8 : {false, true}) {
      Bench b(g, {half ? D::q_heads / 2 : D::q_heads, half ? D::kv_heads / 2 : D::kv_heads, kv8});
      if (!against.empty()) {
        against_binaries(b, against);
        continue;
      }
      against_the_rules(b);
      in_every_list(b);
      in_trees(b);
      against_the_other_form(b);
    }
  std::printf("inkling2_halves_test: OK\n");
  return 0;
}
