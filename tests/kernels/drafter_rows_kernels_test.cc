// on the card: the kernels of the block drafters whose lists take any rows from one table (kernels::drafter::kRowsBuilds),
// against their host twins, on random data - no checkpoint.
//   drafter_attn_context          over a ring and by position, four blocks at once: bitwise the twin below
//   ... with drafter_attn_reduce  a row's whole attention against a softmax in double: cosine >= 0.99999; and a block's rows
//                                 bitwise the same alone at the table's end as among others at its start
//   drafter_context_store, drafter_context_store_prompt   bitwise, over a page's edge, no other position written
//   drafter_prep_conv             bitwise, no tap reaching into the block before; drafter_prep_qkv with angles of zero: no turn
//   drafter_candidate             the 32 best ids and their values: exact
//   cards_rows_sum                bitwise, the box empty behind it
// SKIP 77 where the build does not hold them.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include "check.h"
#include "kernels/dflash_ref.h"
#include "kernels/drafter/kernels.h"
#include "kernels/shape_suffix.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch_list.h"

namespace {
using mqb::blocks::Binding;
using mqb::blocks::Launch;

const kernels::drafter::RowsBuild& B = kernels::drafter::kRowsBuilds[0];
const uint32_t M = B.rows, H = B.whole.H, HD = B.whole.HD, NH = B.whole.NH / 2, NKV = B.whole.NKV / 2, KVN = NKV * HD,
               RING = B.whole.ring, WIN = B.whole.win, PARTS = B.context_parts, PAGE = kernels::kKvPage, BLOCK = B.whole.M;
constexpr uint32_t kTile = 128, kNone = 0xFFFFFFFFu;

struct Dev {
  l0::Context ctx{0};
  l0::CmdList now = l0::CmdList::immediate(ctx);
  mqb::blocks::KernelSet kernels{ctx, false};
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    now.fill(m.ptr(), 0u, bytes);
    return m;
  }
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, v.size() * sizeof(T));
    now.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  template <class T>
  std::vector<T> read(const l0::Mem& m) {
    std::vector<T> v(m.size() / sizeof(T));
    now.copy(v.data(), m.ptr(), v.size() * sizeof(T));
    return v;
  }
  template <class... A>
  void run(const char* binary, const char* entry, uint32_t lanes, uint32_t gx, uint32_t gy, A... args) {
    mqb::blocks::run(kernels, Launch{now}, Binding{binary, entry, lanes, gx, gy}, args...);
  }
};

std::vector<float> random(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = d(g);
  return v;
}
std::vector<uint16_t> bf16(const std::vector<float>& f) {
  std::vector<uint16_t> v;
  for (const float x : f) v.push_back(dfref::rne(x));
  return v;
}
template <class T>
size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
  CHECK_EQ(a.size(), b.size());
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return n;
}

struct Block {
  uint32_t row0, rows, pos;
};
std::vector<uint32_t> table(std::span<const Block> blocks) {
  std::vector<uint32_t> t(M + 8 * kernels::drafter::kSeqsWide, 0);
  std::fill_n(t.begin(), M, kNone);
  for (uint32_t z = 0; z < blocks.size(); ++z) {
    const Block& b = blocks[z];
    for (uint32_t r = 0; r < b.rows; ++r) t[b.row0 + r] = z;
    t[M + 8 * z] = b.row0, t[M + 8 * z + 1] = b.rows, t[M + 8 * z + 2] = b.pos, t[M + 8 * z + 3] = b.rows - 1;
  }
  return t;
}

// A layer's context: position p's keys and values, in a ring or by position through pages in another order.
struct Context {
  bool whole;
  uint32_t length;
  std::vector<uint16_t> k, v;        // [RING][NKV][HD]
  std::vector<uint16_t> rows;        // [pages x PAGE][K, V][NKV][HD]
  std::vector<uint32_t> pages;

  Context(bool whole, uint32_t length, uint32_t seed) : whole(whole), length(length) {
    if (!whole) {
      k = bf16(random(size_t(RING) * KVN, -1, 1, seed)), v = bf16(random(size_t(RING) * KVN, -2, 2, seed + 1));
      return;
    }
    const uint32_t n = (length + PAGE - 1) / PAGE + 1;
    pages.resize(n);
    for (uint32_t i = 0; i < n; ++i) pages[i] = n - 1 - i;
    rows = bf16(random(size_t(n) * PAGE * 2 * KVN, -1, 1, seed));
  }
  const uint16_t* key(uint32_t p, uint32_t head) const {
    return whole ? &rows[(size_t(pages[p / PAGE]) * PAGE + p % PAGE) * 2 * KVN + head * HD] : &k[size_t(p % RING) * KVN + head * HD];
  }
  const uint16_t* value(uint32_t p, uint32_t head) const {
    return whole ? key(p, head) + KVN : &v[size_t(p % RING) * KVN + head * HD];
  }
};

const float kScale = float(1.0 / std::sqrt(double(HD)));

// What drafter_attn_context leaves of part `t` for a row at `r` of a block at position `p`: (m, l, acc[HD]).
void part_twin(const Context& c, const float* q, uint32_t p, uint32_t r, uint32_t head, uint32_t t, float* out) {
  const uint32_t win = c.whole ? 0 : WIN, from = win != 0 && p + 1 > win ? p + 1 - win : 0, first = from / kTile;
  const uint32_t tiles = p == 0 ? 0 : (p - 1) / kTile + 1 - first;
  const uint32_t b0 = first + uint32_t(uint64_t(tiles) * t / PARTS), b1 = first + uint32_t(uint64_t(tiles) * (t + 1) / PARTS);
  float m = -INFINITY, l = 0;
  std::vector<float> acc(HD, 0.0f), s(kTile);
  for (uint32_t b = b0; b < b1; ++b) {
    float top = m;
    for (uint32_t u = 0; u < kTile; ++u) {
      const uint32_t at = b * kTile + u;
      s[u] = -INFINITY;
      if (at < from || at >= p || (win != 0 && uint64_t(at) + win <= uint64_t(p) + r)) continue;
      const uint16_t* const k = c.key(at, head / (NH / NKV));
      float a = 0;
      for (uint32_t d = 0; d < HD; ++d) a = a + q[d] * dfref::bf(k[d]);
      s[u] = a * kScale;
      top = std::fmax(top, s[u]);
    }
    const float f = m == -INFINITY ? 0.0f : dfref::attn_exp(m - top);
    m = top;
    l = l * f;
    for (float& x : acc) x = x * f;
    for (uint32_t u = 0; u < kTile; ++u) {
      const float e = s[u] == -INFINITY ? 0.0f : dfref::attn_exp(s[u] - m);
      l = l + e;
      if (e == 0.0f) continue;
      const uint16_t* const v = c.value(b * kTile + u, head / (NH / NKV));
      for (uint32_t d = 0; d < HD; ++d) acc[d] = acc[d] + e * dfref::bf(v[d]);
    }
  }
  out[0] = m, out[1] = l;
  std::ranges::copy(acc, out + 2);
}

// The attention of the blocks' rows over their contexts and their own rows, as the block recorder launches it.
struct Attended {
  std::vector<float> part;
  std::vector<uint16_t> out;
};
Attended attend(Dev& d, std::span<const Block> blocks, std::span<const Context* const> contexts, const std::vector<float>& q,
                const std::vector<float>& kb, const std::vector<float>& vb) {
  const l0::Mem seqs = d.up(table(blocks)), bq = d.up(q), bk = d.up(kb), bv = d.up(vb),
                part = d.zeros(size_t(NH) * PARTS * M * (HD + 2) * 4), out = d.zeros(size_t(M) * NH * HD * 2);
  const void* const none = nullptr;
  for (uint32_t z = 0; z < blocks.size(); ++z) {
    const Context& c = *contexts[z];
    if (c.whole) {
      const l0::Mem rows = d.up(c.rows), pages = d.up(c.pages);
      d.run(B.context, "drafter_attn_context", HD, NKV, PARTS, seqs.ptr(), z, bq.ptr(), none, none, rows.ptr(), pages.ptr(), 0u,
            kScale, part.ptr());
    } else {
      const l0::Mem k = d.up(c.k), v = d.up(c.v);
      d.run(B.context, "drafter_attn_context", HD, NKV, PARTS, seqs.ptr(), z, bq.ptr(), k.ptr(), v.ptr(), none, none, WIN, kScale,
            part.ptr());
    }
  }
  d.run(B.reduce, "drafter_attn_reduce", HD, NH, M, seqs.ptr(), part.ptr(), bq.ptr(), bk.ptr(), bv.ptr(), kScale, out.ptr());
  return {d.read<float>(part), d.read<uint16_t>(out)};
}

int attention(Dev& d, bool whole) {
  const std::vector<Block> blocks{{0, 16, 5}, {16, 16, 2047}, {32, 9, 4796}, {48, 16, 9001}};
  std::vector<Context> held;
  for (uint32_t z = 0; z < blocks.size(); ++z) held.emplace_back(whole, blocks[z].pos, 100 + 10 * z);
  std::vector<const Context*> contexts;
  for (const Context& c : held) contexts.push_back(&c);
  const std::vector<float> q = random(size_t(M) * NH * HD, -1, 1, 1), kb = random(size_t(M) * KVN, -1, 1, 2),
                           vb = random(size_t(M) * KVN, -2, 2, 3);
  const Attended got = attend(d, blocks, contexts, q, kb, vb);

  size_t parts = 0, checked = 0;
  double worst = 1;
  std::vector<float> want(HD + 2);
  for (uint32_t z = 0; z < blocks.size(); ++z)
    for (uint32_t r = 0; r < blocks[z].rows; ++r)
      for (uint32_t h = 0; h < NH; ++h) {
        const Block& b = blocks[z];
        const float* const qr = &q[(size_t(b.row0 + r) * NH + h) * HD];
        for (uint32_t t = 0; t < PARTS; ++t, checked += HD + 2) {
          part_twin(held[z], qr, b.pos, r, h, t, want.data());
          const float* const at = &got.part[((size_t(h) * PARTS + t) * M + b.row0 + r) * (HD + 2)];
          for (uint32_t i = 0; i < HD + 2; ++i) parts += at[i] != want[i];
        }
        // the row's attention, in double
        const uint32_t kvh = h / (NH / NKV), from = !whole && b.pos + r + 1 > WIN ? b.pos + r + 1 - WIN : 0;
        std::vector<double> score, sum(HD, 0.0);
        const auto dot = [&](auto&& key) {
          double a = 0;
          for (uint32_t i = 0; i < HD; ++i) a += double(qr[i]) * key(i);
          score.push_back(a * kScale);
        };
        for (uint32_t p = from; p < b.pos; ++p) dot([&](uint32_t i) { return double(dfref::bf(held[z].key(p, kvh)[i])); });
        for (uint32_t j = 0; j < b.rows; ++j) dot([&](uint32_t i) { return double(kb[size_t(b.row0 + j) * KVN + kvh * HD + i]); });
        const double top = std::ranges::max(score);
        double all = 0;
        for (size_t s = 0; s < score.size(); ++s) {
          const double w = std::exp(score[s] - top);
          all += w;
          for (uint32_t i = 0; i < HD; ++i)
            sum[i] += w * (s < b.pos - from ? double(dfref::bf(held[z].value(from + uint32_t(s), kvh)[i]))
                                            : double(vb[size_t(b.row0 + s - (b.pos - from)) * KVN + kvh * HD + i]));
        }
        std::vector<float> is, ought;
        for (uint32_t i = 0; i < HD; ++i)
          is.push_back(dfref::bf(got.out[(size_t(b.row0 + r) * NH + h) * HD + i])), ought.push_back(float(sum[i] / all));
        worst = std::min(worst, dfref::cosine(is.data(), ought.data(), HD));
      }

  // the last block alone, at other rows of the table
  const Block from = blocks[2], to{16, from.rows, from.pos};
  const auto moved = [&](const std::vector<float>& of, uint32_t width) {
    std::vector<float> v(of.size(), 0.5f);
    std::copy_n(&of[size_t(from.row0) * width], size_t(from.rows) * width, &v[size_t(to.row0) * width]);
    return v;
  };
  const Context* const its = contexts[2];
  const Attended alone = attend(d, {&to, 1}, {&its, 1}, moved(q, NH * HD), moved(kb, KVN), moved(vb, KVN));
  const size_t row = size_t(NH) * HD, other = size_t(std::memcmp(&alone.out[to.row0 * row], &got.out[from.row0 * row], from.rows * row * 2) != 0);
  std::printf("the attention %s: %zu of %zu values of the parts differ, cosine at least %.7f; a block alone: %s\n",
              whole ? "by position" : "over a ring", parts, checked, worst, other ? "OTHER BITS" : "the same bits");
  return int(parts != 0 || worst < 0.99999 || other != 0);
}

int stores(Dev& d) {
  const std::vector<Block> blocks{{0, 3, 2046}, {16, 9, 100}, {32, 1, 4095}};
  const std::vector<float> kv = random(size_t(M) * 2 * KVN, -2, 2, 11), norm = random(HD, 0.5f, 1.5f, 12);
  const std::vector<uint32_t> pages{2, 0, 1};
  const l0::Mem seqs = d.up(table(blocks)), bkv = d.up(kv), bnorm = d.up(norm), bpages = d.up(pages);
  const std::vector<uint16_t> before(pages.size() * PAGE * 2 * KVN, 0x1234);
  const auto put = [&](std::vector<uint16_t>& to, uint32_t row, uint32_t pos) {
    uint16_t* const at = &to[(size_t(pages[pos / PAGE]) * PAGE + pos % PAGE) * 2 * KVN];
    std::vector<float> k(HD);
    for (uint32_t h = 0; h < NKV; ++h) {
      const float* const x = &kv[size_t(row) * 2 * KVN + h * HD];
      dfref::head_prep(x, norm.data(), HD, B.eps, nullptr, 0, k.data());
      for (uint32_t i = 0; i < HD; ++i) at[h * HD + i] = dfref::rne(k[i]), at[KVN + h * HD + i] = dfref::rne(x[KVN + i]);
    }
  };
  int bad = 0;
  for (uint32_t z = 0; z < blocks.size(); ++z) {
    const l0::Mem rows = d.up(before);
    d.run(B.context, "drafter_context_store", HD, 2 * NKV, M, seqs.ptr(), z, bkv.ptr(), bnorm.ptr(), rows.ptr(), bpages.ptr());
    std::vector<uint16_t> want = before;
    for (uint32_t r = 0; r < blocks[z].rows; ++r) put(want, blocks[z].row0 + r, blocks[z].pos + r);
    bad += differ(d.read<uint16_t>(rows), want) != 0;
  }
  const l0::Mem rows = d.up(before);
  d.run(B.context, "drafter_context_store_prompt", HD, 2 * NKV, 40, bkv.ptr(), bnorm.ptr(), rows.ptr(), bpages.ptr(), 2030u);
  std::vector<uint16_t> want = before;
  for (uint32_t r = 0; r < 40; ++r) put(want, r, 2030 + r);
  bad += differ(d.read<uint16_t>(rows), want) != 0;
  std::printf("the stores by position: %d of 4 differ\n", bad);
  return bad;
}

int prep(Dev& d) {
  const std::vector<Block> blocks{{0, 16, 7}, {16, 16, 900}, {32, 6, 0}};
  const uint32_t taps = B.whole.ctaps, G = H / B.whole.group, KPN = 2 * taps * G, wide = kernels::drafter::kWg;
  const std::vector<float> src = random(size_t(M) * H, -2, 2, 21), co = random(size_t(M) * KPN, -0.3f, 0.3f, 22),
                           base = random(size_t(2) * taps * H, 0, 1, 23);
  const l0::Mem seqs = d.up(table(blocks)), bs = d.up(src), bc = d.up(co), bb = d.up(base), out = d.zeros(size_t(M) * H * 2);
  d.run(B.prep, "drafter_prep_conv", wide, H / wide, M, seqs.ptr(), bs.ptr(), bc.ptr(), bb.ptr(), out.ptr());
  const std::vector<uint16_t> got = d.read<uint16_t>(out);
  size_t conv = 0, turned = 0;
  for (const Block& b : blocks) {
    std::vector<float> want(size_t(b.rows) * H);
    dfref::conv(&src[size_t(b.row0) * H], &co[size_t(b.row0) * KPN], KPN, base.data(), b.rows, H, B.whole.group, taps, want.data());
    for (size_t i = 0; i < want.size(); ++i) conv += got[size_t(b.row0) * H + i] != dfref::rne(want[i]);
  }

  const uint32_t QN = NH * HD, QKVN = QN + 2 * KVN;
  const std::vector<float> qkv = random(size_t(M) * QKVN, -2, 2, 24), norms = random(2 * HD, 0.5f, 1.5f, 25);
  const l0::Mem bqkv = d.up(qkv), bn = d.up(norms), still = d.zeros(HD / 2 * 4), q = d.zeros(size_t(M) * QN * 10),
                kb = d.zeros(size_t(M) * KVN * 4), vb = d.zeros(size_t(M) * KVN * 4);
  d.run(B.prep, "drafter_prep_qkv", HD, NH + 2 * NKV, M, seqs.ptr(), bqkv.ptr(), bn.ptr(), still.ptr(), q.ptr(), kb.ptr(), vb.ptr());
  const std::vector<float> gq = d.read<float>(q), gk = d.read<float>(kb), gv = d.read<float>(vb);
  std::vector<float> want(HD);
  for (const Block& b : blocks)
    for (uint32_t r = b.row0; r < b.row0 + b.rows; ++r)
      for (uint32_t h = 0; h < NH + 2 * NKV; ++h) {
        const float* const x = &qkv[size_t(r) * QKVN + h * HD];
        if (h < NH + NKV) dfref::head_prep(x, &norms[h < NH ? 0 : HD], HD, B.eps, nullptr, 0, want.data());
        else std::copy_n(x, HD, want.begin());
        const float* const is = h < NH ? &gq[size_t(r) * QN + h * HD]
                                : h < NH + NKV ? &gk[size_t(r) * KVN + (h - NH) * HD] : &gv[size_t(r) * KVN + (h - NH - NKV) * HD];
        for (uint32_t i = 0; i < HD; ++i) turned += is[i] != want[i];
      }
  std::printf("the convolution: %zu values differ; heads that are not turned: %zu\n", conv, turned);
  return int(conv != 0 || turned != 0);
}

int candidates(Dev& d) {
  const uint32_t N = B.whole.vocab / 2, R = 5;
  std::vector<float> logits = random(size_t(R) * N, -20, 20, 31);
  for (float& x : logits) x = std::round(x * 512) / 512;   // equal values
  const l0::Mem bl = d.up(logits), top = d.zeros(size_t(R) * (N / 4096) * B.picks * 8), cand = d.zeros(size_t(R) * B.picks * 4),
                val = d.zeros(size_t(R) * B.picks * 4);
  d.run(B.candidates, "drafter_candidate_select1", kernels::drafter::kWg, N / 4096, R, bl.ptr(), top.ptr());
  d.run(B.candidates, "drafter_candidate_values", kernels::drafter::kWg, R, 1u, top.ptr(), cand.ptr(), val.ptr());
  const std::vector<uint32_t> ids = d.read<uint32_t>(cand);
  const std::vector<float> values = d.read<float>(val);
  size_t bad = 0;
  for (uint32_t r = 0; r < R; ++r) {
    const std::vector<dfref::Cand> want = dfref::topk(&logits[size_t(r) * N], N, B.picks, 1.0f, 0.0f);
    for (uint32_t c = 0; c < B.picks; ++c) bad += ids[r * B.picks + c] != want[c].i || values[r * B.picks + c] != want[c].v;
  }
  std::printf("the candidates: %zu of %u differ\n", bad, R * B.picks);
  return bad != 0;
}

// One card as both: a launch that sends into the box it takes from adds its own part twice, and leaves the box empty.
int sums(Dev& d) {
  const uint32_t rows = 37;
  const std::vector<float> own = random(size_t(rows) * H, -3, 3, 41), other = random(size_t(rows) * H, -3, 3, 42);
  std::vector<uint32_t> sent(own.size()), want_sent(own.size());
  for (size_t i = 0; i < own.size(); ++i) {
    std::memcpy(&sent[i], &other[i], 4), std::memcpy(&want_sent[i], &own[i], 4);
    sent[i] = ~sent[i], want_sent[i] = ~want_sent[i];
  }
  const l0::Mem a = d.up(own), b = d.up(own), box = d.zeros(own.size() * 4), in = d.up(sent), state = d.zeros(256);
  d.run(B.sum, "cards_rows_sum", 256, H / 256, rows, a.ptr(), box.ptr(), box.ptr(), state.ptr(), 100000u, H);
  const bool empty = differ(d.read<uint32_t>(box), std::vector<uint32_t>(own.size(), 0)) == 0;
  d.run(B.sum, "cards_rows_sum", 256, H / 256, rows, b.ptr(), box.ptr(), in.ptr(), state.ptr(), 100000u, H);
  std::vector<float> twice, both;
  for (size_t i = 0; i < own.size(); ++i) twice.push_back(own[i] + own[i]), both.push_back(own[i] + other[i]);
  const size_t bad = differ(d.read<float>(a), twice) + differ(d.read<float>(b), both) + differ(d.read<uint32_t>(box), want_sent) +
                     differ(d.read<uint32_t>(state), std::vector<uint32_t>(64, 0));
  std::printf("the cards' sum: %zu values differ, the box %s\n", bad, empty ? "empty" : "NOT EMPTY");
  return int(bad != 0 || !empty);
}
}  // namespace

int main() {
  for (const char* name : {B.prep, B.context, B.reduce, B.candidates, B.sum})
    if (!mqb::blocks::KernelSet::built(name)) {
      std::printf("drafter_rows_kernels_test: SKIP, the build does not hold %s\n", name);
      return 77;
    }
  CHECK_EQ(BLOCK, 16u);
  Dev d;
  const int bad = attention(d, false) + attention(d, true) + stores(d) + prep(d) + candidates(d) + sums(d);
  if (bad == 0) std::puts("drafter_rows_kernels_test OK");
  return bad != 0;
}
