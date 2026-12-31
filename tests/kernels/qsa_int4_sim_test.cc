// qsa_int4_sim_test - the int4 choice of a sparse attention's blocks in the fp32 reference (tools/oracle/qsa_int4.py, read by
// qwen4exp_ref.py forced --selection int4) against the host twin of its kernels (qwen4exp_ref.h, which qwen4exp_kernels_test
// holds bitwise to sparse_attention_select_prep, _score and sparse_attention_select), on the rows of
// tools/oracle/qsa_int4_fixture.py, which this test makes itself. No device.
//   at 4 heads of 128 and 16 of 256: the packed queries of the last rows, every block's packed key, the scores bit for bit,
//   and the chosen blocks, equal scores among them
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/qwen4exp_ref.h"
#include "mqb/loader/safetensors.h"

namespace {
constexpr uint32_t kPositions = 2400, kRows = 6, kRot = 32;

std::vector<float> values(uint32_t seed, size_t n) {   // qsa_int4_fixture.py's value()
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i)
    v[i] = (float(eager_attn_ref::lowbias32(uint32_t(i) + seed * 0x1000000u) & 2047u) - 1024.0f) / 1024.0f;
  return v;
}
void again(std::vector<float>& v) {   // positions 1,200 .. 1,599 are 800 .. 1,199 once more
  const size_t row = v.size() / kPositions;
  std::copy_n(v.begin() + 800 * row, 400 * row, v.begin() + 1200 * row);
}
}  // namespace

int main(int argc, char** argv) {
  const mqb::loader::MappedFile file(argc > 1 ? argv[1] : "tests/kernels/qsa_int4_fixture.safetensors");
  uint64_t head = 0;
  std::memcpy(&head, file.data(), 8);
  std::map<std::string, mqb::loader::TensorInfo> t;
  for (auto& [n, ti] : mqb::loader::SafetensorsSet::parse_header(file.data(), file.size())) t[n] = ti;
  for (const auto& [H, D] : {std::pair{4u, 128u}, std::pair{16u, 256u}}) {
    const auto raw = [&, D](const char* n, size_t bytes) {
      const mqb::loader::TensorInfo& ti = t.at(std::to_string(D) + "." + n);
      CHECK_EQ(ti.end - ti.begin, bytes);
      return file.data() + 8 + head + ti.begin;
    };
    std::vector<float> idx = values(1, size_t(kPositions) * (H + 1) * D), wq = values(2, D), wk = values(3, D),
                       cos = values(4, size_t(kPositions) * kRot), sin = values(5, size_t(kPositions) * kRot);
    for (uint32_t p = 0; p < kPositions; ++p)
      for (uint32_t i = 0; i < (H + 1) * D; ++i) {
        float& x = idx[size_t(p) * (H + 1) * D + i];
        x *= std::ldexp(1.0f, int(p % 13) - 8) * (i % D == 5 ? 32.0f : 1.0f);
        if (p >= 8 && p < 12) x = 0.0f;
      }
    for (std::vector<float>* v : {&idx, &cos, &sin}) again(*v);
    for (std::vector<float>* w : {&wq, &wk})
      for (float& x : *w) x = 1.0f + x / 2;
    const auto rope = [&](uint32_t p) {
      std::vector<float> cs(cos.begin() + p * kRot, cos.begin() + (p + 1) * kRot);
      cs.insert(cs.end(), sin.begin() + p * kRot, sin.begin() + (p + 1) * kRot);
      return cs;
    };
    // codes one a byte and the scales, against packed nibbles with the scales behind them
    const uint32_t G = D / 64, blocks = kPositions / 4, slot = q4ref::qsa_key_slot(D);
    const auto same = [&, D, G](const uint8_t* nib, const uint8_t* scales, const uint8_t* codes, const uint8_t* want) {
      for (uint32_t i = 0; i < D; ++i) CHECK_EQ(q4ref::i4_at(nib, i), int32_t(int8_t(codes[i])));
      CHECK(std::memcmp(scales, want, G * 4) == 0);
    };
    std::vector<uint8_t> slots(size_t(blocks) * slot);
    const uint8_t *kc = raw("key_codes", size_t(blocks) * D), *ks = raw("key_scales", size_t(blocks) * G * 4);
    for (uint32_t b = 0; b < blocks; ++b) {
      std::vector<uint16_t> rows(4 * D), key(D);
      const uint16_t* at[4];
      for (uint32_t j = 0; j < 4; ++j) {
        q4ref::qsa_raw_key(idx.data() + size_t(4 * b + j) * (H + 1) * D, rows.data() + j * D, H, D);
        at[j] = rows.data() + j * D;
      }
      q4ref::qsa_block_key(at, wk.data(), rope(4 * b).data(), key.data(), D);
      q4ref::qsa_key_i4(key.data(), slots.data() + size_t(b) * slot, D);
      same(slots.data() + size_t(b) * slot, slots.data() + size_t(b) * slot + D / 2, kc + size_t(b) * D, ks + size_t(b) * G * 4);
    }
    const uint8_t *qc = raw("q_codes", size_t(kRows) * H * D), *qs = raw("q_scales", size_t(kRows) * H * G * 4),
                  *want = raw("scores", size_t(kRows) * blocks * 4), *chosen = raw("chosen", size_t(kRows) * q4ref::kTopBlocks * 4);
    uint32_t ties = 0;
    for (uint32_t r = 0; r < kRows; ++r) {
      const uint32_t p = kPositions - kRows + r, n = (p + 1) / 4;
      std::vector<float> q(size_t(H) * D), scores(n);
      std::vector<uint8_t> row(size_t(H) * D * 4);
      q4ref::qsa_q(idx.data() + size_t(p) * (H + 1) * D, wq.data(), rope(p).data(), q.data(), H, D);
      q4ref::qsa_q_i4(q.data(), row.data(), H, D);
      for (uint32_t h = 0; h < H; ++h)
        same(row.data() + size_t(h) * D / 2, row.data() + size_t(H) * D / 2 + size_t(h) * G * 4, qc + (size_t(r) * H + h) * D,
             qs + (size_t(r) * H + h) * G * 4);
      for (uint32_t b = 0; b < n; ++b) scores[b] = q4ref::qsa_score_i4(row.data(), slots.data() + size_t(b) * slot, H, D);
      CHECK(std::memcmp(scores.data(), want + size_t(r) * blocks * 4, n * 4) == 0);
      const q4ref::Selection s = q4ref::qsa_select(scores.data(), p);
      CHECK_EQ(s.blocks.size(), size_t(q4ref::kTopBlocks));
      CHECK(std::memcmp(s.blocks.data(), chosen + size_t(r) * q4ref::kTopBlocks * 4, size_t(q4ref::kTopBlocks) * 4) == 0);
      for (uint32_t b = 200; b < 300; ++b) ties += scores[b] == scores[b + 100];
    }
    CHECK(ties > 0);
    std::printf("%u heads of %u: %u blocks' keys, %u rows' queries, scores and choice equal, %u ties among them\n", H, D, blocks,
                kRows, ties);
  }
  return 0;
}
