// The linear layer's block (mqb/blocks/linear.h) on the stand-in driver: no card, no model, no compiled kernel.
//   - a prompt's product over random shapes, and Qwen3.8's linears in both passes, launch for launch what the prompt
//     pass's own walks append (mqb/prefill/gemm_l0.h, linear_l0.h, int8.h): binary, entry, grid, every argument
//   - d1's linears in both passes, launch for launch the calls written out here; Muse's gate || up with its activation inside
//   - what those walks do not have: scales in the product, a 64-column tile, rows whose buffers end behind them, a
//     linear in one launch over all its columns
//   - a step's linear for each weight form and row count: binary, work-group and grid as written here
//   - the binary that takes any number of rows, by the weight's form, and the rows turned in front of a weight stored for them
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/module.h"
#include "l0/null_kernels.h"
#include "l0/ze_null.h"
#include "mqb/blocks/hand_weight.h"
#include "model/qwen38/desc.h"
#include "mqb/blocks/linear.h"
#include "model/qwen38/buffers.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/int8.h"
#include "mqb/prefill/kernels.h"
#include "model/qwen38/linear_l0.h"

namespace {
using mqb::blocks::Gate;
using mqb::blocks::Matrix;
using mqb::blocks::Sums;
using mqb::prefill::Context;
using mqb::prefill::KernelCache;

// The launches `fn` appends to card 0, one a line, without the work-group (the stand-in gives the prompt context one of
// its own for every kernel). A binary that is asked for is made.
std::vector<std::string> launches(const std::function<void()>& fn) {
  for (;;) {
    ze_null::clear();
    try {
      fn();
      break;
    } catch (const std::runtime_error& e) {
      static const std::string missing = "cannot open kernel binary: ";
      const std::string what = e.what();
      const size_t at = what.find(missing);
      if (at == std::string::npos) throw;
      ze_null::make_binary(what.substr(at + missing.size()));
    }
  }
  std::vector<std::string> out;
  const std::string all = ze_null::stream(0);
  static const std::regex group(" gs=[0-9,]+");
  for (size_t b = 0; b < all.size();) {
    const size_t e = std::min(all.find('\n', b), all.size());
    const std::string line = all.substr(b, e - b);
    if (const size_t at = line.find("launch "); at != std::string::npos)
      out.push_back(std::regex_replace(line.substr(at), group, ""));
    b = e + 1;
  }
  return out;
}

void same(const std::vector<std::string>& now, const std::vector<std::string>& was, const std::string& what) {
  CHECK(!now.empty());
  if (now == was) return;
  std::printf("%s: %zu launches, %zu in the walk\n", what.c_str(), now.size(), was.size());
  for (size_t i = 0; i < std::max(now.size(), was.size()); ++i)
    if (i >= now.size() || i >= was.size() || now[i] != was[i]) {
      std::printf("  %zu\n    %s\n    %s\n", i, i < now.size() ? now[i].c_str() : "-", i < was.size() ? was[i].c_str() : "-");
      break;
    }
  CHECK(false);
}

struct Bench {
  l0::Context& ctx;
  l0::CmdList list = l0::CmdList::immediate_async(ctx);
  std::map<std::string, std::shared_ptr<l0::Module>> modules{};
  std::map<std::string, l0::Kernel> kernels{};
  struct Bound {
    std::string binary, entry;
    uint32_t x, y;
  };
  std::vector<Bound> bound{};

  auto kernel() {
    return [this](const std::string& binary, const char* entry) -> l0::Kernel& {
      const std::string key = binary + ":" + entry;
      if (const auto it = kernels.find(key); it != kernels.end()) return it->second;
      std::shared_ptr<l0::Module>& m = modules[binary];
      if (!m) m = ctx.module(::kernels::path(binary));
      return kernels.emplace(key, m->kernel(entry)).first->second;
    };
  }
  auto launch() {
    return [this](l0::Kernel& k, uint32_t x, uint32_t y) {
      bound.push_back({k.binary(), k.name(), x, y});
      list.launch(k, x, y);
    };
  }
};

struct Prompt {
  static constexpr uint32_t kRows = 4096;
  l0::Context& ctx;
  Bench now{ctx};
  Context cx{ctx};
  KernelCache kc{ctx};
  model::q38::PrefillScratch s{ctx, 8192, model::qwen38(), kRows};
  mqb::prefill::Int8State q{ctx, 17408, kRows, true};
  const uint16_t* silu = nullptr;

  explicit Prompt(l0::Context& c) : ctx(c) {
    launches([&] { silu = kc.silu_table(cx); });
  }

  void products() {
    std::mt19937 rng(7);
    const auto pick = [&](uint32_t n) { return uint32_t(rng() % n); };
    l0::Mem a(ctx, l0::MemKind::Device, 1 << 20), b(ctx, l0::MemKind::Device, 1 << 20), c(ctx, l0::MemKind::Device, 1 << 20);
    for (uint32_t i = 0; i < 400; ++i) {
      const uint32_t K = 32 * (1 + pick(300)), N = 256 * (1 + pick(16)), pitch = N + 256 * pick(3);
      const uint32_t kind = pick(3);
      const bool gated = kind == 2;   // gate || up behind its SiLU
      const Sums out = kind == 0 ? Sums::F32 : Sums::Bf16;
      const uint32_t rows = kind == 1 ? 1025 + pick(3000) : 1 + pick(pick(2) ? 1100 : 4096);
      const bool columns_first = pick(2);
      mqb::blocks::DenseProduct p{.K = K, .out = out, .gate = gated ? std::optional(Gate{.table = silu}) : std::nullopt};
      p.order = columns_first ? mqb::blocks::DenseProduct::Order::Columns : mqb::blocks::DenseProduct::Order::Rows;
      const mqb::prefill::GemmBatch g{rows, K, N, 1, K, N, pitch, 0, 0, 0};
      same(launches([&] {
             p.record(now.kernel(), now.launch(), rows, mqb::blocks::round_up(rows, 256), a.ptr(), b.ptr(), N, c.ptr(), pitch);
           }),
           launches([&] {
             if (gated)
               mqb::prefill::gemm_l0_silu(cx, kc, g, a.as<uint16_t>(), b.as<uint16_t>(), c.as<uint16_t>(), pitch, columns_first);
             else
               mqb::prefill::gemm_l0(cx, kc, g, a.as<uint16_t>(), b.as<uint16_t>(), c.as<float>(), false, columns_first,
                           out == Sums::Bf16);
           }),
           "a product of " + std::to_string(rows) + " rows, " + std::to_string(K) + " x " + std::to_string(N));
    }
  }

  // A linear of Qwen3.8's in both passes.
  void linear(uint32_t K, uint32_t N, uint32_t layout, bool gate_up) {
    mqb::blocks::HandWeight w{l0::Mem(ctx, l0::MemKind::Device, size_t(K) * N / 2), nullptr, {K, N, 1, layout},
                           mqb::blocks::WeightKind::Int4};
    if (layout == 0) w.scales = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(K / 64) * N * 2);
    const Matrix m{Matrix::Form::Int4, K, N, w.mem.ptr(), w.scales ? w.scales->ptr() : nullptr, 1, layout};
    const uint16_t* const x = s.resid.as<uint16_t>();
    for (const bool resident : {false, true}) {
      if (resident && !gate_up) launches([&] { model::q38::make_resident_l0(cx, kc, s, mqb::blocks::matrix(w)); });
      const l0::Mem* const slabs = gate_up ? nullptr : s.resident_slabs(w.mem.ptr());
      CHECK_EQ(slabs != nullptr, resident && !gate_up);
      for (const uint32_t rows : {1u, 8u, 33u, 192u, 200u, 320u, 330u, 384u, 385u, 900u, 1024u, 1500u, 2048u, 2049u, 4096u})
        for (const Sums out : {Sums::F32, Sums::Bf16}) {
          if (out == Sums::Bf16 && (gate_up || rows <= kernels::linear::kPfSmallMaxRows)) continue;
          const bool wide = mqb::blocks::round_up(rows, 256) > 2048;
          mqb::blocks::PromptLinear p{.w = m, .direct_most = kernels::linear::kPfQ4MaxRows, .slab = s.slab_buffer().ptr(), .unpacked = slabs ? slabs->ptr() : nullptr};
          p.product.out = gate_up ? Sums::Bf16 : out;
          if (gate_up) p.product.gate = Gate{.table = silu};
          if (wide) p.product.order = mqb::blocks::DenseProduct::Order::Columns;
          void* const to = gate_up ? s.x.ptr() : s.partials.ptr();
          same(launches([&] {
                 p.record(now.kernel(), now.launch(),
                          [&](void* at, uint32_t n0, uint32_t) {
                            mqb::blocks::unpack_int4(now.kernel(), now.launch(), m, at, n0, wide);
                          },
                          rows, Prompt::kRows, x, to, gate_up ? N / 2 : N);
               }),
               launches([&] {
                 if (gate_up) model::q38::linear_l0_silu(cx, kc, s, mqb::blocks::matrix(w), x, rows, s.x.as<uint16_t>(), N / 2);
                 else model::q38::linear_l0(cx, kc, s, mqb::blocks::matrix(w), x, rows, nullptr, out == Sums::Bf16);
               }),
               std::to_string(K) + " x " + std::to_string(N) + ", " + std::to_string(rows) + " rows");
        }
    }

    const uint32_t Kq = mqb::blocks::rotated(K);
    const std::pair<l0::Mem, l0::Mem>* scales = nullptr;
    launches([&] { scales = &q.scales(cx, kc, mqb::blocks::matrix(w)), q.signs_f32(Kq); });
    for (const bool resident : {false, true}) {
      if (resident) launches([&] { q.make_resident(cx, kc, mqb::blocks::matrix(w)); });
      const l0::Mem* const slabs = q.resident(w.mem.ptr());
      for (const uint32_t rows : {5u, 100u, 256u, 700u, 1024u, 1300u, 2048u, 3000u, 4096u})
        for (const Sums out : {Sums::F32, Sums::Bf16, Sums::Residual}) {
          if (gate_up && out == Sums::Residual) continue;
          const uint32_t M = mqb::blocks::round_up(rows, 256);
          // the residual's kernel stores the rows that are there; the walk takes its work-groups from the padded rows
          const uint32_t stored = out == Sums::Residual ? (rows % 256 == 0 ? rows : 0) : M;
          if (stored == 0) continue;
          for (const bool f32 : {false, true}) {
            if (f32 && gate_up) continue;
            void* const to = out == Sums::Residual           ? s.resid.ptr()
                             : !gate_up                      ? s.partials.ptr()
                             : out == Sums::F32              ? static_cast<void*>(q.f32_rows())
                                                             : s.x.ptr();
            const mqb::blocks::PromptInt8 p{.weight = {m, q.sign_bits(Kq).ptr(), scales->second.ptr()},
                                       .scales = scales->first.ptr(),
                                       .out = out,
                                       .gate = gate_up ? std::optional(Gate{.table = silu}) : std::nullopt,
                                       .columns = std::min(N, q.max_k() / Kq * kernels::linear::kPfSlabWidth),
                                       .slab = q.w8_slab().ptr(),
                                       .unpacked = slabs ? slabs->ptr() : nullptr};
            const float* const xf = f32 ? q.f32_rows() : nullptr;
            same(launches([&] {
                   mqb::blocks::RotatedRows{K, f32}.record(now.kernel(), now.launch(), M, f32 ? static_cast<const void*>(xf) : x,
                                                      q.signs_f32(Kq).ptr(), q.xq().ptr(), q.xs().ptr());
                   p.record(now.kernel(), now.launch(), stored, q.xq().ptr(), q.xs().ptr(), to, gate_up ? N / 2 : N);
                 }),
                 launches([&] {
                   if (gate_up)
                     mqb::prefill::linear_i8_silu(cx, kc, s.linear_rows(), q, mqb::blocks::matrix(w), x, rows, s.x.as<uint16_t>(), N / 2, false,
                                        out == Sums::F32 ? q.f32_rows() : nullptr);
                   else
                     mqb::prefill::linear_i8(cx, kc, s.linear_rows(), q, mqb::blocks::matrix(w), x, rows, nullptr, out == Sums::Residual ? s.resid.as<uint16_t>() : nullptr,
                                   out == Sums::Bf16, false, xf);
                 }),
                 "int8, " + std::to_string(K) + " x " + std::to_string(N) + ", " + std::to_string(rows) + " rows");
          }
        }
    }
  }

  // d1's linears, each in one launch over all its columns: the short tiles up to 2^20 outputs, and in the int8 pass groups
  // of 8 row blocks where the columns are more than one wave.
  void one_launch(uint32_t K, uint32_t N, bool gated) {
    using mqb::prefill::arg_val;
    using mqb::prefill::PtrArg;
    l0::Mem a(ctx, l0::MemKind::Device, 1 << 20), b(ctx, l0::MemKind::Device, 1 << 20), c(ctx, l0::MemKind::Device, 1 << 20);
    const uint32_t ld = mqb::blocks::round_up(N, 256), Kq = mqb::blocks::rotated(K), pitch = gated ? N / 2 : ld;
    const uint32_t most = std::min(kernels::linear::kPfSmallMaxRows, (1u << 20) / ld);
    const std::optional<Gate> gate = gated ? std::optional(Gate{.table = silu}) : std::nullopt;
    for (const uint32_t rows : {1u, 64u, 100u, 128u, 200u, 256u, 315u, 512u, 768u, 1024u, 1500u, 4096u, 8192u}) {
      const uint32_t M = mqb::blocks::round_up(rows, 256);
      const std::string what = "in one launch, " + std::to_string(K) + " x " + std::to_string(N) + ", " + std::to_string(rows) + " rows";
      const mqb::prefill::GemmBatch g{rows, K, ld, 1, K, ld, gated ? 0 : ld, 0, 0, 0};
      same(launches([&] {
             mqb::blocks::DenseProduct{.K = K, .out = gated ? Sums::Bf16 : Sums::F32, .small_most = most, .gate = gate}.record(
                 now.kernel(), now.launch(), rows, M, a.ptr(), b.ptr(), ld, c.ptr(), pitch);
           }),
           launches([&] {
             if (gated)
               mqb::prefill::gemm_l0_silu(cx, kc, g, a.as<uint16_t>(), b.as<uint16_t>(), c.as<uint16_t>(), pitch, false, most);
             else
               mqb::prefill::gemm_l0(cx, kc, g, a.as<uint16_t>(), b.as<uint16_t>(), c.as<float>(), false, false, false, most);
           }),
           what);
      const bool wide = ld / 256 > 8;
      const uint32_t tile = wide ? 128 : kernels::linear::pf_gemm_i8_wg_m(Kq, ld, M);
      const std::string sums = gated ? "linear_prompt_int8_SILU" : "linear_prompt_int8_B16";
      const std::string binary = wide          ? kernels::linear::pf_gemm_i8_m128_rg8_variant(sums)
                                 : tile == 128 ? kernels::linear::pf_gemm_i8_m128_variant(sums)
                                               : sums;
      const mqb::blocks::Int8Product p{.K = Kq, .N = ld, .out = Sums::Bf16, .gate = gate, .row_groups = wide};
      CHECK_EQ(p.tile(M), tile);
      same(launches([&] { p.record(now.kernel(), now.launch(), M, a.ptr(), b.ptr(), c.ptr(), 4096, a.ptr(), ld, c.ptr(), pitch); }),
           launches([&] {
             // an argument is the address of its value: each lives until the launch has read it
             const PtrArg rows_at(a.ptr()), scales_at(b.ptr()), words_at(c.ptr()), table(silu);
             const uint32_t half = Kq / 2, words_pitch = 4096;
             std::vector<mqb::prefill::KernelArg> args{rows_at, scales_at, words_at, rows_at, words_at, arg_val(M), arg_val(Kq), arg_val(ld),
                                                       arg_val(half), arg_val(words_pitch), arg_val(pitch)};
             if (gated) args.push_back(table);
             cx.launch(kc(binary, "linear_prompt_int8"), M / tile, ld / 256, 1, std::span<const mqb::prefill::KernelArg>(args));
           }),
           "int8, " + what);
    }
  }

  void check(const std::vector<Bench::Bound>& want, const std::function<void()>& fn, const char* what) {
    launches([&] { now.bound.clear(), fn(); });
    bool good = now.bound.size() == want.size();
    for (size_t i = 0; good && i < want.size(); ++i) {
      const Bench::Bound &a = now.bound[i], &b = want[i];
      good = a.binary == b.binary && a.entry == b.entry && a.x == b.x && a.y == b.y;
    }
    if (good) return;
    std::printf("%s\n", what);
    for (const Bench::Bound& b : now.bound) std::printf("  %s %s %u %u\n", b.binary.c_str(), b.entry.c_str(), b.x, b.y);
    CHECK(false);
  }

  void others() {
    const auto k = now.kernel();
    const auto l = now.launch();
    l0::Mem m(ctx, l0::MemKind::Device, 1 << 20);
    const auto skip = [](void*, uint32_t, uint32_t) {};
    // scales in the product; rows whose buffers end behind them: the 16-row tile where the 32-row one passes them
    mqb::blocks::PromptLinear p{.w = {Matrix::Form::Int8, 4608, 2304, m.ptr(), m.ptr()}, .slab = m.ptr()};
    p.product.column_scales = m.as<float>();
    p.product.narrow = "narrow";
    check({{"linear_prompt_bf16_short_A2_B2_S4_CS", "linear_prompt_bf16_short", 8, 63},
           {"linear_prompt_bf16_short_A2_B2_S4_CS", "linear_prompt_bf16_short", 8, 63},
           {"linear_prompt_bf16_short_A2_B2_S4_CS", "linear_prompt_bf16_short", 2, 63}},
          [&] { p.record(k, l, skip, 1008, 1008, m.ptr(), m.ptr(), 2304); }, "scales in the product");
    p.columns = 2304;
    check({{"linear_prompt_bf16_T0_CS", "linear_prompt_bf16", 16, 9}}, [&] { p.record(k, l, skip, 4096, 4096, m.ptr(), m.ptr(), 2304); },
          "all columns at once");
    p.product.column_scales = nullptr;
    check({{"linear_prompt_bf16_short_A2_B2_S4", "linear_prompt_bf16_short", 18, 63}},
          [&] { p.record(k, l, skip, 1008, 1008, m.ptr(), m.ptr(), 2304); }, "no room for the 32-row tile");
    check({{"linear_prompt_bf16_short_A4_B2_S4", "linear_prompt_bf16_short", 18, 32}},
          [&] { p.record(k, l, skip, 1008, 1024, m.ptr(), m.ptr(), 2304); }, "room for it");
    // 64 columns left over, and more rows than the short chunks' tiles are fastest for
    p.w.N = 1088, p.columns = 1024;
    check({{"linear_prompt_bf16_T0", "linear_prompt_bf16", 8, 4}, {"narrow", "linear_prompt_bf16_short", 1, 128}},
          [&] { p.record(k, l, skip, 2048, 2048, m.ptr(), m.ptr(), 1088); }, "a 64-column tile");
    // one launch for every row count, bf16 out, the work-groups in groups of rows
    mqb::blocks::DenseProduct g{.K = 4096, .out = Sums::Bf16, .order = mqb::blocks::DenseProduct::Order::RowGroups};
    check({{"linear_prompt_bf16_T0_B16_RG8", "linear_prompt_bf16", 2, 32}},
          [&] { g.record(k, l, 300, 512, m.ptr(), m.ptr(), 8192, m.ptr(), 8192); }, "row groups");
    // gate, then up, the activation read from an fp32 table: the plain product's launch, half the output's pitch and the
    // table behind its arguments; few rows take the same tile
    const Gate halves{.table = m.as<uint8_t>() + 4096, .f32 = true, .lie = Gate::Lie::Halves};
    g.gate = halves;
    check({{"silu_tab_linear_prompt_bf16_T0_B16_RG8", "linear_prompt_bf16", 2, 32}},
          [&] { g.record(k, l, 300, 512, m.ptr(), m.ptr(), 8192, m.ptr(), 4096); }, "row groups, the activation inside");
    check({{"silu_tab_linear_prompt_bf16_T0_B16_RG8", "linear_prompt_bf16", 1, 32}},
          [&] { g.record(k, l, 17, 512, m.ptr(), m.ptr(), 8192, m.ptr(), 4096); }, "few rows, the activation inside");
    mqb::blocks::PromptPacked4 codes{.w = {Matrix::Form::Packed4, 6656, 39936, m.ptr(), m.ptr()},
                                     .build = {"linear_prompt_int8_int4_offset_RG8", "linear_prompt_int8_int4_offset", 512},
                                     .rows_a_group = 128, .columns = 256};
    codes.w.offsets = m.ptr();
    const auto int8_rows = [&] { codes.record_int8(k, l, 300, m.ptr(), m.ptr(), m.ptr(), m.ptr()); };
    check({{"linear_prompt_int8_int4_offset_RG8", "linear_prompt_int8_int4_offset", 3, 156}}, int8_rows, "over the codes");
    const std::vector<std::string> plain = launches(int8_rows);
    codes.gate = halves;
    check({{"silu_tab_linear_prompt_int8_int4_offset_RG8", "linear_prompt_int8_int4_offset", 3, 156}}, int8_rows,
          "over the codes, the activation inside");
    const std::vector<std::string> inside = launches(int8_rows);
    CHECK(plain.size() == 1 && inside.size() == 1);
    CHECK(plain[0].contains(" 9=009c0000 10=009c0000"));      // N and the pitch, 39,936
    CHECK(inside[0].contains(" 9=009c0000 10=004e0000 11="));   // ... 19,968, and the table
    CHECK(inside[0].substr(inside[0].find(" 11=")).contains("+4096"));
    // rotated columns made at load, all in one launch, the rows that are there
    const mqb::blocks::Int8Product i8{.K = 5120, .N = 4672};
    check({{"linear_prompt_int8", "linear_prompt_int8", 3, 19}},
          [&] { i8.record(k, l, 700, m.ptr(), m.ptr(), m.ptr(), 4864, m.ptr(), 4672, m.ptr(), 4672); }, "int8, one launch");
  }
};

// One step's linear: what it binds, its work-group, and its launches.
struct Step {
  mqb::blocks::StepLinear linear;
  uint32_t rows;
  std::string binary;
  uint32_t lanes, x, y, launches = 1;
};

void steps(l0::Context& ctx) {
  constexpr auto kInt4 = Matrix::Form::Int4, kInt8 = Matrix::Form::Int8, kBf16 = Matrix::Form::Bf16;
  constexpr auto kPacked4 = Matrix::Form::Packed4, kDense = Matrix::Form::Dense;
  l0::Mem m(ctx, l0::MemKind::Device, 1 << 20);
  const auto w = [&](Matrix::Form f, uint32_t K, uint32_t N, uint32_t slices = 1, uint32_t layout = 0) {
    return Matrix{f, K, N, m.ptr(), layout == 1 ? nullptr : m.ptr(), slices, layout};
  };
  // the build holds the packed weights' binaries for 32 rows
  for (const bool three : {false, true}) std::ofstream(kernels::path(kernels::linear::packed4_variant(32, three,
      false))) << "32";
  std::ofstream(kernels::path(kernels::linear::packed4_variant(32, false, true))) << "32";
  const std::string fq4 = kernels::linear::kPacked4Entry;
  const std::vector<Step> table{
      // int4 in partial sums, over all its row counts: the in-work-group split, the wide lists' kernels
      {{.w = w(kInt4, 5120, 34816, 8)}, 1, "linear_rows_M1_K5120_N34816_S1_L0_wg_mg_b2d", 256, 1088, 1},
      {{.w = w(kInt4, 5120, 34816, 8)}, 32, "linear_rows_wide_M32_K5120_N34816_S1_L0_wg_mg_b2d_rc32_pf1_g256", 256, 1088, 1},
      {{.w = w(kInt4, 6144, 5120, 4)}, 4, "linear_rows_M4_K6144_N5120_S4_L0_mg_b2d", 64, 80, 4},
      {{.w = w(kInt4, 6144, 5120, 4)}, 32, "linear_rows_wide_M32_K6144_N5120_S4_L0_mg_b2d_sw_pf2", 64, 80, 4},
      {{.w = w(kInt4, 5120, 16384, 1, 1)}, 2, "linear_rows_M2_K5120_N16384_S1_L1_mg", 64, 256, 1},
      {{.w = w(kInt4, 2560, 8192)}, 4, "linear_rows_M4_K2560_N8192_S1_L0_ko_mg_b2d", 256, 256, 1},
      {{.w = w(kInt4, 2560, 8192)}, 16, "linear_rows_M16_K2560_N8192_S1_L0_mg_g256", 64, 128, 1},
      {{.w = w(kInt4, 2048, 6144, 1, 4)}, 8, "linear_rows_M8_K2048_N6144_S1_L4_g256", 64, 96, 1},
      // one row: the row lists' kernel, the one-row kernel where the weight is not built for it or where it is asked for
      {{.w = w(kInt4, 2048, 2048, 4)}, 1, "linear_rows_M1_K2048_N2048_S1_L0_wg_mg_b2d", 256, 64, 1},
      {{.w = w(kInt4, 2560, 16384)}, 1, "linear_step_int4_M1_K2560_N16384_S1_L0", 64, 256, 1},
      {{.w = w(kInt4, 17408, 5120, 4), .one_row = true}, 1, "linear_step_int4_M1_K17408_N5120_S4_L0", 64, 80, 4},
      // int8, a scale an output
      {{.w = w(kInt8, 5120, 248320)}, 2, "linear_rows_int8_M2_K5120_N248320_wg", 256, 7760, 1},
      {{.w = w(kInt8, 5120, 248320)}, 32, "linear_rows_int8_M32_K5120_N248320_wg_g256", 256, 7760, 1},
      {{.w = w(kInt8, 2304, 200064)}, 1, "linear_rows_int8_M1_K2304_N200064", 64, 3126, 1},
      {{.w = w(kInt8, 2304, 1024)}, 1, "linear_step_int8_M1_K2304_N1024", 64, 16, 1},
      {{.w = w(kInt8, 2304, 1024)}, 3, "linear_rows_int8_M3_K2304_N1024", 64, 16, 1},
      {{.w = w(kInt8, 2304, 64), .one_row = true, .input_split = 16}, 1, "linear_step_int8_M1_K2304_N64_KS", 1024, 1, 1},
      {{.w = w(kInt8, 2304, 64), .one_row = true, .input_split = 16}, 8, "linear_step_int8_M8_K2304_N64", 1024, 1, 1},
      // bf16: few outputs split K, rows in groups, the outputs somebody reads, rows in several launches
      {{.w = w(kBf16, 5120, 248320)}, 1, "linear_step_bf16_M1_K5120_N248320", 64, 3880, 1},
      {{.w = w(kBf16, 5120, 128)}, 1, "linear_step_bf16_M1_K5120_N128_C16_S16", 256, 8, 1},
      {{.w = w(kBf16, 5120, 128), .groups = {8, "_RG"}}, 32, "linear_step_bf16_M8_K5120_N128_C16_S16_RG", 256, 4, 8},
      {{.w = w(kBf16, 2048, 272), .groups = {4, "_RGS"}}, 16, "linear_step_bf16_M4_K2048_N272_C16_S16_RGS", 256, 4, 17},
      {{.w = w(kBf16, 2048, 128), .columns = 64}, 2, "linear_step_bf16_M2_K2048_N128_C16_S16", 256, 4, 1},
      {{.w = w(kBf16, 5120, 128), .at_once = 32}, 64, "linear_step_bf16_M32_K5120_N128_C16_S16", 256, 8, 1, 2},
      {{.w = w(kBf16, 2304, 3072), .tiling = {16, 16}}, 8, "linear_step_bf16_M8_K2304_N3072_C16_S16", 256, 192, 1},
      // packed 4-bit groups: any row count, 32 a launch, in pairs of column tiles past 16 where that is asked for
      {{.w = w(kPacked4, 6656, 3072)}, 5, fq4 + "_M8", 0, 192, 1},
      {{.w = w(kPacked4, 6656, 3072), .pairs = true}, 16, fq4, 0, 192, 1},
      {{.w = w(kPacked4, 6656, 3072)}, 17, fq4 + "_KS4_M32", 0, 192, 1},
      {{.w = w(kPacked4, 6656, 3072), .pairs = true}, 48, fq4 + "_KS4_M32_C2", 0, 96, 1, 2},
      {{.w = w(kPacked4, 6656, 3056), .pairs = true}, 32, fq4 + "_KS4_M32", 0, 191, 1},
      {{.w = w(kPacked4, 9984, 6656), .three = true}, 8, fq4 + "_KS3_M8", 0, 416, 1},
      {{.w = w(kPacked4, 9984, 6656), .three = true}, 16, fq4 + "_KS3_M16", 0, 416, 1},
      {{.w = w(kPacked4, 9984, 6656), .three = true, .pairs = true}, 32, fq4 + "_KS3_M32", 0, 416, 1},
      // dense bf16: 16 rows a launch
      {{.w = w(kDense, 6656, 256)}, 40, kernels::linear::kDenseRowsVariant, 64, 16, 1, 3},
  };
  Bench b{ctx};
  bool good = true;
  for (const Step& s : table) {
    const mqb::blocks::Binding at = s.linear.bind(std::min(s.rows, s.linear.at_once ? s.linear.at_once : s.rows));
    b.bound.clear();
    launches([&] { b.bound.clear(), s.linear.record(b.kernel(), b.launch(), s.rows, m.ptr(), m.ptr()); });
    if (at.binary == s.binary && at.lanes == s.lanes && at.x == s.x && at.y == s.y && b.bound.size() == s.launches &&
        b.bound[0].binary == s.binary)
      continue;
    good = false;
    std::printf("%u x %u, %u rows: \"%s\", %u, %u, %u, %zu launches\n", s.linear.w.K, s.linear.w.N, s.rows,
                at.binary.c_str(), at.lanes, at.x, at.y, b.bound.size());
  }
  CHECK(good);

  // outputs [2048, 3072) of a packed weight of 3,072: the rows, K, the outputs, the first of them and the whole weight's,
  // and the second launch's rows behind the first's
  Matrix part = w(kPacked4, 6656, 1024);
  part.offsets = m.ptr(), part.first = 2048, part.of = 3072;
  const std::vector<std::string> cut = launches(
      [&] { mqb::blocks::StepLinear{.w = part}.record(b.kernel(), b.launch(), 40, m.ptr(), m.as<uint8_t>() + 512); });
  CHECK_EQ(cut.size(), size_t(2));
  const auto has = [](const std::string& s, const std::string& with) { return s.find(with) != std::string::npos; };
  CHECK(has(cut[0], "5=20000000 6=001a0000 7=00040000 8=00080000 9=000c0000"));
  CHECK(has(cut[1], "5=08000000 6=001a0000 7=00040000 8=00080000 9=000c0000"));
  CHECK(has(cut[0], "+512 5="));
  CHECK(has(cut[1], "+" + std::to_string(32 * 6656 * 2) + " 1="));
  CHECK(has(cut[1], "+" + std::to_string(512 + 32 * 1024 * 4) + " 5="));

  // int8 codes over a packed weight: 16 rows a launch, 16 outputs a work-group, which has the size the binary requires; the
  // binary of the weight's shape where the build holds one
  Matrix codes = w(kPacked4, 6656, 3072);
  codes.offsets = m.ptr();
  using mqb::blocks::Rows;
  const Rows rows{.form = Rows::Form::Int8, .data = m.ptr(), .scales = m.ptr(), .sums = m.ptr()};
  const std::string any = "linear_rows_int8_int4_offset_M16", own = "K6656_N3072_" + any;
  std::filesystem::remove(kernels::path(own));
  for (const std::string& binary : {any, own}) {
    if (binary == own) std::ofstream(kernels::path(own)) << own;
    launches([&] { b.bound.clear(), mqb::blocks::StepLinear{.w = codes}.record(b.kernel(), b.launch(), 20, rows, m.ptr()); });
    CHECK(ze_null::stream(0).contains(" gs=" + std::to_string(ze_null::kGroup) + ",1,1 n=192,1,1 "));
    CHECK_EQ(b.bound.size(), size_t(2));
    for (const Bench::Bound& l : b.bound) CHECK(l.binary == binary && l.x == 192 && l.y == 1);
  }
  codes.N = 2048;
  launches([&] { b.bound.clear(), mqb::blocks::StepLinear{.w = codes}.record(b.kernel(), b.launch(), 1, rows, m.ptr()); });
  CHECK(b.bound.size() == 1 && b.bound[0].binary == any && b.bound[0].x == 128);
}

// The one binary for any number of rows, by the weight's form; and the rows in front of a weight that is stored for turned ones.
void rows_linear(l0::Context& ctx) {
  using mqb::blocks::HadamardRows, mqb::blocks::RowsLinear;
  Bench now{ctx};
  l0::Mem w(ctx, l0::MemKind::Device, 4096), x(ctx, l0::MemKind::Device, 4096), y(ctx, l0::MemKind::Device, 4096), to(ctx, l0::MemKind::Device, 4096);
  const auto bound = [&](const std::function<void()>& fn) {
    launches([&] { now.bound.clear(), fn(); });
    return now.bound;
  };
  for (const auto& [form, layout, binary] : {std::tuple{Matrix::Form::Bf16, 0u, "linear_rows_tiles_bf16"}, std::tuple{Matrix::Form::Fp8, 0u, "linear_rows_tiles_fp8"},
                                             std::tuple{Matrix::Form::Int4, 1u, "linear_rows_tiles_int4"}})
    for (const uint32_t rows : {1u, 8u, 9u, 16u, 31u, 64u}) {
      Matrix m{.form = form, .K = 768, .N = 3072, .data = w.ptr(), .layout = layout};
      const auto product = bound([&] { RowsLinear{m}.record(now.kernel(), now.launch(), rows, x.ptr(), y.ptr()); });
      CHECK(product.size() == 1 && product[0].entry == "linear_rows_tiles" && product[0].binary.contains(binary));
      const uint32_t each = product[0].binary.ends_with("_R16") ? 16 : 8;   // the rows a work-group takes
      CHECK(each == 8 || rows > 8);
      CHECK(product[0].x == 3072 / 16 && product[0].y == (rows + each - 1) / each);
      const auto columns = bound([&] { RowsLinear{m}.unpack(now.kernel(), now.launch(), y.ptr(), 1024, 1024); });
      CHECK(columns.size() == 1 && columns[0].entry == "linear_rows_unpack" && columns[0].x == 64 && columns[0].y == 48);
      const void* read = nullptr;
      CHECK(launches([&] { read = HadamardRows::record(now.kernel(), now.launch(), rows, m, x.ptr(), to.ptr()); }).empty());
      CHECK(read == x.ptr());
      m.hadamard = 128;
      const auto turned = bound([&] { read = HadamardRows::record(now.kernel(), now.launch(), rows, m, x.ptr(), to.ptr()); });
      CHECK(read == to.ptr() && turned.size() == 1 && turned[0].entry == "experts_rotate_int3_x" && turned[0].x == 6 && turned[0].y == rows);
      CHECK(turned[0].binary.contains("experts_rotate_int3_x_D768"));
    }
  for (const Matrix& m : {Matrix{.form = Matrix::Form::Int4, .K = 768, .N = 3072}, Matrix{.form = Matrix::Form::Packed4, .K = 768, .N = 3072}}) {
    bool refused = false;
    try {
      (void)RowsLinear{m}.binary();
    } catch (const std::logic_error&) {
      refused = true;
    }
    CHECK(refused);
  }
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  unsetenv("B70_EXTRA_KERNELS");      // binaries for one shape are among what is tested
  ze_null::cards(1);
  ze_null::make_binaries();
  l0::Context ctx(0);
  steps(ctx);
  rows_linear(ctx);
  Prompt p(ctx);
  p.products();
  for (const mqb::blocks::GemvShape& s : {model::qwen38().shape(mqb::blocks::LinearId::GateUp), model::qwen38().shape(mqb::blocks::LinearId::Down),
                                    model::qwen38().shape(mqb::blocks::LinearId::QkvZ), model::qwen38().shape(mqb::blocks::LinearId::OProj)})
    p.linear(s.K, s.N, s.layout, s.N == model::qwen38().shape(mqb::blocks::LinearId::GateUp).N);
  p.one_launch(2048, 6144, false);    // the convolution's inputs
  p.one_launch(2048, 3264, false);    // q || k || v || gate
  p.one_launch(2048, 15360, true);    // gate || up
  p.one_launch(7680, 2048, false);    // down
  p.others();
  std::printf("blocks_linear_test OK\n");
  return 0;
}
