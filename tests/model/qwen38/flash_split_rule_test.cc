// flash_split_rule_test - how Qwen3.8's prompt pass reads the keys (mqb/blocks/attention_reads.h, model/qwen38/attn.h) on the host: the
// span count, which chunks read in spans on one card and on a card of two, the int8 forms they pick, and a longer chunk's launches; and
// the spans a chunk is cut into where they follow its rows and depth.
//
// A split chunk of C rows at `pos` runs one work-group a span of kFoldSpan keys over [0, pos + C), its partials in
// their own scratch (PrefillScratch::pf_split_buffer), planned for every span of the deepest chunk of kSplitMaxRows
// rows: PrefillScratchDims::sizes' pf_split holds them at the default and the trained context, one card and a tp card.
// Every chunk of at most 128 rows from position 1,024 on reads in spans (the settings' prompt.key_spans).
// Also what step_pass takes (step.h, pass_error): two parts of one request with the copy of its state between them, and
// not without it, past the end of its context, or with a gap in its positions.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <span>
#include <vector>

#include "check.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/attn.h"
#include "model/qwen38/step.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"
using model::q38::kFoldSpan;
using mqb::blocks::PromptReads;
using mqb::blocks::SpanCut;

namespace {
void check_parts() {
  const std::function<void(uint32_t)> copy = [](uint32_t) {};
  std::array<int, 3> ctl{};   // a Control a part
  constexpr uint32_t kLen = 65536, kLayers = 64;
  const std::array<model::q38::PrefillSlot, 2> slots{};
  for (const bool own : {false, true}) {   // one run on the buffers' own state, or two requests'
    const model::q38::PrefillSlot* const a = own ? &slots[0] : nullptr;
    std::vector<model::q38::PassRun> pass{{0, 256, 0, &ctl[0], a, nullptr, nullptr, &copy},
                                  {256, 48, 256, &ctl[1], a, nullptr, nullptr, nullptr}};
    if (own) pass.push_back({304, 65, 700, &ctl[2], &slots[1], nullptr, nullptr, nullptr});
    CHECK(model::q38::pass_error(pass, kLen, kLayers) == nullptr);
    CHECK(model::q38::pass_error(pass, 300, kLayers) != nullptr);
    std::vector<model::q38::PassRun> bad = pass;
    bad[0].state_at = nullptr;   // no copy of the state between
    CHECK(model::q38::pass_error(bad, kLen, kLayers) != nullptr);
    bad = pass;
    bad[1].pos += 64;
    CHECK(model::q38::pass_error(bad, kLen, kLayers) != nullptr);
  }
}
}  // namespace

int main() {
  check_parts();
  setenv("B70_EXTRA_KERNELS", "0", 1);   // the launches of every variant's own binary, whatever the build holds beside it
  static_assert(kFoldSpan > 0 && kFoldSpan % 64 == 0);
  CHECK_EQ(SpanCut::count(1, kFoldSpan), 1u);
  CHECK_EQ(SpanCut::count(kFoldSpan, kFoldSpan), 1u);   // the last key is span 0's last
  CHECK_EQ(SpanCut::count(kFoldSpan + 1, kFoldSpan), 2u);
  CHECK_EQ(SpanCut::count(32768 + 16, 2048), 17u);
  // Spans cut from the chunk: as many as fill the card's groups, at least two and at most 16, of whole tiles of 64 keys.
  const PromptReads own = PromptReads::of(model::kMuse15, 2, {});
  CHECK_EQ(own.span(4096, 1, 1, true), 320u);        // 4,097 keys in 16
  CHECK_EQ(own.span(32768, 128, 1, true), 8256u);    // 32,896 keys in 4
  CHECK_EQ(own.span(32768, 384, 1, true), 16576u);   // 33,152 keys in 2
  CHECK_EQ(own.span(32768, 385, 1, true), 0u);
  CHECK_EQ(own.span(4095, 1, 1, true), 256u);        // the chunk's own row reaches position 4,096
  CHECK_EQ(own.span(4094, 1, 1, true), 0u);
  CHECK_EQ(own.span(32768, 128, 1, false), 0u);      // they would round by the chunk
  CHECK_EQ(own.launch({.chunk = 4096}, 0, 4096).rows, 512u);
  CHECK_EQ(own.launch({.chunk = 700}, 512, 188).rows, 188u);

  const model::ModelDesc& one = model::qwen38();
  const model::ModelDesc& tp = model::tp_card_desc(one);
  model::ModelDesc other = one;   // heads no span-fold build is made for
  other.fa_q_heads = 16;
  other.fa_kv_heads = 2;
  CHECK(model::q38::flash_fold_heads(one) && model::q38::flash_fold_heads(tp) && !model::q38::flash_fold_heads(other));

  // every chunk rounds alike
  const auto alike = [](mqb::prefill::Pass pass) { return mqb::blocks::PromptForms::of(model::kQwen38, 1, pass, true); };
  // {pos, C, the span the rule takes}: every chunk of at most kSplitMaxRows rows from 1024 keys, at any depth.
  struct Case {
    uint32_t pos, C, span;
  };
  const Case cases[] = {{4096, 16, kFoldSpan},   {4096, 64, kFoldSpan},   {4096, 128, kFoldSpan},
                        {32768, 16, kFoldSpan},  {32768, 64, kFoldSpan},  {32768, 128, kFoldSpan},
                        {131072, 16, kFoldSpan}, {131072, 64, kFoldSpan}, {131072, 128, kFoldSpan},
                        {262016, 128, kFoldSpan},
                        {1023, 16, 0},           {1024, 16, kFoldSpan},   {32768, 129, 0}};
  const auto span_of = [](const model::ModelDesc& d, uint32_t pos, uint32_t C) { return model::q38::prompt_reads(d).span(pos, C, d.fa_kv_heads, false); };
  for (const model::ModelDesc* d : {&one, &tp})
    for (const Case& c : cases) {
      const uint32_t span = span_of(*d, c.pos, c.C);
      std::printf("%u / %u heads, pos %6u, %3u rows: span %u (%u spans)\n", d->fa_q_heads, d->fa_kv_heads, c.pos, c.C,
                  span, span ? SpanCut::count(c.pos + c.C, span) : 0);
      CHECK_EQ(span, c.span);
      // int8 KV: up to 64 rows the split reads the int8 rows in place; l0-int8 scores by int8 split or whole
      CHECK_EQ(model::q38::prompt_reads(*d).as_they_lie(c.C), c.C <= 64);
      CHECK(model::q38::kv8_int8_scores(*d, alike(mqb::prefill::Pass::L0Int8), c.C));
      CHECK(!model::q38::kv8_int8_scores(*d, alike(mqb::prefill::Pass::L0), c.C));
      CHECK(!model::q38::kv8_int8_scores(other, alike(mqb::prefill::Pass::L0Int8), c.C));
    }
  // The planned partials hold the deepest split chunk's spans: the unnormalised O, m and l of every span of
  // [0, len) at kSplitMaxRows rows (attn.cc spans_of), at 2048 and 4096-row caps, the default and trained context.
  for (const model::ModelDesc* d : {&one, &tp})
    for (const uint32_t len : {32768u, 65536u, 262144u})
      for (const uint32_t cap : {2048u, 4096u}) {
        const uint32_t C = model::q38::kSplitMaxRows, pos = len - C;
        const size_t n = SpanCut::count(len, span_of(*d, pos, C));
        CHECK_EQ(n, size_t(len / kFoldSpan));
        CHECK(model::q38::PrefillScratchDims::sizes(len, *d, cap).pf_split >= n * d->fa_q_heads * C * (256 + 2) * 4);
      }
  CHECK_EQ(model::q38::PrefillScratchDims::sizes(65536, other, 2048).pf_split, size_t(0));
  // The launches of a whole chunk: {heads, pos, C, backend, cache, paged, launches}.
  struct Launches {
    const model::ModelDesc* d;
    uint32_t pos, C;
    mqb::prefill::Pass b;
    mqb::mnemosyne::KvCache kv;
    bool paged;
    size_t n;
  };
  using enum mqb::prefill::Pass;
  using enum mqb::mnemosyne::KvCache;
  constexpr uint32_t deep = 36864;
  for (const Launches& c : {
           Launches{&one, 0, 4096, L0, Bf16, false, 1}, {&one, deep - 4096, 4096, L0, Bf16, false, 1},
           {&one, deep, 4096, L0, Bf16, false, 4}, {&one, deep, 4096, L0, Int8, false, 4},
           {&one, deep, 1100, L0, Bf16, false, 2},
           {&one, 0, 16384, L0Int8, Int8, false, 2}, {&one, 32768, 16384, L0Int8, Int8, false, 3},   // 8192, 2 x 4096
           {&one, 65536, 16384, L0Int8, Int8, false, 4}, {&one, 90112, 8192, L0Int8, Int8, false, 8},
           {&one, 65536, 4096, L0, Bf16, true, 1}, {&one, 65536, 4096, L0, Int8, true, 1},   // paged: the 8-row walk
           {&one, 131072, 4096, L0, Bf16, true, 1}, {&one, 81920, 4096, L0, Int8, true, 2},
           {&tp, 131072, 4096, L0, Int8, true, 1},
           {&one, 0, 4096, L0Int8, Int8, true, 2}, {&one, 24576, 4096, L0Int8, Int8, true, 4},
           {&tp, 65536, 4096, L0, Bf16, false, 1}, {&tp, 65536, 4096, L0, Int8, true, 1},
           {&tp, 0, 16384, L0Int8, Int8, false, 8}, {&tp, 0, 4096, L0Int8, Int8, true, 2}}) {
    const size_t n = model::q38::attn_chunk_launches(*c.d, c.C, c.b == mqb::prefill::Pass::L0Int8, c.pos, c.kv, c.paged);
    std::printf("%u / %u heads, pos %6u, %5u rows%s: %zu launches\n", c.d->fa_q_heads, c.d->fa_kv_heads, c.pos, c.C,
                c.paged ? ", paged" : "", n);
    CHECK_EQ(n, c.n);
  }

  // Launches of one wave, in a build that holds the walk's second binary for them: from their position on, a chunk's
  // last launch its rest; none without it, and none on int8 scores.
  const auto wave_rows = [&](uint32_t pos, uint32_t left, uint32_t C, bool built, bool int8_scores) {
    return model::q38::prompt_reads(one).launch({.pages = true, .int8 = int8_scores, .int8_scores = int8_scores, .wave = built, .chunk = C}, pos, left).rows;
  };
  CHECK_EQ(wave_rows(32768, 4096, 4096, true, false), 320u);
  CHECK_EQ(wave_rows(32768 + 3840, 256, 4096, true, false), 256u);
  CHECK_EQ(wave_rows(32768 - 4096, 4096, 4096, true, false), 4096u);
  CHECK_EQ(wave_rows(32768, 2048, 2048, true, false), 2048u);
  CHECK_EQ(wave_rows(81920, 2048, 2048, true, false), 320u);
  CHECK_EQ(wave_rows(131072, 4096, 4096, false, false), 4096u);
  CHECK_EQ(wave_rows(131072, 4096, 4096, true, true), 1024u);

  // l0-int8's short chunks take the bf16 linears and scores, unless every chunk is to round alike.
  using mqb::blocks::PromptForms;
  for (const model::ProductKind kind : {model::ProductKind::Linears, model::ProductKind::Scores}) {
    CHECK(PromptForms::of(model::kQwen38, 1, L0Int8).int8(kind, 384));
    CHECK(!PromptForms::of(model::kQwen38, 1, L0Int8).int8(kind, 320));
    CHECK(PromptForms::of(model::kQwen38, 2, L0Int8).int8(kind, 320));
    CHECK(!PromptForms::of(model::kQwen38, 2, L0Int8).int8(kind, 256));
    CHECK(PromptForms::of(model::kQwen38, 2, L0Int8, true).int8(kind, 256));
    CHECK(!PromptForms::of(model::kQwen38, 1, L0, true).int8(kind, 320));
  }
  std::puts("flash_split_rule_test OK");
  return 0;
}
