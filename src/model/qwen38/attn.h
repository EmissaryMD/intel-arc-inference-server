#pragma once
#include <cstddef>
#include <cstdint>

#include "model/qwen38/buffers.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/attention_reads.h"
#include "mqb/blocks/prompt_product.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/pass.h"

namespace model::q38 {

// Qwen3.8's prompt attention on the attention block (mqb/blocks/attention.h): the writer, the causal walk over the cache and
// the output's gate at the model's heads - the descriptor's, 24 q / 4 kv on one card and 12 / 2 on a card of two - and
// here the measured rule of which form of the walk a chunk takes at which depth.
namespace attn {
inline constexpr uint32_t kHeadDim = model::Qwen35::kFaHeadDim;   // 256
}  // namespace attn

// A layer's cache as the attention block binds it.

// The rows of a head's slot of the attention's output (PrefillScratch::pf_o) for a chunk of C rows: padded to 256.
inline uint32_t attn_rows(uint32_t C) { return mqb::prefill::pad256(C); }

// How its kernels read a chunk's keys (mqb/blocks/attention_reads.h; from which rows and positions on in which way, the settings say:
// prompt.key_spans, prompt.read_launches). Every launch is the span-fold build (kernels::attention::span_fold, attention/prompt_fold.h):
// a row's keys fall in fixed absolute spans of kFoldSpan keys, each span's softmax from fresh accumulators, folded in ascending order, in
// the walks, which fold at every span boundary they cross, and in the spans side by side, which attention_prompt_merge folds. So a row's
// attention is the same bits in a whole chunk, in a short one and at any chunk start, and a prefix cache hit's tail from the 64-grid rounds
// as the same rows of a cold run. A chunk in spans runs a work-group a span per 8 rows and kv head; their partials have a scratch of their
// own (PrefillScratch::pf_split_buffer), planned for every span of the deepest chunk of kSplitMaxRows rows.
inline constexpr uint32_t kFoldSpan = model::q38::PrefillScratchDims::kFoldSpan;
inline constexpr uint32_t kSplitMaxRows = model::q38::PrefillScratchDims::kSplitMaxRows;
static_assert(kFoldSpan > 0 && kFoldSpan % mqb::blocks::SpanCut::kTile == 0, "a fold span is whole 64-key tiles");
// The span-fold forms exist at these heads: one card's, and a card's of two.
inline bool flash_fold_heads(const model::ModelDesc& d) {
  return (d.fa_q_heads == 24 && d.fa_kv_heads == 4) || (d.fa_q_heads == 12 && d.fa_kv_heads == 2);
}
inline mqb::blocks::PromptReads prompt_reads(const model::ModelDesc& d) {
  return mqb::blocks::PromptReads::of(model::kQwen38, d.fa_q_heads == 24 ? 1 : 2, {.keys = kFoldSpan});
}
// The walk of a whole chunk of `C` rows, as the settings tell walks apart. `paged`: over a request's pages. Launches of one wave (the
// work-groups the card holds at once, 40 a kv head) are the 8-row walk's over one card's paged cache, in a build that holds its second
// binary for the use "wave" (kernels::variant_for).
mqb::blocks::PromptReads::Walk walk_of(const model::ModelDesc& d, uint32_t C, mqb::mnemosyne::KvCache kv, bool int8_scores, bool paged);

// (1) q/k RMSNorm, partial RoPE, and the chunk's K/V written into the cache `kv` (one layer's rows, bf16 or int8 with
//     their fp16 scales) at absolute positions [pos, pos + C). Reads `pos` and `n_active` out of the shared `Control`
//     block, which the caller has already set (and waited for). Writes `s.pf_q`: bf16 [C][q-heads][256], over the int8
//     cache rotated as its rows are. One launch.
//     `heads`: whose heads the products hold, the scratch's model or the MTP head's.
//     `pages` (a sequence slot's KV page table, its first entry - mqb/mnemosyne/kv_form.h) set, `kv` is the layer's whole
//     cache and the paged twin writes the slot's rows through the table; the same for attn_chunk.
//     `kv_only`: the K / V alone, `s.pf_q` not at all - for a caller that never reads it (the MTP head's prompt pass).
//     `int8_q` (kv8_int8_scores): q into pf_q as int8 [C][q-heads][256], its fp32 scales after the chunk cap's rows.
//     `rpos` (qwen_vision::ChunkRows::pos3, the walk's chunk): the M-RoPE build (`_MR`), which ropes each row at its (t, h, w) from
//     device memory u32 [pos % 4 + C][3] from token pos - pos % 4 instead of at pos + m; null is the plain build.
//     Not with `kv_only`: the MTP head keeps index positions.
void attn_prep_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::ModelDesc& heads, uint32_t C,
                     const void* ctrl, const float* qkv_partials, const float* fa_small, const float* rope,
                     const mqb::blocks::CacheRows& kv, const void* pages, bool kv_only, bool int8_q, const uint32_t* rpos);

// Over the int8 cache: whether a chunk scores by int8 DPAS (attention/cache_int8.cl KV8_I8S) - every chunk on
// Qwen3.8's heads or a tensor-parallel card's 12 / 2: a whole chunk by the int8-score pair, a split chunk by the
// int8-score split (in place, or over attention_cache_widen's rows with K kept int8), so a row scores alike in any chunk. The
// writer then stores q as int8 with its fp32 scales and attn_chunk reads them: both are told. `rows`: the
// chunk's, all its runs together; the settings say which chunks score in int8 (prompt.int8_products, int8_bf16_rows).
bool kv8_int8_scores(const model::ModelDesc& d, const mqb::blocks::PromptForms& forms, uint32_t rows);

// (2) Causal attention of the C queries `q` over the cache rows [0, pos + C) into `s.pf_o`, fp32
//     [q-heads][attn_rows(C)][256]: the int8 cache's rows widened once where the form does not read them in place, then
//     the spans or the walk, as prompt_reads() says. `int8_scores`: over an int8 cache,
//     kv8_int8_scores' answer for the chunk.
void attn_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t pos, uint32_t C, const uint16_t* q,
                const mqb::blocks::CacheRows& kv, bool int8_scores, const void* pages);

// (3) The output gate: `out[m][h*256+d] = rne_bf16(f32(rne_bf16(o)) . sigmoid(f32(rne_bf16(gate))))`, with the gate read
//     straight out of `qkv_partials`; `int8_cache`: the walk was over int8 rows, and each head is turned back first.
//     `out`: the rows as o_proj reads them, bf16, or rotated and quantised, the words and scales linear_prompt_int8_quant makes of those.
void attn_gate_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t C, bool int8_cache,
                     const float* qkv_partials, const mqb::blocks::Operand& out);

// What attn_chunk's attention appends: a chunk in spans those and the merge, a whole chunk its walk's launches (the widening of an
// int8 cache is not counted). `paged`: over a request's pages.
inline size_t attn_chunk_launches(const model::ModelDesc& d, uint32_t C, bool int8_pass, uint32_t pos, mqb::mnemosyne::KvCache kv,
                                  bool paged) {
  const mqb::blocks::PromptReads reads = prompt_reads(d);
  if (reads.span(pos, C, d.fa_kv_heads, false)) return 2;
  return reads.count(walk_of(d, C, kv, kv == mqb::mnemosyne::KvCache::Int8 && int8_pass, paged), pos);
}

}  // namespace model::q38
