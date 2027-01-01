#include "model/qwen38/record.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "l0/launches.h"
#include "model/qwen38/attn.h"
#include "model/qwen38/card.h"
#include "model/qwen38/step_products.h"
#include "model/qwen38/tp_names.h"
#include "model/qwen38/verify_attn.h"
#include "mqb/blocks/delta_block.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/attention_reads.h"
#include "mqb/blocks/batch_rows.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/blocks/control.h"
#include "mqb/blocks/embedding.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/step_product.h"
#include "mqb/engine/step_walk.h"
#include "mqb/fiber/tp_protocol.h"

namespace model::q38 {
namespace {

namespace tp = mqb::fiber::tp;
using mqb::blocks::ArgList;
using mqb::blocks::BatchRow;
using mqb::blocks::BestId;
using mqb::blocks::Binding;
using mqb::blocks::Control;
using mqb::blocks::LinearId;
using mqb::blocks::Matrix;
using mqb::blocks::StepNorm;
using mqb::blocks::StepProduct;
using mqb::blocks::StepRows;
using Dims = DecodeScratchDims;

// The words and the rows' table as the kernels index them (src/kernels/CMakeLists.txt).
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4 &&
                  offsetof(Control, out_token) == kernels::ctrl_index::kOutToken * 4 &&
                  offsetof(Control, debug_flag) == kernels::ctrl_index::kDebugFlag * 4 &&
                  offsetof(Control, gdn_live) == kernels::ctrl_index::kGdnLive * 4 &&
                  offsetof(Control, gdn_pend) == kernels::ctrl_index::kGdnPend * 4 &&
                  offsetof(Control, draft_stat) == kernels::ctrl_index::kDraftStat * 4,
              "Control and the kernels' indices into it disagree");
static_assert(mqb::blocks::kBatchRowWords == kernels::batch_row::kWords && offsetof(BatchRow, pos) == kernels::batch_row::kPos * 4 &&
                  offsetof(BatchRow, kv_base) == kernels::batch_row::kKvBase * 4 &&
                  offsetof(BatchRow, src) == kernels::batch_row::kSrc * 4 && offsetof(BatchRow, dst) == kernels::batch_row::kDst * 4 &&
                  offsetof(BatchRow, slot) == kernels::batch_row::kSlot * 4 &&
                  offsetof(BatchRow, pend) == kernels::batch_row::kPend * 4 &&
                  offsetof(BatchRow, shift) == kernels::batch_row::kShift * 4,
              "BatchRow and the kernels' indices into it disagree");
static_assert(mqb::mnemosyne::kKvPage == kernels::kKvPage, "the K/V page moved");

constexpr uint32_t kM = Dims::kM, kWide = Dims::kWideM, kWideRows = Dims::kWideRowsM, kNorm = Dims::kNormGroups;
constexpr uint32_t kHead = Qwen35::kGdnHeadDim;                              // a delta-net head's state, so many rows and columns
constexpr size_t kPart = Qwen35::kFaHeadDim + 2;                             // a row's partial sums of the attention, fp32


class Walk {
 public:
  Walk(Card& card, uint32_t rows, l0::CmdList& into)
      : card_(card), s_(card.share()), w_(s_.weights), b_(s_.scratch), d_(*s_.shape.card), whole_(*s_.shape.whole), M_(rows),
        kv8_(s_.shape.kv == mqb::mnemosyne::KvCache::Int8), land_(s_.shape.cards > 1 ? card.landing(rows) : nullptr), list_(into) {
    if (s_.taps) sites_ = tap_sites(d_, s_.shape.taps);
    if (!land_) return;
    tp::require_landing(land_->rows, M_);
    sent_ = d_.shape(LinearId::Down).S;
  }

  // Request `r`'s own rows. Its keys and values lie in order where it is the copy's only request, else behind its pages.
  Walk& of(uint32_t r) {
    own_ = &s_.requests.at(r);
    words_ = &own_->card->step;
    head_words_ = &own_->card->head;
    if (s_.shape.pages == Pages::Table) pages_ = own_->pages;
    return *this;
  }
  // Which head gives the rows' ids: the 2-bit copy with its candidates, and whether whole rows of logits are left (ListRow).
  Walk& form(Form f, const ListRow& row) {
    coarse_ = !row.logits || row.both, keeps_logits_ = row.logits;
    if (f == Form::OwnTree) tree_ = card_.tree_states()->ptr();
    return *this;
  }
  // The rows of up to `requests` requests, through the tables the host writes. `trees`: they are draft trees.
  Walk& through(RowsWords& w, uint32_t requests, bool trees) {
    words_ = &w.step;
    head_words_ = &w.head;
    table_ = &w.rows;
    head_table_ = &w.head_rows;
    gather_ = &w.gather;
    pages_ = s_.table.ptr();
    requests_ = requests;
    if (trees) trees_ = w.tree.data();
    return *this;
  }
  // The drafting head's rows: `pages`, the table they lie behind (null: in order), and past one request their places.
  Walk& drafts(void* words, const void* pages, const void* table = nullptr) {
    head_words_ = words;
    pages_ = pages;
    head_table_ = table;
    return *this;
  }

  void step() {
    const std::vector<mqb::blocks::LayerDesc>& layers = d_.layer_descs();
    uint32_t delta_nets = 0, attentions = 0;
    mqb::engine::walk_step(
        list_, uint32_t(layers.size()), [&] { embed(words_, w_.embed.ptr(), b_.resid.ptr()); },
        [&](uint32_t i) {
          if (layers[i].kind == mqb::blocks::LayerKind::GDN) delta(layers[i].index, delta_nets++);
          else attention(layers[i].index, attentions++);
        },
        [&] { head(); }, [&] { if (s_.head) kept_keys(); });
  }
  // The drafting head's keys and values of the rows, one position behind: each row's id with the hidden row before it.
  // That is the request's row before the step's first, then the step's own, which stay for the keep of the step.
  void kept_keys() {
    const size_t row = s_.shape.hidden_row();
    if (own_) {
      list_.copy(own_->hidden + row, b_.x.ptr(), row * M_);
      list_.layer(d_.layers);
      drafting_keys(own_->hidden);
      if (M_ == 1) list_.copy(own_->hidden, own_->hidden + row, row);   // a step of one row keeps it
      return;
    }
    void* const inputs = card_.hidden_at(card_.saved_row() + kWideRows);
    list_.copy(card_.hidden_at(card_.saved_row()), b_.x.ptr(), row * M_);
    list_.layer(d_.layers);
    embed(gather_, s_.head->hh.ptr(), inputs);   // by the places of the rows in place of ids
    drafting_keys(inputs);
  }

  // The rows that wait beside the request's state into it: their step over no row of its own.
  void settle() {
    uint32_t g = 0;
    for (const mqb::blocks::LayerDesc& l : d_.layer_descs())
      if (l.kind == mqb::blocks::LayerKind::GDN) {
        list_.layer(l.index);
        delta_step(l.index, g++);
      }
  }

  // A step of the drafting head from the hidden rows `chain`, which its own replace.
  void draft(void* chain) {
    const StepHead& h = w_.step_head;
    list_.layer(d_.layers);
    drafting_keys(chain);
    drafting_attention();
    drafting_product(matrix(h.o), b_.attn_out.ptr(), b_.partials.ptr());
    const std::string fold = kernels::residual::prep_res_fold_variant(M_, d_.hidden, 1, kNorm);
    fold_norm(fold, w_.norm(h.norms, StepHead::kPost));
    drafting_product(matrix(h.gate_up), b_.x.ptr(), b_.partials.ptr());
    mqb::blocks::StepSilu{kernels::residual::prep_silu_mul_s1_variant(M_, h.down.K), h.down.K}.record(kernels_(),
        launch(), b_.partials.ptr(),
                                                                                         b_.x.ptr(), M_);
    drafting_product(matrix(h.down), b_.x.ptr(), b_.partials.ptr());
    fold_norm(fold, w_.norm(h.norms, StepHead::kFinal));
    list_.copy(chain, b_.x.ptr(), s_.shape.hidden_row() * M_);
  }
  // ... and its rows of logits with the best ids.
  void ranked(float* logits) {
    product_of(matrix(w_.head)).record(kernels_(), launch(), b_.x.ptr(), logits);
    const BestId best = best_id(1);
    best.parts(kernels_(), launch(), logits, b_.argmax_part.ptr(), M_);
    best.pick(kernels_(), launch(), head_words_, b_.argmax_part.ptr());
  }
  // How sure the head is of the draft in one row of its logits, into `words`.
  void odds(const float* logits, void* words) {
    mqb::blocks::DraftOdds::of(s_.head_rows(), s_.head_used()).record(kernels_(), launch(), logits, b_.argmax_part.ptr(), words);
  }

 private:
  mqb::blocks::KernelSet& kernels_() const { return card_.kernels(); }
  mqb::blocks::Launch launch() const { return {list_}; }
  template <class... Args>
  void go(const Binding& b, const Args&... args) {
    mqb::blocks::run(kernels_(), launch(), b, args...);
  }

  void embed(const void* words, const void* rows, void* to) {
    mqb::blocks::Embedding::step(kernels_(), launch(), kernels::embedding::embed_gather_variant(M_, d_.hidden), words,
        rows, to, M_);
  }

  // --- the residual ------------------------------------------------------------------------------------------------
  // The sums of the block before (`slices` of them; 0: none) into the residual, and its normed rows into x. With `taken`
  // the product that follows takes the norm in: it reads the residual itself.
  void norm(uint32_t slices, const void* weights, bool taken = false) {
    if (land_ && slices != 0)   // this card's part and the other's, once it is there
      go({crossing(), "cards_step_fold", 256, kNorm, M_}, card_.folded_row(), land_->in[0], b_.resid.ptr(), b_.norm_sumsq.ptr(),
         land_->take_ctr, land_->state, tp::spin_rounds(tp::flag_wait(M_), land_->limit));
    else
      go({kernels::residual::prep_res_fold_variant(M_, d_.hidden, slices, kNorm), "residual_step_fold", 256, kNorm,
          M_}, b_.partials.ptr(),
         b_.resid.ptr(), b_.norm_sumsq.ptr());
    if (taken) norm_ = weights;
    else finish(weights);
  }
  void finish(const void* weights) {
    go({kernels::residual::prep_norm_finish_variant(M_, d_.hidden, kNorm, kNorm), "residual_step_norm", 256, kNorm, M_},
       b_.norm_sumsq.ptr(), b_.resid.ptr(), weights, b_.x.ptr());
  }

  // --- the products ------------------------------------------------------------------------------------------------
  StepRows rows() const { return {.rows = M_, .alone = !words_}; }
  StepProduct product_of(const Matrix& w) const { return step_product(w, rows()); }
  // A layer's: among several cards a product cut by its inputs crosses into the other card's landing, by a launch behind it, on the
  // landing of 32 rows with a work-group a chunk for all rows.
  StepProduct product_of(uint32_t layer, LinearId id) const {
    StepProduct p = product_of(w_.linear(layer, id));
    if (land_ && tp_row_parallel(id))
      p.crossing = {.out = land_->out[0], .counter = land_->send_ctr, .own = card_.folded_row(),
                    .behind = {crossing(), "cards_step_send", 256, kNorm, M_ > kernels::cards::kTpMRows ? 1u : M_}};
    return p;
  }
  // The norm before a product, held back for it (norm()).
  std::optional<StepNorm> taken() {
    const void* const weights = std::exchange(norm_, nullptr);
    return weights ? std::optional(StepNorm{b_.resid.ptr(), b_.norm_sumsq.ptr(), weights, b_.x.ptr(), kNorm}) : std::nullopt;
  }
  void product(uint32_t layer, LinearId id, const void* x, void* out) {
    const std::optional<StepNorm> before = taken();
    product_of(layer, id).record(kernels_(), launch(), x, out, before ? &*before : nullptr);
  }
  void product(uint32_t layer, LinearId id, const void* x) { product(layer, id, x, b_.partials.ptr()); }
  // The crossing's two kernels. The wire is bf16, half the bytes, in every list, so all round alike.
  std::string crossing() const {
    return kernels::cards::tp_cross_variant(M_, d_.hidden, kNorm, sent_, s_.shape.rank,
        kernels::cards::tp_landing_rows(M_),
                                     true);
  }

  void feed_forward(uint32_t layer, uint32_t slices) {
    const StepProduct up = product_of(layer, LinearId::GateUp);
    norm(slices, w_.norm(w_.layers[layer].norms, 1), up.takes_norm());
    const std::optional<StepNorm> before = taken();
    const std::string silu = kernels::residual::gemm_sm_silu_variant(M_, d_.intermediate, up.slices(), d_.shape(LinearId::GateUp).S);
    mqb::blocks::StepFeedForward{.up = up, .down = product_of(layer, LinearId::Down), .activation = mqb::blocks::StepSilu{silu, d_.intermediate},
                                 .sums = b_.partials.ptr(), .rows = b_.x.ptr()}
        .record(kernels_(), launch(), b_.x.ptr(), b_.partials.ptr(), before ? &*before : nullptr);
  }

  // A block drafter's rows: behind the fold in front of layer `site` the residual is the output of the layer before.
  void taps(uint32_t site) {
    if (!s_.taps) return;
    const size_t row = s_.shape.hidden_row();
    list_.group([&] {
      for (const uint32_t t : sites_.at(site))
        for (uint32_t m = 0; m < M_; ++m) list_.copy(s_.taps.at(m, t), at(b_.resid, m * row), row);
    });
  }

  // --- the delta net -----------------------------------------------------------------------------------------------
  void delta(uint32_t layer, uint32_t g) {
    const bool taken = product_of(layer, LinearId::QkvZ).takes_norm();
    norm(layer == 0 ? 0 : d_.ffn_fold_s(), w_.norm(w_.layers[layer].norms, 0), taken);
    taps(layer);
    const auto products = [&] {
      product(layer, LinearId::QkvZ, b_.x.ptr());
      product(layer, LinearId::AB, b_.x.ptr(), b_.ab_out.ptr());
    };
    if (taken) products();   // the first writes the x the second reads
    else list_.group(products);
    delta_step(layer, g);
    delta_net(layer).gate(kernels_(), launch(), M_, b_.x.ptr());
    product(layer, LinearId::OutProj, b_.x.ptr());
    feed_forward(layer, d_.shape(LinearId::OutProj).S);
  }
  mqb::blocks::StepDeltaLayer delta_net(uint32_t layer) const {
    const auto& small = w_.layers[layer].block;
    return {.heads = {d_.gdn_k_heads, d_.gdn_v_heads}, .layers = d_.gdn_layers, .weights = small.ptr(), .norm = small.as<uint8_t>() + d_.delta_block().norm,
            .sums = b_.partials.as<float>(), .gates = b_.ab_out.as<float>(), .sum_columns = d_.shape(LinearId::QkvZ).N,
            .gate_columns = d_.shape(LinearId::AB).N, .out = b_.gdn_o.as<float>()};
  }
  // The list's rows through the states of net `g`; no row of its own (settle()) leaves the kept ones in them.
  void delta_step(uint32_t layer, uint32_t g) {
    const size_t state = g * size_t(d_.gdn_v_heads) * kHead * kHead * 4, ring = g * size_t(PersistentDims::kConvRing) * d_.gdn_conv_dim() * 2,
                 waiting = g * kernels::delta::gdn_pend_layer_bytes(d_.gdn_k_heads, d_.gdn_v_heads);
    const auto of = [&](const RequestAt& q) -> mqb::blocks::StepDeltaLayer::Request {
      return {words_, q.ring + ring, q.gdn + state, q.pending ? q.pending + waiting : nullptr};
    };
    const mqb::blocks::StepDeltaLayer net = delta_net(layer);
    if (!table_)
      return net.step(kernels_(), launch(), M_, of(*own_), {.states = tree_},
                      M_ > kWide ? mqb::blocks::StepDeltaLayer::Chain{at(*card_.chain_state(), state),
                                       at(*card_.chain_conv(), g * kernels::delta::gdn_conv_x_layer_bytes(d_.gdn_conv_dim()))}
                                 : mqb::blocks::StepDeltaLayer::Chain{});
    const mqb::blocks::StepDeltaLayer::Request first = of(s_.requests[0]);
    net.step(kernels_(), launch(), M_, requests_, first,
             {.rows = table_, .states = s_.gdn ? at(*s_.gdn, state) : first.state, .rings = s_.rings ? at(*s_.rings, ring) : first.ring,
              .waiting = s_.pending ? at(*s_.pending, waiting) : nullptr,
              .words = at(b_.partials, size_t(kWideRows) * d_.shape(LinearId::QkvZ).N * 4),
              // the states a branch goes back to lie where the head writes later
              .tree = {.states = trees_ ? b_.logits.ptr() : nullptr, .rows = trees_}});
  }

  // --- the attention -----------------------------------------------------------------------------------------------
  void attention(uint32_t layer, uint32_t f) {
    norm(d_.ffn_fold_s(), w_.norm(w_.layers[layer].norms, 0), product_of(layer, LinearId::Qkv).takes_norm());
    taps(layer);
    product(layer, LinearId::Qkv, b_.x.ptr());
    const mqb::blocks::CacheRows kv = mqb::blocks::cache_rows(s_.kept.kv_lay.layer(s_.kept.kv_at(), 0, f));
    const uint32_t q = d_.fa_q_heads, k = d_.fa_kv_heads;
    write(table_ ? kernels::attention::attn_prep_rows_variant(M_, false, kv8_, q, k, w_.mrope)
          : kv8_ ? kernels::attention::attn_prep_kv8_variant(M_, q, k, w_.mrope)
                 : kernels::attention::attn_prep_variant(M_, q, k, w_.mrope),
          words_, w_.layers[layer].block.ptr(), kv, table_, d_);
    if (table_) read_rows(kv);
    else read(kv);
    product(layer, LinearId::OProj, b_.attn_out.ptr());
    feed_forward(layer, d_.shape(LinearId::OProj).S);
  }
  // The build that reads or writes through a table of pages, and over a draft tree's rows.
  std::string at_rows(const std::string& v) const { return mqb::blocks::StepBehind{.pages = pages_, .trees = tree_, .tree_form = kTreeForm}.form(v); }
  ArgList behind(const void* table, const void* trees = nullptr) const { return mqb::blocks::StepBehind{table, pages_, trees}.args(); }

  // The queries and the gate's rows, the keys and values at the rows' positions. `of`: whose heads the products hold.
  void write(const std::string& binary, const void* words, const void* norms, const mqb::blocks::CacheRows& kv, const void* table,
             const ModelDesc& of) {
    mqb::blocks::AttentionWriter{.binary = at_rows(binary), .groups = of.fa_q_heads + of.fa_kv_heads, .lanes = 256}.record(
        kernels_(), launch(), words, b_.partials.ptr(), norms, w_.rope.ptr(), b_.attn_q.ptr(), b_.attn_gate.ptr(), kv,
        nullptr, behind(table).all(), M_);
  }
  // One request's rows, in the one form every list reads in (verify_attn.h); past 8 bf16 rows a block's groups of 8 stand side by side.
  void read(const mqb::blocks::CacheRows& kv) {
    const uint32_t q = d_.fa_q_heads, k = d_.fa_kv_heads, blocks = kPoolAttnBlocks;
    const std::string binary = at_rows(kernels::attention::attn_verify_dpas_variant(M_, blocks, kv8_, q, k));
    const uint32_t groups = kernels::attention::attn_verify_slice_wgs(M_, blocks, q, k);   // a block's slices run over so many
    Binding b{binary, kv8_ ? "attention_rows_kv8" : "attention_rows", 0, k, blocks, groups};
    if (!kv8_ && M_ > kM) b.x = M_ / kM, b.y = k, b.z = blocks;
    mqb::blocks::StepWalk{b}.record(kernels_(), launch(), words_, b_.attn_q.ptr(), kv, {b_.attn_part.ptr()}, behind(nullptr, tree_).all());
    if (groups > 1)   // the second work-group's slices, which lie behind the partials
      go({binary, "attention_rows_slice_merge", Qwen35::kFaHeadDim, q, blocks}, words_, b_.attn_part.ptr());
    if (tree_)   // the rows off the first chain: their values in their path's order
      go({kernels::attention::attn_verify_dpas_tree_variant(), "attention_rows_tree_pv", 256, 2 * M_, q}, words_, kv.v, tree_, b_.attn_part.ptr());
    fold_parts(at_rows(kv8_ ? kernels::attention::attn_v2_kv8_variant(M_, blocks, q, k) : kernels::attention::attn_v2_variant(M_, blocks, q, k)), words_, q, M_);
  }
  void fold_parts(const std::string& binary, const void* words, uint32_t q_heads, uint32_t rows, uint32_t r0 = 0,
                  size_t parts = 0, const void* table = nullptr) {
    const size_t row = size_t(q_heads) * Qwen35::kFaHeadDim;
    ArgList rest;
    rest.ptr(at(b_.attn_gate, r0 * row * 4)).ptr(at(b_.attn_out, r0 * row * 2));
    if (table) rest.ptr(table);
    mqb::blocks::StepFold{{binary, kv8_ ? "attention_step_walk_reduce_kv8" : "attention_step_walk_reduce", 256, q_heads, rows}}.record(
        kernels_(), launch(), words, {at(b_.attn_part, parts)}, rest.all());
  }
  // Several requests' rows: one launch reads each request's keys once for all its rows, then their sums fold in groups of
  // 8 rows.
  void read_rows(const mqb::blocks::CacheRows& kv) {
    const uint32_t q = d_.fa_q_heads, k = d_.fa_kv_heads, blocks = kPoolAttnBlocks;
    // a request of more than 8 rows, which only a tree has, is two runs
    const uint32_t runs = trees_ ? std::min(M_, requests_ + M_ / kM - 1) : requests_;
    mqb::blocks::StepWalk{{kernels::kv_paged(kernels::attention::attn_verify_dpas_rows_variant(blocks, kv8_, q, k)) +
        (trees_ ? kTreeForm : ""),
                           kv8_ ? "attention_rows_kv8" : "attention_rows", 0, k, blocks, runs}}
        .record(kernels_(), launch(), words_, b_.attn_q.ptr(), kv, {b_.attn_part.ptr()}, behind(table_, trees_).all());
    const std::string fold = at_rows(kernels::attention::attn_v2_rows_variant(kM, blocks, kv8_, q, k));
    list_.group([&] {
      for (uint32_t r0 = 0; r0 < M_; r0 += kM)
        fold_parts(fold, words_, q, kM, r0, (r0 / kM) * size_t(q) * blocks * kM * kPart * 4,
                   static_cast<const uint8_t*>(table_) + size_t(r0) * mqb::blocks::kBatchRowWords * 4);
    });
  }

  // --- the head ----------------------------------------------------------------------------------------------------
  // The rows' ids from the whole int8 head, or from the best candidates of its 2-bit copy, ranked by the head's own rows;
  // the whole head's logits where the list keeps them.
  void head() {
    norm(d_.ffn_fold_s(), w_.final_norm.ptr());
    taps(d_.layers);
    const Matrix lm = matrix(w_.head);
    const BestId best = best_id(M_);
    if (coarse_) {
      // the 2-bit copy's binaries start at two rows: a step of one row has it twice, and picks the first one's id
      const size_t row = size_t(d_.hidden) * 2;
      if (M_ == 1) list_.copy(at(b_.x, row), b_.x.ptr(), row);
      mqb::blocks::CandidateHead{.K = lm.K, .N = lm.N, .head = lm.data, .scales = lm.scales, .coarse = w_.coarse.ptr(),
                                 .select = kernels::drafter::candidate_topk_variant(mqb::blocks::CandidateHead::kWidth),
                                 .gate = card_.head_choice()}
          .record(kernels_(), launch(), b_.x.ptr(), b_.logits.ptr(), b_.partials.ptr(), b_.argmax_part.ptr(), std::max(M_, 2u));
    }
    if (keeps_logits_) {
      product_of(lm).record(kernels_(), launch(), b_.x.ptr(), b_.logits.ptr());
      if (!coarse_) best.parts(kernels_(), launch(), b_.logits.ptr(), b_.argmax_part.ptr(), M_);
    }
    best.pick(kernels_(), launch(), words_, b_.argmax_part.ptr());
  }
  // `last`: the rows one card's second stage writes.
  BestId best_id(uint32_t last) const {
    return BestId::of(M_, land_ ? M_ : last, s_.head_rows(), s_.head_used(), s_.shape.cards, s_.shape.rank);
  }

  // --- the drafting head -------------------------------------------------------------------------------------------
  // One attention layer over fc(norm(embedding) || norm(hidden)), whole on every card, its linears bf16.
  void fold_norm(const std::string& fold, const void* weights) {
    go({fold, "residual_step_fold", 256, kNorm, M_}, b_.partials.ptr(), b_.resid.ptr(), b_.norm_sumsq.ptr());
    finish(weights);
  }
  void drafting_product(const Matrix& w, const void* x, void* out) {
    const StepProduct p = product_of(w);
    const auto multiply = [&] { p.record(kernels_(), launch(), x, out); };
    p.grouped() ? multiply() : list_.group(multiply);
  }
  mqb::blocks::CacheRows drafting_cache() const { return mqb::blocks::cache_rows(s_.head->kv_lay.layer(s_.head->kv_at(), 0, 0)); }
  // From the hidden rows and the ids behind them to the layer's keys and values, one position behind.
  void drafting_keys(const void* hidden) {
    const StepHead& h = w_.step_head;
    const uint32_t H = d_.hidden, q = whole_.fa_q_heads, k = whole_.fa_kv_heads;
    embed(head_words_, w_.embed.ptr(), b_.resid.ptr());
    // both norms in one pair of launches; their sums lie in `partials`, which fc writes after them
    go({kernels::residual::prep_res_fold_pair_variant(M_, H, kNorm), "residual_step_fold", 256, 2 * kNorm, M_},
        b_.norm_sumsq.ptr(),
       b_.resid.ptr(), b_.partials.ptr(), hidden);
    go({kernels::residual::prep_norm_finish_pair_variant(M_, H, kNorm, kNorm), "residual_step_norm", 256, 2 * kNorm,
        M_}, b_.partials.ptr(),
       b_.resid.ptr(), w_.norm(h.norms, StepHead::kEmbedding), b_.x.ptr(), hidden, w_.norm(h.norms, StepHead::kHidden));
    drafting_product(matrix(h.fc), b_.x.ptr(), b_.partials.ptr());
    fold_norm(kernels::residual::prep_res_fold_zero_variant(M_, H, kNorm), w_.norm(h.norms, StepHead::kInput));
    drafting_product(matrix(h.qkv), b_.x.ptr(), b_.partials.ptr());
    write(head_table_ ? kernels::attention::attn_prep_rows_variant(M_, true, kv8_, q, k, false)
          : kv8_      ? kernels::attention::attn_prep_s1_kv8_variant(M_, q, k)
                      : kernels::attention::attn_prep_s1_variant(M_, q, k),
          head_words_, h.qk_norms.ptr(), drafting_cache(), head_table_, whole_);
  }
  void drafting_attention() {
    const uint32_t q = whole_.fa_q_heads, k = whole_.fa_kv_heads, blocks = Dims::kAttnV2Blocks;
    const std::string binary = at_rows(head_table_ ? kernels::attention::attn_v2_rows_variant(M_, blocks, kv8_, q, k)
                                       : kv8_      ? kernels::attention::attn_v2_kv8_variant(M_, blocks, q, k)
                                                   : kernels::attention::attn_v2_variant(M_, blocks, q, k));
    const auto read = [&] {
      mqb::blocks::StepWalk{{binary, kv8_ ? "attention_step_walk_kv8" : "attention_step_walk", 256, k, blocks}}.record(
          kernels_(), launch(), head_words_, b_.attn_q.ptr(), drafting_cache(), {b_.attn_part.ptr()}, behind(head_table_).all());
    };
    const auto fold = [&] { fold_parts(binary, head_words_, q, M_, 0, 0, head_table_); };
    if (!head_table_) return read(), fold();
    list_.group(read);
    list_.group(fold);
  }

  Card& card_;
  Share& s_;
  const Weights& w_;
  const DecodeScratch& b_;
  const ModelDesc &d_, &whole_;         // this card's part of the model, and the model
  const uint32_t M_;                    // the rows every launch is built for
  const bool kv8_;
  const CardSeat::Landing* const land_;   // where the other card's part of a sum lands; null: one card
  uint32_t sent_ = 0;                   // the slices of a crossing sum
  l0::CmdList& list_;
  bool coarse_ = false, keeps_logits_ = true;
  const RequestAt* own_ = nullptr;      // the one request; null: `table_`'s
  void* words_ = nullptr;               // the words of the step (null: a draft's), and the drafting head's
  void* head_words_ = nullptr;
  const void *table_ = nullptr, *head_table_ = nullptr, *gather_ = nullptr, *pages_ = nullptr;
  const void *tree_ = nullptr, *trees_ = nullptr;   // the states of one request's tree; the rows of several requests'
  uint32_t requests_ = 1;
  const void* norm_ = nullptr;          // the norm the next product takes in
  std::vector<std::vector<uint32_t>> sites_;   // [layer and the head]: the taps behind its fold
};

}  // namespace

void record_step(Card& card, const ListKey& key, l0::CmdList& into) {
  const Form f = card.form(key);
  const ListRow& row = card.lists()[key.list];
  Share& s = card.share();
  switch (f) {
    case Form::Settle: return Walk(card, 1, into).of(key.requests[0]).settle();
    case Form::Rows:
    case Form::RowsTree:
      return Walk(card, row.rows, into)
          .through(*s.rows_words(s.words), std::min(row.most, row.rows > kM ? row.most : kM), f == Form::RowsTree)
          .step();
    default: return Walk(card, row.rows, into).of(key.requests[0]).form(f, row).step();
  }
}

void record_draft(Card& card, const mqb::speculation::StepList& list, DraftHalf half, l0::CmdList& into) {
  Share& s = card.share();
  const size_t row = s.shape.hidden_row();
  if (list.rows == 1) {
    const RequestAt& q = s.requests.at(list.requests[0]);
    float* const logits = s.head->logits.as<float>() + size_t(list.step) * Qwen35::kVocab;
    if (list.step == 0 && half == DraftHalf::Layer) into.copy(s.head->dh.ptr(), q.hidden, row);
    Walk w(card, 1, into);
    w.drafts(&q.card->draft, s.shape.pages == Pages::InOrder ? nullptr : q.pages);
    if (half == DraftHalf::Layer) return w.draft(s.head->dh.ptr());
    w.ranked(logits);
    return w.odds(logits, &q.card->draft);
  }
  DraftWords& words = *s.draft_words(s.words);
  uint8_t* const chain = card.hidden_at(card.saved_row() + 2 * kWideRows);
  if (list.step == 0 && half == DraftHalf::Layer)
    for (uint32_t m = 0; m < list.rows; ++m) into.copy(chain + m * row, s.requests.at(list.requests[m]).hidden, row);
  Walk w(card, list.rows, into);
  w.drafts(&words.step, s.table.ptr(), &words.rows);
  if (half == DraftHalf::Layer) return w.draft(chain);
  w.ranked(s.scratch.logits.as<float>());
  for (uint32_t m = 0; m < list.rows; ++m) w.odds(s.scratch.logits.as<float>() + size_t(m) * s.head_rows(), &words.odds[m]);
}

}  // namespace model::q38
