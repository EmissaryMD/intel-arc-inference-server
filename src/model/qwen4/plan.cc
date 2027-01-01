#include "model/qwen4/plan.h"

#include <algorithm>
#include <format>
#include <memory>
#include <stdexcept>
#include <utility>

#include "kernels/kernels.h"
#include "model/qwen4/layout.h"
#include "model/qwen4/checkpoint.h"
#include "model/qwen4/expert_forms.h"
#include "model/flash_next/ngram/reader.h"
#include "model/flash_next/ngram/table.h"
#include "model/qwen4/card.h"
#include "model/qwen4/units.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/experts/start.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/loader/once.h"
#include "mqb/loader/snapshot.h"
#include "mqb/serve/left_over.h"
#include "mqb/serve/rooms.h"
#include "mqb/speculation/speculation_engine.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/row_moves.h"
#include "mqb/blocks/top_logits.h"

namespace model::qwen4 {
namespace {
namespace gs = mqb::blocks::gpu_state;

// The best ids of a list's first rows are read in the scratch of the buffers its logits lie in.
bool best_fits(const Model& m, uint32_t rows) {
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Qwen4ExpDesc c = m.part(r);
    const Qwen4ExpDesc& wide = m.head_on(r) ? m.desc : c;
    if (mqb::blocks::TopLogits::variant(c.vocab, c.vocab_used).empty()) return false;
    // a request's own buffers, or the row stage that a list of more rows runs on (a stage is no narrower than they are)
    const uint32_t of = rows <= m.request_rows() ? m.request_rows() : stage_rows(rows);
    if (mqb::blocks::TopLogits::scratch_bytes(c.vocab, rows) > scratch_sizes(wide, m.max_len, of).attn_part) return false;
  }
  return true;
}

uint32_t widest_chunk(const Model& m) {
  const bool bf16_scales = m.ngram && m.ngram->scale() == Q4PleScale::Bf16;
  return pf_widest_built(m.desc, m.placement.tp, bf16_scales, mqb::blocks::KernelSet::built);
}
}  // namespace

Options options_of(const CopyAsk& ask, const Settings& settings) {
  Options o;
  o.host_experts = mqb::experts::host_mode(*settings.experts, ask.options);
  o.prompt_rows = ask.chunk_rows;
  o.weights_cache = ask.weights_cache;
  for (const CopyAsk::Option& x : ask.options) {
    if (x.name == "n-gram-location") {
      if (x.value != "ssd" && x.value != "ram" && x.value != "auto")
        throw std::invalid_argument(std::format("n-gram-location: '{}' is none of ssd, ram, auto", x.value));
      o.rows_on_drive = x.value != "ram";   // auto: until the start has settled it (mqb/serve/host_table.h)
    }
  }
  return o;
}

Qwen4ExpDesc Model::part(uint32_t rank) const { return q4_card(desc, rank, cards); }
bool Model::head_on(uint32_t rank) const { return head && rank == mqb::fiber::UbersMeerFiber::drafter_card(cards); }
uint32_t Model::request_rows() const { return head || trees || cards > 1 ? kWideRows : kDfRows; }
uint32_t Model::tap_rows() const {
  if (!taps) return 0;
  return std::max(request_rows(), lists.stages.empty() ? 0u : lists.stages.back());
}

Lists table_of(const Model& m, const CopyAsk& ask, bool host) {
  mqb::andermatt::ListsAsk of = mqb::andermatt::lists_ask(ask, q4_settings(m.desc), m.cards);
  of.trees = m.trees, of.host_experts = host;
  return lists_of(m.desc, of, [&](uint32_t rows) { return best_fits(m, rows); });
}

Model model_of(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t cards) {
  Model m;
  const auto files = mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(std::string(checkpoint.dir)));
  m.desc = mqb::loader::once(files, [](const auto& files, bool kv8, bool pf8) { return checkpoint_desc(files->dir(), kv8, pf8); },
                             ask.kv == KvForm::Int8, ask.pass == mqb::prefill::Pass::L0Int8);
  if (m.desc.has_ple())
    m.ngram = mqb::loader::once(files, [](const auto& files) { return std::make_shared<const Q4PleHost>(q4_ple_dir(files->dir())); });
  m.options = options_of(ask, q4_settings(m.desc));
  m.desc.seqs = ask.requests;
  m.desc.cards = cards;
  m.desc.pool_pages = ask.pool_pages;
  m.desc.mrope = ask.media;
  m.max_len = ask.max_len;
  m.cards = cards;
  m.cut = mqb::prefill::cut_of(q4_settings(m.desc), cards,
                              m.desc.pass(), ask.deterministic);
  m.placement = cards > 1 ? Q4Placement::tp2(m.desc) : Q4Placement::one(m.desc);
  m.head = mqb::speculation::wants_head(ask.drafter);
  m.taps = mqb::speculation::wants_taps(ask.drafter);
  if (m.taps) {
    m.tap_layers.assign(ask.taps.layers.begin(), ask.taps.layers.end());
    m.tap_window = ask.taps.window;
  }
  // The plan is made for the table with every shared step. Where experts end up in host memory after the load, a table
  // of fewer lists takes its place (Copy).
  m.lists = mqb::andermatt::settled_table(m.taps && ask.draft_trees, [&](bool trees) {
    m.trees = trees;
    return table_of(m, ask, false);
  });
  m.desc.draft_trees = m.trees;
  // A pool that starts below one request's cap: what grows with a request's length comes with the pages.
  if (ask.pool_pages != 0 && ask.pool_pages < mqb::mnemosyne::kv_pages(ask.max_len)) {
    m.desc.pool_long = std::max(m.request_rows(), kWideRows);
    for (const uint32_t rows : m.lists.stages) m.desc.pool_long = std::max(m.desc.pool_long, rows);
  }
  return m;
}

std::vector<FamilyCard::Memory> shares(const Model& m, uint32_t prompt_rows) {
  const Qwen4ExpDesc& one = m.desc;
  using Group = mqb::serve::Rooms::Group;
  std::vector<FamilyCard::Memory> out;
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Qwen4ExpDesc c = m.part(r);
    const Q4Placement p = Q4Placement::one(c);
    const bool head = m.head_on(r);   // the MTP head lies whole on one card
    mqb::serve::Rooms x(q4_settings(one), m.cards, one.seqs, m.max_len, pool_pages(one, m.max_len));
    x.weights(q4_device_weight_bytes(c, p, 0, true, head && m.cards == 1) + q4_expert_weights(one, r, m.cards) +
              (head && m.cards > 1 ? q4_mtp_bytes(one) : 0));
    if (!one.pool_long) x.weights(one.rope_table_bytes(m.max_len));   // else the pool's
    // a request: its state, its rows' scratch (the head's card at the head's whole widths), its rows not kept yet
    const Qwen4ExpDesc& wide = head ? one : c;
    x.each_request(persistent_sizes(c, p, m.max_len))
        .each_request(scratch_sizes(wide, m.max_len, m.request_rows()))
        .each_request(verify_sizes(c, p, m.request_rows()));
    if (head) x.each_request(mtp_sizes(one, m.max_len, m.request_rows()));
    for (const uint32_t stage : m.lists.stages)
      x.once(persistent_sizes(c, p, m.max_len)).once(scratch_sizes(wide, m.max_len, stage)).once(verify_sizes(c, p, stage));
    x.once(pool_sizes(c, p, m.max_len, head ? &one : nullptr));
    x.once(Group::State, mqb::speculation::TappedSteps::bytes(m.step_taps()));
    if (const uint32_t rows = m.lists.most(ListRole::Tree))
      x.once(Group::State, tree_states_bytes(c, rows) + size_t(rows) * sizeof(mqb::draft_tree::TreeRow));
    x.once(Group::Scratch, prefill_state(c, m.max_len, prompt_rows))
        .once(Group::Scratch, pf_dev_sizes(one, m.cards, prompt_rows, head))
        .once(Group::Scratch, extra_bytes(m, prompt_rows));
    FamilyCard::Memory& all = out.emplace_back(x.memory());
    all.int8 = c.int8_kinds();
  }
  return out;
}

namespace {
// What the shares take, for the start (mqb/serve/left_over.h). `tables`: the n-gram table and the embedding are in host memory
// already.
mqb::serve::CopyFacts facts(const Model& m, const std::string& dir, size_t host_free, bool tables) {
  const Qwen4ExpDesc& d = m.desc;
  const Qwen4ExpDesc c = m.part(0);
  const size_t ngram = m.ngram && !tables ? q4_ple_pinned_bytes(*m.ngram, m.options.rows_on_drive, q4_settings(d).ngram->cache_rows) : 0;
  mqb::serve::CopyFacts f{
      .start = {.of = routed_of(d, m.cards), .dir = dir, .beside = {{"the n-gram table", ngram}, {"the embedding", tables ? 0 : q4_embed_bytes(d)}},
                .host_free = host_free, .requests = d.seqs, .max_len = m.max_len, .pages = pool_pages(d, m.max_len)},
      .cards = m.cards,
      .cpu = m.options.host_experts != mqb::experts::HostMode::Gpu,
      .least_rows = kPfC,
      .second_first_rows = std::min(widest_chunk(m), kPfCWide),
      .shares = [&m](uint32_t rows) {
        std::vector<mqb::serve::ShareFacts> out;
        for (const FamilyCard::Memory& all : shares(m, rows)) {
          const uint32_t r = uint32_t(out.size());
          const Qwen4ExpDesc c = m.part(r);
          out.push_back({.all = all, .page = page_of(c, m.head_on(r) ? &m.desc : nullptr),
                         // the mixers' slabs, then the hyper-connections'
                         .second = {{mixer_slab_bytes(c, 0, c.layers), hc_slab_bytes(c, 0, c.layers)}}});
        }
        return out;
      },
      // the prompt scratch between prompts: the working rows, and on two cards what only a prompt's crossings use
      .lent = [&m](uint32_t r, uint32_t rows, size_t ahead) {
        return pf_lend_bytes(m.part(r), first_len(m.desc, m.max_len), rows, m.cards > 1 ? &m.desc : nullptr, ahead);
      }};
  // the drafting head apart: a token of the model's own reads none of it
  f.token_reads = q4_device_weight_bytes(c, Q4Placement::one(c), 0, true, false) + q4_expert_weights(d, 0, m.cards) -
                  mqb::experts::held_bytes(f.start.of, 0, m.cards);
  // no further than one request at its longest needs, or every request at the length the first pages hold
  f.start.pages_most = std::max({mqb::mnemosyne::kv_pages(m.max_len), mqb::experts::pages_first(d.seqs, m.max_len),
                                 d.seqs * mqb::mnemosyne::kv_pages(first_len(d, m.max_len))});
  return f;
}
}  // namespace

FamilyCard::Memory least(const Model& m, uint32_t rank) {
  return mqb::experts::least(shares(m, kPfC).at(rank), routed_of(m.desc, m.cards), rank, m.cards);
}

AtWidth at_width(const Model& m, const std::string& dir, std::span<const size_t> spare, size_t host_free, uint32_t rows) {
  if (rows > widest_chunk(m)) return {.fits = false};
  return mqb::serve::LeftOver(facts(m, dir, host_free, false), spare).at_width(rows);
}

Settled settle(const Model& m, const std::string& dir, std::span<const size_t> spare, size_t host_free, bool tables) {
  const uint32_t rows = pf_asked_rows(m.options.prompt_rows, widest_chunk(m));
  Settled s{mqb::serve::LeftOver(facts(m, dir, host_free, tables), spare).settle(rows), rows};
  s.in_host += tables ? 0 : q4_embed_bytes(m.desc);
  return s;
}

HostTable host_table(const Model& m, const std::string& dir, std::span<const size_t> spare) {
  if (!m.ngram) return {};
  const size_t cache = q4_settings(m.desc).ngram->cache_rows;
  return {.bytes = q4_ple_pinned_bytes(*m.ngram, false, cache), .on_drive = q4_ple_pinned_bytes(*m.ngram, true, cache),
          .from_drive = m.ngram->scale() == Q4PleScale::Bf16 && !q4_ple_rotational(m.ngram->q_path(0), nullptr),
          .beside = settle(m, dir, spare, 0).in_host};   // 0: with all the experts that the pool may send there
}

}  // namespace model::qwen4
