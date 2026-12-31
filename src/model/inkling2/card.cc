#include "model/inkling2/card.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "model/inkling2/prompt.h"
#include "model/inkling2/state.h"
#include "mqb/mnemosyne/kv_form.h"

namespace model::inkling2 {
namespace {
using mqb::blocks::Control;

// Control's words of a list of up to kRows rows: the position, the rows, their ids and the ids behind them.
constexpr size_t kOwnWords = offsetof(Control, debug_flag);
static_assert(offsetof(Control, wide_out) == offsetof(Control, wide_cur) + sizeof(Control::wide_cur));
static_assert(sizeof(Control::wide_cur) == kStepRows * kWord);
}  // namespace

Card::Card(l0::Context& ctx, const D& desc, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const CopyAsk& ask,
           const CardSeat& seat)
    : share_(ctx, desc, std::move(checkpoint), shape_of(ask, seat.cards), {seat.rank, seat.cards}),
      lists_(lists_of(ask, seat.cards)), decode_(share_, seat.landings), taps_(share_, decode_, lists_.table.rows),
      best_host_(std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, size_t(kStepRows) * kBest * 8)) {
  if (!share_.shape.trees) return;
  pages_.resize(ask.requests);
  std::vector<void*> rings, keys, scales;
  const View first = share_.view(0);
  for (const Inkling2Visit& v : desc.visits) {
    const Share::Cache c = share_.cache(v, first);
    std::vector<void*>& of = v.window ? rings : keys;
    of.insert(of.end(), {c.k, c.v});
    if (c.ks) scales.insert(scales.end(), {c.ks, c.vs});
  }
  const size_t row = share_.part.kv_n() * kBf16;
  mover_ = mqb::blocks::PathMover::make(ctx);
  mover_->ring(std::move(rings), row, kRing, uint32_t(share_.ring_stride() / row));
  mover_->pool(std::move(keys), share_.shape.kv8 ? row / kBf16 : row);
  if (!scales.empty()) mover_->pool(std::move(scales), share_.part.kv_heads() * kBf16);
  share_.step_taps.moved_by(*mover_);
  (void)mover_->tables();
}
Card::~Card() = default;

std::vector<ListWords> Card::words(const ListKey& key) {
  const ListRow& r = row(key);
  Words &c = share_.card_words(), &h = share_.host_words();
  if (r.role == ListRole::Best) {
    const Decode::Best b = decode_.best_words(r.rows);
    return {{b.ids, best_host_->ptr(), b.bytes}};
  }
  if (r.role == ListRole::Keep) {
    if (r.most == 0) return {};
    std::vector<ListWords> w{{&c.keep, &h.keep, sizeof(KeepWords)}};
    if (key.list == lists_.keep_tree) {
      w.push_back({c.keep_tree, h.keep_tree, sizeof(Words::keep_tree)});
      const mqb::blocks::RowMover::Tables t = mover_->tables();
      w.push_back({t.card, t.host, t.bytes});
    }
    return w;
  }
  if (r.most == 0) {
    const uint32_t q = key.requests[0];
    std::vector<ListWords> w{{&c.own[q], &h.own[q], kOwnWords}};
    if (r.reads_far()) w.push_back({c.own_rows[q], h.own_rows[q], r.rows * sizeof(mqb::blocks::BatchRow)});
    return w;
  }
  std::vector<ListWords> w{{c.rows, h.rows, r.rows * sizeof(mqb::blocks::BatchRow)}};
  if (r.reads_far()) w.push_back({&c.step_near, &h.step_near, offsetof(Control, cur_token)});
  if (r.role == ListRole::Tree) w.push_back({c.tree, h.tree, r.rows * sizeof(mqb::draft_tree::TreeRow)});
  if (r.rows <= kRows) {
    w.push_back({&c.step, &h.step, kOwnWords});
  } else {
    w.push_back({&c.step, &h.step, offsetof(Control, cur_token)});
    w.push_back({c.step.wide_cur, h.step.wide_cur, sizeof(Control::wide_cur) + sizeof(Control::wide_out)});
  }
  return w;
}

uint32_t Card::record(const ListKey& key, uint32_t reach, l0::CmdList& into) {
  (void)reach;
  const ListRow& r = row(key);
  const Into to{into};
  const bool tree = r.role == ListRole::Tree || key.list == lists_.keep_tree;
  const View view = share_.view(r.most == 0 ? key.requests[0] : 0);
  if (r.role == ListRole::Best) {
    decode_.best(to, r.rows);
  } else if (r.role == ListRole::Keep) {
    if (r.most == 0) decode_.keep(to, view, r.rows, r.kept);
    else decode_.keep_rows(to, tree);
    if (tree) mover_->record(into);
  } else {
    View v = view;
    if (r.most != 0) v.ctl = &share_.card_words().step;
    decode_.step(to, {.rows = r.rows, .runs = lists_.runs(key.list), .tree = tree, .candidates = !r.logits || r.both, .logits = r.logits, .far = r.reads_far(),
                      .own_rows = r.most == 0 && r.reads_far() ? share_.card_words().own_rows[key.requests[0]] : nullptr}, v);
    if (r.kept) decode_.keep(to, view, r.rows, r.kept);   // one row has one way to be kept
  }
  return UINT32_MAX;
}

PageTable Card::page_table() {
  return {share_.state.page_table->ptr(), share_.pages_host->as<uint32_t>(), share_.pages_a_request()};
}

void Card::write_rows(mqb::blocks::BatchRow* to, const StepRun& run, uint32_t far) const {
  for (uint32_t j = 0; j < run.ids.size(); ++j) {
    to[j] = {};
    to[j].pos = run.pos + j;
    to[j].kv_base = run.request * share_.pages_a_request() * mqb::mnemosyne::kKvPage;
    to[j].slot = run.request;
    to[j].pend = run.pos >= far;
  }
}

uint32_t Card::set_step(const ListKey& key, std::span<const StepRun> runs) {
  const ListRow& r = row(key);
  Words& h = share_.host_words();
  size_t rows = 0;
  for (const StepRun& run : runs) rows += run.ids.size();
  if (rows != r.rows)   // (the table has a list for every number of rows)
    throw std::logic_error("Inkling 2 Mini: a step of " + std::to_string(rows) + " rows in the list of " +
                           std::to_string(r.rows));
  if (r.most == 0) {
    const StepRun& run = runs[0];
    Control& ctl = h.own[run.request];
    ctl.pos = run.pos;
    ctl.n_active = r.rows;
    std::ranges::copy(run.ids, ctl.cur_token);
    if (r.reads_far()) write_rows(h.own_rows[run.request], run, r.far);
    return 0;
  }
  uint32_t* const ids = r.rows > kRows ? h.step.wide_cur : h.step.cur_token;
  for (const StepRun& run : runs) {
    write_rows(h.rows + run.row0, run, r.far);
    if (r.role == ListRole::Tree) {   // a row stands at its depth; the kernels store it at its place in the run
      mqb::draft_tree::TreeRow* const tree = h.tree + run.row0;
      mqb::draft_tree::tree_rows(run.parent, uint32_t(run.ids.size()), tree);
      for (uint32_t j = 0; j < run.ids.size(); ++j) h.rows[run.row0 + j].pos = run.pos + tree[j].depth;
      pages_[run.request].assign(run.pages.begin() + run.pos / mqb::mnemosyne::kKvPage,
                                 run.pages.begin() + mqb::mnemosyne::kv_pages(run.pos + uint32_t(run.ids.size())));
    }
    std::ranges::copy(run.ids, ids + run.row0);
  }
  h.step.pos = 0;
  h.step.n_active = r.rows;
  h.step_near.n_active = 0;
  for (const StepRun& run : runs)
    if (run.pos < r.far) h.step_near.n_active = run.row0 + uint32_t(run.ids.size());
  ++rows_step_;
  return 0;
}

StepRows Card::step_rows(const ListKey& key, uint32_t run) {
  (void)run;
  const ListRow& r = row(key);
  Words& h = share_.host_words();
  if (r.role == ListRole::Best) {
    auto* ids = best_host_->as<uint32_t>();
    // every card ranks the whole head: card 0's candidates stand, a second share of the same ids would halve them
    return {.rows = r.rows, .width = kBest, .ids = ids, .values = ids + size_t(r.rows) * kBest,
            .takes = share_.part.rank != 0, .real = D::vocab_used};
  }
  // the head is whole on every card: each gives the same ids
  StepRows out{.rows = r.rows};
  out.ids = r.most == 0 ? h.own[key.requests[0]].out_token : r.rows > kRows ? h.step.wide_out : h.step.out_token;
  if (r.logits) {
    out.logits = share_.scratch.logits->ptr();
    out.logits_row = D::head_rows * kF32;
  }
  return out;
}

void Card::shape_logits(std::span<float> row) const {
  for (float& x : row) x = D::logit_cap * std::tanh(x / D::logit_cap);
}

void Card::keep(std::span<const Kept> kept, std::vector<ListKey>& run) {
  for (const Kept& k : kept) {
    const ListRow& r = row(k.list);
    if (r.most == 0) {
      if (r.kept || k.rows == 0) continue;   // kept inside its list, or its state is replaced next
      ListKey key{.list = lists_.keep_of(k.had, k.rows), .n = 1};
      key.requests[0] = uint8_t(k.request);
      run.push_back(key);
      continue;
    }
    // The Keep list reads an image of its own: it rides in front of the next step, whose rows are in the step's words
    // by then.
    KeepWords& w = share_.host_words().keep;
    if (keep_step_ != rows_step_) {
      keep_step_ = rows_step_;
      w.n_active = share_.host_words().step.n_active;
      std::ranges::copy(share_.host_words().rows, w.rows);
      std::ranges::copy(share_.host_words().tree, share_.host_words().keep_tree);
    }
    w.rows[k.row0].pad[0] = k.rows;   // the kernel's BROW_ACC
    const bool tree = r.role == ListRole::Tree;
    if (tree && k.rows != 0) {   // the last kept row's place names the path in the trees' table; its K and V go to a chain's places
      w.rows[k.row0].src = k.path.empty() ? k.rows - 1 : k.path.back();
      mover_->keep(rows_step_, {.request = k.request, .pos = k.pos, .row0 = k.row0, .pages = pages_[k.request]}, k.path);
    } else if (tree) {
      mover_->keep(rows_step_, {.request = k.request}, {});
    }
    if (tree) (void)mover_->stage();   // the list runs for the histories whether a row moves or not
    const ListKey key{.list = tree ? lists_.keep_tree : lists_.keep_rows};
    if (!std::ranges::contains(run, key)) run.push_back(key);
  }
}

void Card::path_lists(const ListKey&, std::span<const StepRun>, std::vector<ListKey>& run) const {
  run.push_back({.list = lists_.keep_tree});
}

void Card::no_path(const ListKey&, std::span<const StepRun>) {
  share_.host_words().keep.n_active = 0;   // a list of no rows commits none; keep() names the step's
  mover_->none();
}

void Card::state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot,
                        std::vector<mqb::mnemosyne::CopyPiece>& out) {
  const std::byte* image = snapshot && units_ ? units_->snapshot_of(request, pos) : nullptr;
  if (snapshot && !image) throw std::logic_error("Inkling 2 Mini: the last prompt call kept no state of this request at " +
                                            std::to_string(pos));
  inkling2::state_pieces(share_, request, pos, load, image, out);
}
size_t Card::state_bytes() const { return inkling2::state_bytes(share_); }
std::vector<mqb::speculation::CardRows> Card::kv_tensors() const { return inkling2::kv_tensors(share_); }
uint64_t Card::kv_key() const { return share_.shape.kv8 ? 8 : 16; }   // the bits of a cached value

void Card::placed(uint32_t request, uint32_t pos, uint32_t pending) {
  Control& ctl = share_.host_words().own[request];
  ctl.pos = pos;
  ctl.n_active = 0;
  ctl.cur_token[0] = pending;
}

// The text attention reads relative distances and has no rotary axes: images change the embedding's rows and nothing else.
void Card::media(uint32_t, std::shared_ptr<const mqb::media_tower::Placed> rows) {
  if (rows) mqb::media_tower::check_indexed(*rows, D::hidden, "Inkling 2 Mini: the image rows: ");
}

mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  if (!units_) units_ = std::make_unique<Units>(share_, *prompt.compute);
  return *units_;
}

}  // namespace model::inkling2
