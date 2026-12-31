#include "model/muse15/card.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

#include "model/muse15/tensors.h"
#include "mqb/loader/load.h"
#include "mqb/speculation/kinds/dflash/dflash.h"

namespace model::muse {

using mqb::blocks::Control;
using mqb::speculation::CardRows;
using mqb::mnemosyne::kKvPage;

// A row's best ids on this card's columns with their logits, for a sampler: ids [rows][kBest], then the values.
static size_t best_bytes(uint32_t rows) { return size_t(rows) * kBest * 8; }

std::vector<CardRows> Weights::rings(const Dims& s) const {
  std::vector<CardRows> r;
  for (uint32_t l = 0; l < s.d.layers; ++l)
    if (s.d.is_sliding(l))
      for (const bool v : {false, true}) r.push_back(ring(s, l, v));
  return r;
}

std::vector<CardRows> Weights::paged(const Dims& s) const {
  std::vector<CardRows> r;
  for (uint32_t l = 0; l < s.d.layers; ++l) {
    if (s.d.is_sliding(l)) continue;
    r.push_back({layers[l].k->as<uint8_t>(), s.codes_row()});
    r.push_back({layers[l].v->as<uint8_t>(), s.codes_row()});
    r.push_back({layers[l].kv_so->as<uint8_t>(), s.scales_row()});
  }
  return r;
}

Card::Card(l0::Context& ctx, const Dims& dims, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint,
           uint32_t pool_pages, const Built& built, const CardSeat& seat, size_t spare)
    : s_(dims), dev_(ctx, dims), table_(muse::lists(dims.requests, built)), stepped_(dims.requests) {
  if (!seat.landings.empty()) land_ = seat.landings[0];
  const Muse15Desc& d = s_.d;

  to_load_.emplace(table_of(w_, s_, std::move(checkpoint)));
  mqb::loader::allocate(*to_load_, ctx);
  size_ = sizes(s_, to_load_->bytes(mqb::loader::Place::Card), most_rows(table_), has_trees(table_), pool_pages);
  held_ = size_.memory();
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!d.is_sliding(l)) continue;
    Layer& ly = w_.layers[l];
    for (auto* ring : {&ly.k, &ly.v}) {
      *ring = dev_.make(size_.ring);
      mqb::blocks::zero(dev_.now, *ring);
    }
  }

  make_pool(pool_pages, spare);
  make_scratch();
  for (uint32_t i = 0; i < table_.size(); ++i) {
    if (table_[i].role != ListRole::Keep) continue;
    Keeper k{.list = i, .rows = table_[i].rows, .mover = mqb::blocks::PathMover::make(ctx)};
    std::vector<void*> rings, codes, scales;
    for (const CardRows& t : w_.rings(s_)) rings.push_back(t.base);
    for (const CardRows& t : w_.paged(s_)) (t.row_bytes == s_.codes_row() ? codes : scales).push_back(t.base);
    k.mover->ring(std::move(rings), s_.ring_row(), kRing, kRing);
    k.mover->pool(std::move(codes), s_.codes_row());
    k.mover->pool(std::move(scales), s_.scales_row());
    taps_.moved_by(*k.mover);
    k.mover->tables();
    keepers_.push_back(std::move(k));
  }
  prompt_ = std::make_unique<Prompt>(s_, dev_, w_,
                                     Prompt::Head{b_.ctrl, ctrl_host_->ptr(), b_.part, b_.logits, b_.argmax_part},
                                     pages_->ptr(), size_);
}

Card::~Card() = default;

// The pool's tensors. Where the prompt pass can use bf16 copies of weights (`l0`) and the pool may grow, the memory
// left over is cut into the pool's next segments: they hold copies until requests need the pages. Pages that are no
// whole segments (mqb::mnemosyne::ElasticKv takes no others) stay as many as were asked for, and the copies have the memory
// left over to themselves.
void Card::make_pool(uint32_t pages, size_t spare) {
  const uint32_t most = s_.requests * s_.table_pages();
  const size_t page_bytes = muse::page_bytes(s_.d, s_.at.cards), seg_bytes = kPoolSeg * page_bytes;
  const uint32_t segments = s_.int8_pass || most <= pages || pages % kPoolSeg != 0
                                ? 0
                                : uint32_t(std::min<size_t>((most - pages) / kPoolSeg, spare / seg_bytes));
  pool_.emplace(dev_.ctx, pages, kPoolSeg, segments);
  for (uint32_t l = 0; l < s_.d.layers; ++l) {
    if (s_.d.is_sliding(l)) continue;
    w_.layers[l].k = pool_->tensor(s_.codes_row());
    w_.layers[l].v = pool_->tensor(s_.codes_row());
    w_.layers[l].kv_so = pool_->tensor(s_.scales_row());
  }
  pool_->start(w_.paged(s_), dev_.now);
  held_.kv = pool_->bytes() + size_.page_table;
  if (segments != 0) held_.weights += segments * pool_->elastic()->segment_bytes();

  pages_ = dev_.make(size_.page_table);
  mqb::blocks::zero(dev_.now, pages_);
  pages_host_ = dev_.host(size_.page_table);
  if (!s_.int8_pass) place_copies(spare - segments * seg_bytes);
}

// Where each linear's bf16 copy goes: into `own` bytes of its own memory, the rest into the pool's segments.
void Card::place_copies(size_t own) {
  uint8_t* lent = nullptr;
  const mqb::mnemosyne::ElasticKv* const elastic = pool_->elastic();
  const size_t seg = elastic ? elastic->segment_bytes() : 0;
  for (uint32_t j = 0; elastic && j < elastic->segments(); ++j) {
    const auto runs = elastic->segment_runs(j);
    if (j == 0) lent = static_cast<uint8_t*>(runs[0].first);
    if (runs.size() != 1 || runs[0].first != lent + j * seg)
      throw std::logic_error("muse: the KV pool's segments are not one range");
  }
  const std::vector<CopyPlace> places =
      copy_places(s_.d, own, elastic ? elastic->segments() * seg : 0, s_.at.cards);
  size_t i = 0;
  for (Layer& ly : w_.layers)
    for (WeightCopy& w : ly.copies) {
      const CopyPlace& c = places.at(i++);
      if (c.in == CopyPlace::In::Own) w.own = dev_.make(c.bytes), held_.weights += c.bytes;
      if (c.in != CopyPlace::In::Segments) continue;
      w.lent = lent + c.at;
      w.lent_last = uint32_t((c.at + c.bytes - 1) / seg);
    }
}

// A linear's copy is there while every segment it reaches into is: the pool takes the last segments first.
void Card::note_segments() {
  const uint32_t here = pool_->elastic()->segments() - pool_->elastic()->borrowed();
  for (Layer& ly : w_.layers)
    for (WeightCopy& w : ly.copies) {
      if (!w.lent) continue;
      w.lent_out = w.lent_last >= here;
      if (w.lent_out) w.ready = false;
    }
}

uint32_t Card::lend_pages(uint32_t pages) {
  const uint32_t given = pool_->lend(pages, [](uint32_t) {}, dev_.now);
  if (given == 0) return 0;
  note_segments();
  const size_t bytes = given / kPoolSeg * pool_->elastic()->segment_bytes();
  held_.weights -= bytes;
  held_.kv += bytes;
  return given;
}

void Card::take_back(uint32_t pages) {
  pool_->take_back(pages, [&](uint32_t) {
    held_.weights += pool_->elastic()->segment_bytes();
    held_.kv -= pool_->elastic()->segment_bytes();
  });
  note_segments();
}

Sizes sizes(const Dims& s, size_t loaded, uint32_t rows, bool trees, uint32_t pages) {
  using mqb::blocks::Rows;
  const Muse15Desc& d = s.d;
  const size_t R = rows, H = d.hidden, C = kPrefillChunk, I = s.inter(), Q = s.q_n(), keys = std::max(kSlidingTgt, kFullTgt);
  Sizes z{.loaded = loaded, .pool = pages * page_bytes(d, s.at.cards),
          .page_table = size_t(s.requests) * s.table_pages() * sizeof(uint32_t),
          .ring = size_t(s.requests) * kRing * s.ring_row(), .rings = 2 * d.sliding_before(d.layers),
          .lanes = mqb::prefill::lanes_of(kMuse15, s.at.cards), .int8_pass = s.int8_pass};
  z.step = {.h = R * H * 2,
            .x_data = Rows::data_bytes(kRowsForm, rows, s.inter()),   // as wide as the widest linear's, down's
            .x_scales = Rows::scales_bytes(kRowsForm),
            .x_sums = Rows::sums_bytes(kRowsForm, s.inter()),
            .part = R * 4 * std::max({size_t(2) * s.qkvg_n(), 4 * H, 2 * I, size_t(4) * s.vocab()}),
            .qv = R * Q * 2,
            .g = R * Q * 2,
            .attn_acc = s.q_heads() * keys * kHalf * d.head_dim * 4,
            .attn_ms = s.q_heads() * keys * kHalf * 8,
            .attn_out = R * Q * 2,
            .logits = R * s.vocab() * 4,
            .argmax_part = R * s.argmax_groups() * 2 * 4,
            .sw_amax = R * (I / 256) * 4,
            .post_a = R * H * 2,
            .post_ssa = R * (H / 256) * 4,
            .post_ssh = R * (H / 256) * 4,
            .post_mh = R * (H / 256) * 4,
            .post_mn = R * (H / 256) * 4,
            .ctrl = 2 * sizeof(Control),
            .tree = trees ? kMostRows * sizeof(mqb::draft_tree::TreeRow) : 0};
  const bool wire = tp_sums_int8(s.at.cards, s.int8_pass);
  z.lane = {.ctrl = s.requests * sizeof(Control),
            .ids = C * 4,
            .h = C * H * 2,
            .xq = C * I * 2,
            .part = C * 2 * I * 2,
            .q = C * Q * 2,
            .g = C * Q * 2,
            .attn = C * Q * 2,
            .xq_i8 = s.int8_pass ? C * I : 0,
            .xs = s.int8_pass ? C * 4 : 0,
            .xsum = s.int8_pass ? C * (I / 256) * 4 : 0,
            .peer = 2 * size_t(s.at.cards - 1) * C * H * 2,
            .wire = wire ? C * mqb::fiber::UbersMeerFiber::int8_row_bytes(d.hidden) : 0};
  z.prompt = {.wide_k = size_t(s.max_len) * s.kv_n() * 2,
              .wide_v = size_t(s.max_len) * s.kv_n() * 2,
              .silu = 65536 * 4,
              .sigmoid = 65536 * 2,
              .unpacked = s.int8_pass ? 0 : max_linear_kn(d, s.at.cards) * 2,
              .last_rows = s.requests * H * 2};
  z.taps = mqb::speculation::TappedSteps::bytes({.rows = tap_rows_of(s), .most = s.taps ? rows : 0}) +
           mqb::speculation::TappedPrompts::bytes(Prompt::taps_of(s));
  return z;
}

FamilyCard::Memory Sizes::memory() const {
  using mqb::blocks::gpu_state::bytes;
  FamilyCard::Memory m{.weights = loaded, .kv = pool + page_table, .state = rings * ring,
                       .scratch = bytes(step) + lanes * bytes(lane) + bytes(prompt) + taps};
  if (int8_pass) m.int8.push_back(Dims::kInt8Linears);
  return m;
}

void Card::make_scratch() {
  const uint32_t R = most_rows(table_);
  scratch_ = mqb::blocks::allocate(dev_.ctx, size_.step);
  static_cast<StepOf<void*>&>(b_) = mqb::blocks::places(scratch_);
  b_.x = {.form = kRowsForm, .data = b_.x_data, .scales = b_.x_scales, .sums = b_.x_sums};
  ctrl_host_ = dev_.host(size_.step.ctrl);
  if (scratch_.tree) tree_host_ = dev_.host(size_.step.tree);
  // the best ids' partials and answers lie in the attention's partials, which the next list writes before it reads them
  if (mqb::blocks::TopLogits::scratch_bytes(s_.vocab(), R, kBest) > size_.step.attn_acc)
    throw std::logic_error("muse: the attention's partials hold no best ids of " + std::to_string(R) + " rows");
  best_ = std::make_unique<mqb::blocks::TopLogits>(dev_.ctx, best_kernels(s_), s_.vocab(), kBest);
  best_->warm(dev_.now, b_.logits, b_.attn_acc, size_.step.attn_acc);
  best_host_ = dev_.host(best_bytes(R));
  taps_ = {dev_.ctx, {.rows = rows(), .most = s_.taps ? R : 0}};
}

// --- lists ---------------------------------------------------------------------------------------------------------

std::vector<ListWords> Card::words(const ListKey& key) {
  const ListRow& l = table_.at(key.list);
  if (l.role == ListRole::Best) return {};   // its launches bring the ids to the host
  if (l.role == ListRole::Keep) {
    const auto t = std::ranges::find(keepers_, key.list, &Keeper::list)->mover->tables();
    return {{t.card, t.host, t.bytes}};
  }
  std::vector<ListWords> w{{b_.ctrl, ctrl_host_->ptr(), (l.rows > kHalf ? 2 : 1) * sizeof(Control)}};
  if (l.role == ListRole::Tree) w.push_back({b_.tree, tree_host_->ptr(), l.rows * sizeof(mqb::draft_tree::TreeRow)});
  return w;
}

uint32_t Card::record(const ListKey& key, uint32_t, l0::CmdList& into) {
  const ListRow& l = table_.at(key.list);
  if (l.role == ListRole::Keep) std::ranges::find(keepers_, key.list, &Keeper::list)->mover->record(into);
  else if (l.role == ListRole::Best) best_->record(into, b_.logits, l.rows, b_.attn_acc, best_host_->ptr());
  else record_rows(l, key.variant == 1, {into});
  return UINT32_MAX;   // a list reads its rows' positions
}

PageTable Card::page_table() { return {pages_->ptr(), pages_host_->as<uint32_t>(), s_.table_pages()}; }

uint32_t Card::set_step(const ListKey& key, std::span<const StepRun> runs) {
  const ListRow& l = table_.at(key.list);
  const Fill f = fill(l, runs, s_.kv_stride(), s_.requests, s_.max_len);
  for (const StepRun& r : runs)
    if (r.pos + r.ids.size() > uint64_t(r.pages.size()) * kKvPage)
      throw std::out_of_range("muse: a step of request " + std::to_string(r.request) + " past its pages");
  std::memcpy(ctrl_host_->ptr(), f.ctrl.data(), f.halves * sizeof(Control));
  if (l.role == ListRole::Tree) std::memcpy(tree_host_->ptr(), f.tree.data(), l.rows * sizeof(mqb::draft_tree::TreeRow));
  ++steps_;
  for (const StepRun& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    stepped_[r.request] = {.step = steps_, .list = key.list, .pos = r.pos, .row0 = r.row0, .rows = n,
                           .pages = {r.pages.begin() + r.pos / kKvPage, r.pages.begin() + mqb::mnemosyne::kv_pages(r.pos + n)}};
  }
  return f.variant;
}

StepRows Card::step_rows(const ListKey& key, uint32_t) {
  const ListRow& l = table_.at(key.list);
  const bool share = s_.at.cards > 1;
  if (l.role == ListRole::Best) {
    auto* const ids = best_host_->as<uint32_t>();
    return {.rows = l.rows, .width = kBest, .ids = ids, .values = ids + size_t(l.rows) * kBest, .real = s_.d.vocab,
            .first = s_.at.rank * s_.vocab()};
  }
  if (l.role == ListRole::Keep) return {};
  const size_t row = size_t(s_.vocab()) * 4;
  const auto half = [&](uint32_t h, uint32_t rows) {
    Control& c = ctrl_host_->as<Control>()[h];
    const bool wide = rows > 8;
    return StepRows{.rows = rows, .ids = wide ? c.wide_out : c.out_token,
                    .values = !share ? nullptr : wide ? c.deep_out : c.out_value,
                    .logits = static_cast<uint8_t*>(b_.logits) + size_t(h) * kHalf * row, .logits_row = row,
                    .logits_first = s_.at.rank * s_.vocab()};
  };
  StepRows r = half(0, std::min(l.rows, kHalf));
  if (l.rows > kHalf) {
    more_ = half(1, kHalf);
    r.more = &more_;
  }
  return r;
}

// --- keeping rows --------------------------------------------------------------------------------------------------

void Card::keep(std::span<const Kept> kept, std::vector<ListKey>& run) {
  for (const Kept& k : kept) {
    const Stepped& s = stepped_.at(k.request);
    if (k.rows == 0 || k.path.empty()) continue;
    if (k.path.size() != k.rows || k.path[0] != 0 || !std::ranges::is_sorted(k.path, std::less_equal<>{}) ||
        k.path.back() >= s.rows)
      throw std::invalid_argument("muse: a kept path names the row at each depth of its step, the pending id's first");
  }
  for (const Kept& k : kept) {
    const Stepped& s = stepped_[k.request];
    if (s.step == 0 || table_[s.list].role != ListRole::Tree) continue;
    Keeper& w = *std::ranges::find(keepers_, table_[s.list].rows, &Keeper::rows);
    w.mover->keep(s.step, {.request = k.request, .pos = s.pos, .row0 = s.row0, .pages = s.pages},
                  k.rows != 0 ? k.path : std::span<const uint8_t>{});
    const ListKey key{.list = w.list};
    if (w.mover->stage() && std::ranges::find(run, key) == run.end()) run.push_back(key);
  }
}

void Card::path_lists(const ListKey& step, std::span<const StepRun>, std::vector<ListKey>& run) const {
  run.push_back({.list = std::ranges::find(keepers_, table_.at(step.list).rows, &Keeper::rows)->list});
}
void Card::no_path(const ListKey& step, std::span<const StepRun>) {
  std::ranges::find(keepers_, table_.at(step.list).rows, &Keeper::rows)->mover->none();
}

// --- a chat --------------------------------------------------------------------------------------------------------

// The state at a snapshot point is the window before that point, which the rows behind it have not written over.
void Card::state_pieces(uint32_t request, uint32_t pos, bool load, bool, std::vector<mqb::mnemosyne::CopyPiece>& out) {
  mqb::speculation::ring_pieces(s_.at, w_.rings(s_), request, kRing, kRingKeep, pos, load, out);
}

size_t Card::state_bytes() const {
  return size_t(s_.d.sliding_before(s_.d.layers)) * kRingKeep * s_.d.sliding_kv_bytes();
}
std::vector<CardRows> Card::kv_tensors() const { return w_.paged(s_); }
// "MUSE15", and the form of the image: whole rows of the K/V heads whatever the number of cards.
uint64_t Card::kv_key() const { return 0x4D555345'31350001ull; }

void Card::media(uint32_t, std::shared_ptr<const mqb::media_tower::Placed> rows) {
  if (rows) mqb::media_tower::check_indexed(*rows, s_.d.hidden, "Muse Glimmer 1.5: the image rows: ");
}

mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  prompt_->bind(*prompt.compute);
  return *prompt_;
}

// --- a drafter's view ----------------------------------------------------------------------------------------------

mqb::speculation::TapRows Card::rows() const {
  return tap_rows_of(s_);
}
const void* Card::step_taps(const ListKey& list) const {
  const ListRole role = table_.at(list.list).role;
  return role == ListRole::Step || role == ListRole::Tree ? taps_.at() : nullptr;
}
static mqb::speculation::Weight packed(const Slot& w, uint32_t group) {
  return {.data = w.ptr(), .scales = w.scales(), .offsets = w.offsets(), .K = w.K, .N = w.N, .bits = 4, .group = group};
}
// Codes u8 [id][hidden / 2], scales and offsets f16 [id][hidden / group].
mqb::speculation::Embedding Card::embedding() const {
  return {.table = packed(w_.emb, s_.d.group)};
}
// The linears' layout: codes u32 [hidden / 8][column], scales and offsets f16 [hidden / group][column].
mqb::speculation::Head Card::head() const {
  const Slot& h = w_.head;
  return {.exact = packed(h, s_.d.group), .first = s_.at.rank * h.N,
          .rows = h.N, .vocab = s_.d.vocab, .vocab_used = s_.d.vocab};
}
// The residual's landing is laid out for the model's own rows; a drafter asks for landings of its own.
const CardSeat::Landing* Card::landing(uint32_t) const {
  return nullptr;
}

}  // namespace model::muse
