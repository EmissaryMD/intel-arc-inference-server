#include "model/qwen4/units.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>

#include "kernels/shapes.h"
#include "model/qwen4/exchange.h"
#include "model/qwen4/pieces.h"
#include "mqb/blocks/control.h"
#include "mqb/experts/experts.h"
#include "mqb/speculation/kinds/dflash/dflash.h"

namespace model::qwen4 {
namespace gs = mqb::blocks::gpu_state;
using mqb::blocks::Control;

namespace {
constexpr uint32_t kControls = 2;       // a chunk's: the pass's and this card's selected rows'
constexpr uint32_t kPartControls = 2;   // a part's: its own and the MTP head's
constexpr uint32_t kNgramControls = 2;  // ... and of the n-gram block under a row split (Q4PromptChunk::pctl)

// The rows the buffers of a walk are laid out for: a narrower walk writes the bytes a scratch of its rows has, and the
// experts lent past them stay.
uint32_t walk_rows(uint32_t widest, uint32_t scratch) {
  return widest <= kPfC ? kPfC : widest <= kPfCWide ? std::min(scratch, kPfCWide) : scratch;
}
size_t position_rows(const mqb::prefill::Room& r) { return qwen_vision::RowStage::positions(r.rows, r.parts()); }
}  // namespace

mqb::prefill::Room room_of(const Model& m, uint32_t prompt_rows) {
  mqb::prefill::Room r = mqb::prefill::room_for(m.cut, prompt_rows, m.desc.seqs);
  if (m.cards > 1 && !m.desc.dense()) r.together = prompt_rows, r.together_from = 64;
  return r;
}

mqb::speculation::TappedPrompts::Facts prompt_taps(const Model& m, uint32_t prompt_rows) {
  if (!m.taps) return {};
  return {.rows = m.tapped(), .window = m.tap_window, .cut = m.cut, .room = room_of(m, prompt_rows),
          .past = 256};   // the projection reads up to 256 rows whole
}

size_t extra_bytes(const Model& m, uint32_t prompt_rows) {
  const Qwen4ExpDesc& d = m.desc;
  size_t n = size_t(d.seqs) * q4_last_row_bytes(d) + mqb::speculation::TappedPrompts::bytes(prompt_taps(m, prompt_rows));
  if (m.cards > 1 && d.has_ple())   // a place a prompt in every chunk
    n += size_t(mqb::prefill::lanes_of(q4_settings(d), m.cards)) * (room_of(m, prompt_rows).parts() - 1) * kPleRing * d.hc_n() * 2;
  if (kernels::shapes(d).mrope) n += mqb::prefill::lanes_of(q4_settings(d), m.cards) * position_rows(room_of(m, prompt_rows)) * 12;
  return n;
}

// --- the memory ---------------------------------------------------------------------------------------------------

Units::Units(Card& card, const FamilyCard::PromptLists& lists)
    : card_(card), cards_(card.cards()), rank_(card.rank()), lanes_(mqb::prefill::lanes_of(q4_settings(card.one()), card.cards())),
      rows_(card.copy().loaded.pf_rows), overlap_(card.cards() > 1 && lists.copy != nullptr),
      rotation_parts_(rotation_parts(card.copy().loaded)),
      cx_(card.context(), *lists.compute), kc_(card.context()),
      s_(card.context(), card.desc(), card.model().max_len, rows_),
      last_(card.context(), l0::MemKind::Device, size_t(card.desc().seqs) * q4_last_row_bytes(card.one())),
      lane_(lanes_), images_(card.context(), state_images(card.state_bytes(), room_of(card.model(), rows_).images), card.copy().images), heads_(card.desc().seqs) {
  l0::Context& ctx = card.context();
  const Qwen4ExpDesc &one = card.one(), &d = card.desc();
  Q4LoadedModel& m = card.copy().loaded;
  PfDevSizes z = pf_dev_sizes(one, cards_, rows_, card.has_head());
  const uint32_t parts = room_of(card.model(), rows_).parts();
  z.ple_ring *= parts;
  gs::allocate<l0::Mem>(beside_, z, [&](std::string_view name, size_t bytes) {
    return l0::Mem(ctx, l0::MemKind::Device, bytes, name == "fold" || name == "yf" || name == "rot_box" ? 4096 : 64);
  });
  if (cards_ > 1) {
    card.copy().rotation.resize(cards_);
    if (beside_.rot_box) card.copy().rotation[rank_] = beside_.rot_box->as<uint32_t>();
  }
  taps_ = {ctx, prompt_taps(card.model(), rows_)};
  if (kernels::shapes(one).mrope) {
    positions_.emplace(ctx, l0::MemKind::Device, size_t(lanes_) * position_rows(room_of(card.model(), rows_)) * 12);
    for (uint32_t i = 0; i < 2 * lanes_; ++i)   // a lane's next chunk is staged while the last one may still run
      pictures_.push_back(std::make_unique<qwen_vision::RowStage>(ctx, rows_, parts));
  }
  prepare_hc_slabs(ctx, cx_, kc_, one, card.part(), m.hc_slab_bytes[rank_]);
  kc_.silu_table(cx_);
  if (one.int8(ProductKind::Mixers)) {
    int8_ = prepare_pf_int8(ctx, cx_, kc_, card.part(), d, rows_);
    s_.i8 = int8_.get();
  }
  prepare_mixer_slabs(ctx, cx_, kc_, card.part(), m.mixer_slab_bytes[rank_], int8_.get());
  lend();
}

Units::~Units() = default;   // the card engine has waited for the prompt list

void Units::lend() {
  mqb::experts::Experts* const experts = card_.experts();
  if (!experts) return;
  const Qwen4ExpDesc &one = card_.one(), &d = card_.desc();
  const uint32_t max_len = card_.model().max_len;
  // The buffers whose bytes past a narrow walk's stay lent through a short prompt; `whole`: between the prompts all of it
  // is lent.
  using Z = PrefillSizes;
  using S = Qwen4ExpPrefillScratch;
  struct Lent {
    const char* name;
    l0::Mem S::*mem;
    size_t Z::*bytes;
    bool whole = true;
  };
  static constexpr Lent kScratch[] = {
      {"xg", &S::xg, &Z::xg}, {"h", &S::h, &Z::h}, {"partials", &S::partials, &Z::partials},
      {"slab", &S::slab, &Z::slab}, {"gdn", &S::gdn, &Z::gdn}, {"o", &S::o, &Z::o}, {"q16", &S::q16, &Z::q16},
      {"attn_out", &S::attn_out, &Z::attn_out}, {"idx_f32", &S::idx_f32, &Z::idx_f32}, {"xn", &S::xn, &Z::xn},
      {"x", &S::x, &Z::x}, {"down_f32", &S::down_f32, &Z::down_f32}, {"y", &S::y, &Z::y}, {"H", &S::H, &Z::H, false},
      {"idx_q", &S::idx_q, &Z::idx_q, false}, {"scores", &S::scores, &Z::scores, false},
      {"lists", &S::lists, &Z::lists, false}, {"ab", &S::ab, &Z::ab, false}, {"logits", &S::logits, &Z::logits, false}};
  using D = PfDevSizes;
  struct LentBeside {
    const char* name;
    std::unique_ptr<l0::Mem> Beside::*mem;
    size_t D::*bytes;
    bool whole = false;
  };
  static constexpr LentBeside kBeside[] = {
      {"fold", &Beside::fold, &D::fold, true}, {"yf", &Beside::yf, &D::yf, true}, {"H1", &Beside::H1, &D::H1},
      {"lists1", &Beside::lists1, &D::lists1}, {"packed", &Beside::packed, &D::packed},
      {"x1", &Beside::x1, &D::x1, true}, {"route_rows", &Beside::route_rows, &D::route_rows}};
  std::vector<mqb::experts::WalkBytes> walks;
  std::vector<mqb::experts::Lend::Region> all = experts->buffers();
  const auto lent = [&](const char* name, const l0::Mem& m, size_t narrow, size_t wide, bool whole) {
    walks.push_back({&m, narrow, wide, name});
    if (whole) all.push_back({m.ptr(), m.size()});
  };
  const uint32_t wide = std::min(rows_, kPfCWide);
  const Z zn = prefill_sizes(d, max_len, kPfC), zw = prefill_sizes(d, max_len, wide);
  for (const Lent& l : kScratch) lent(l.name, s_.*l.mem, zn.*l.bytes, zw.*l.bytes, l.whole);
  if (cards_ > 1) {
    const D dn = pf_dev_sizes(one, cards_, kPfC, false), dw = pf_dev_sizes(one, cards_, wide, false);
    for (const LentBeside& l : kBeside) lent(l.name, *(beside_.*l.mem), dn.*l.bytes, dw.*l.bytes, l.whole);
  }
  std::vector<std::vector<std::pair<void*, size_t>>> requests;
  for (uint32_t r = 0; r < d.seqs; ++r) requests.push_back(card_.request(r).buffers.lend_regions());
  const Q4LoadedModel& m = card_.copy().loaded;
  experts->lend(rank_ ? m.tier1 : m.tier, {.narrow = kPfC, .wide = kPfCWide},
                mqb::experts::tail_regions(walks, std::move(all)), requests, card_.pool().elastic.get());
}

size_t Units::bytes() const {
  return s_.bytes() + last_.size() + (int8_ ? int8_->bytes() : 0) + gs::buffer_bytes<l0::Mem, PfDevSizes>(beside_) +
         taps_.bytes() + (positions_ ? positions_->size() : 0);
}

mqb::prefill::Room Units::room(mqb::prefill::Pass pass) const {
  if (pass != card_.desc().pass())
    throw std::logic_error(card_.desc().name + ": the copy was made for the other prompt pass");
  return room_of(card_.model(), rows_);
}

// --- between the cards ----------------------------------------------------------------------------------------------

mqb::prefill::PromptUnits::Crossings Units::crossings() const {
  return {2 * card_.one().layers, cross::kGroups};
}

void* Units::buffer(uint32_t lane, uint32_t buffer) const { return q4_cross_base(walks_, lane_[lane].own, buffer); }

// Lane `lane`'s rows of every buffer at the pitch of the call's rows. The first lane's rows are the scratch's own where it
// has a place for them.
void Units::bind_lane(uint32_t lane) {
  const Qwen4ExpDesc& one = card_.one();
  const size_t R = walks_.rows;
  Q4Lane& t = lane_[lane].own;
  t = {};
  t.H = s_.H.ptr(), t.inj = s_.inj.ptr(), t.x = s_.x.ptr();
  if (cards_ == 1) return;
  const size_t slot = 2 * R * one.hidden * 4;
  for (uint32_t k = 0; k < 2; ++k) t.fold[k] = reinterpret_cast<float*>(at(*beside_.fold, (lane * 2 + k) * slot));
  t.yf = beside_.yf->as<uint16_t>();
  if (lane) {
    t.x = at(*beside_.x1, (lane - 1) * pf_x_rows(one, walks_.rows).bytes);
    t.H = at(*beside_.H1, (lane - 1) * R * one.hc_n() * 2);
    t.inj = at(*beside_.inj1, (lane - 1) * R * one.hc * 4);
    t.lists = at(*beside_.lists1, (lane - 1) * R * kListRow * 4);
  }
  t.packed = at(*beside_.packed, size_t(lane) * tp_packed_rows(walks_.rows) * kListPacked * 4);
  t.routes = at(*beside_.route_rows, lane * R * kRouteWords * 4);
  t.ple_ring = at(*beside_.ple_ring, size_t(lane) * room_of(card_.model(), rows_).parts() * kPleRing * one.hc_n() * 2);
  if (beside_.rot_box) {   // the whole form of a rotated layer writes its words into the other card's box itself
    const size_t box = beside_.rot_box->size() / lanes_ / 4;
    t.rot_box = beside_.rot_box->as<uint32_t>() + lane * box;
    t.peer_rot_box = card_.copy().rotation.at(mqb::fiber::UbersMeerFiber::other(rank_, cards_)) + lane * box;
  }
}

// --- a call -----------------------------------------------------------------------------------------------------------

ChunkShape Units::shape(const mqb::prefill::Chunk& chunk) const {
  return {.pos = chunk.parts.front().pos, .rows = chunk.rows, .split = chunk.split.split(), .cuts = chunk.cuts, .scratch = walk_rows(chunk.widest, rows_),
          .overlap = overlap_, .rotation = rotation_parts_, .together = chunk.together != 0};
}
std::vector<mqb::prefill::Unit> Units::units(const mqb::prefill::Chunk& chunk) const {
  if (cards_ == 1) return {mqb::prefill::Unit{}};   // its launches take what a crossing would part
  return unit_facts(card_.one(), shape(chunk));
}
uint32_t Units::copies_ahead(const mqb::prefill::Plan& plan, uint32_t walk) const {
  return card_.experts() ? card_.experts()->copies_ahead(plan, walk) : 0;
}

void Units::begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) {
  const Qwen4ExpDesc& one = card_.one();
  l0::Context& ctx = card_.context();
  plan_ = &plan;
  runs_ = runs;
  const uint32_t widest = plan.chunks.front().widest;
  walks_ = {.cx = &cx_, .kc = &kc_, .s = &s_, .m = &card_.copy().loaded, .desc = &card_.desc(), .cards = cards_, .rank = rank_,
            .overlap = overlap_, .rows = walk_rows(widest, rows_), .kept = last_.ptr(), .head = card_.model().head,
            .head_R = beside_.mtp_R.get(), .head_part = beside_.mtp_part.get(), .head_q16 = beside_.mtp_q16.get()};
  if (taps_) walks_.tap_layers = &card_.model().tap_layers, walks_.tap_rows = taps_.memory(0);
  if (beside_.rot_box) {
    const CardSeat::Landing& l = card_.landing(card_.crossings().rotation_at());
    walks_.state = static_cast<uint32_t*>(l.state);
    walks_.spin_limit = l.limit;
  }
  for (uint32_t l = 0; l < lanes_; ++l) bind_lane(l);
  for (const mqb::prefill::Run& r : runs) card_.claim(r.request);
  heads_.begin(runs);
  if (card_.experts()) card_.experts()->begin(plan, runs);

  // the chunks' Controls, and where each part's taps lie among its walk's
  Control* const words = words_.take<Control>(ctx, plan.chunks.size() * kControls +
                                                          plan.parts.size() * (kPartControls + kNgramControls));
  taps_.begin(plan);
  Control* const part_words = words + plan.chunks.size() * kControls;
  for (uint32_t c = 0; c < plan.chunks.size(); ++c) {
    const mqb::prefill::Chunk& chunk = plan.chunks[c];
    for (uint32_t i = 0; i < chunk.parts.size(); ++i) {
      const mqb::prefill::Part& p = chunk.parts[i];
      const uint32_t n = part0(chunk) + i;
      const Card::Request& q = card_.request(p.request);
      Control* const w = part_words + size_t(n) * kPartControls;
      w[0] = *q.control.host;
      w[0].pos = p.pos;
      w[0].n_active = p.rows;
      w[0].cut_rows = w[0].cut_rows_hi = 0;
      if (q.head_control) {   // the head's pass is one position behind: from pos - 1 on
        w[1] = *q.head_control->host;
        w[1].pos = p.pos ? p.pos - 1 : 0;
        w[1].n_active = mtp_prefill_rows(p.pos, p.rows);
      }
    }
    Control* const w = words + size_t(c) * kControls;
    w[0] = part_words[size_t(part0(chunk)) * kPartControls];
    w[0].n_active = chunk.rows;
    w[1] = w[0];   // the rows of the chunk this card scores and selects
    if (cards_ > 1) {
      const auto [first, end] = tp_selected_rows(one, chunk.rows, rank_);
      w[1].pos = chunk.parts[0].pos + first;
      w[1].n_active = end - first;
    }
  }

  images_.begin(plan);
  copies_.clear();
  for (const mqb::prefill::StateImages::Point& p : images_.points()) copies_.push_back(copies_of(p.request, p.pos));
}

mqb::prefill::HostSource* Units::host_rows() { return card_.copy().prompt_rows.get(); }

// The request's state on this card as copies into an image.
std::vector<Units::StateCopy> Units::copies_of(uint32_t request, uint32_t pos) {
  const Qwen4ExpDesc& d = card_.one();
  std::vector<uint32_t> recurrent, attention;
  for (uint32_t l = 0; l < d.layers; ++l) (d.is_qsa(l) ? attention : recurrent).push_back(l);
  const size_t tail = size_t(kIdxTail) * d.idx_dim * 2;
  std::vector<StateCopy> out;
  size_t off = 0;
  for (const SnapRun& r : state_runs(d, Q4Placement::one(d), pos, card_.model().head)) {
    if (!r.pad && !r.zero) {
      uint32_t layer = d.layers;
      const bool ngram = r.tensor == SnapTensor::PleIds || r.tensor == SnapTensor::PleRing;
      switch (r.tensor) {
        case SnapTensor::GdnState: layer = recurrent[r.offset / gdn_state_bytes_per_layer(d)]; break;
        case SnapTensor::ConvRing: layer = recurrent[r.offset / conv_ring_bytes_per_layer(d)]; break;
        case SnapTensor::IdxTail: layer = attention[r.offset / tail]; break;
        case SnapTensor::PleIds:
        case SnapTensor::PleRing: layer = d.ple_layer; break;
        default: break;
      }
      // the convolution's ring on every card, for whichever computed the rows; else what a save takes of this card
      const bool ring = r.tensor == SnapTensor::PleRing;
      for (const mqb::mnemosyne::CopyPiece& p :
           run_pieces(d, {&r, 1}, cards_, ring, card_.tensors(request), nullptr, off))
        for (size_t i = 0; p.card == rank_ && i < p.count; ++i)
          out.push_back({layer, ngram, ring, p.dev + i * p.dev_step(), p.at + i * p.host_step(), p.row_bytes});
    }
    off += r.bytes;
  }
  return out;
}

// The chunk's description, and what the host has to do before its first command.
void Units::open(const mqb::prefill::Chunk& chunk) {
  const Qwen4ExpDesc& one = card_.one();
  const uint32_t c = index(chunk), first = part0(chunk), lane = chunk.lane, n = uint32_t(chunk.parts.size());
  if (chunk.index == 0)
    kc_.use(tp_short_set(one, walks_.rows, chunk.parts[0].pos, chunk.rows) && cards_ > 1 ? "short" : "");

  Lane& L = lane_[lane];
  L.walk.reset();
  L.runs.clear();
  Control* const words = words_.as<Control>() + size_t(c) * kControls;
  Control* const parts = words_.as<Control>() + plan_->chunks.size() * kControls;
  const bool split = chunk.split.split();
  const bool taps = rank_ == 0 || split;
  qwen_vision::RowStage* const pictures = pictures_.empty() ? nullptr : pictures_[c % pictures_.size()].get();
  if (pictures) pictures->begin(positions_->as<uint32_t>() + lane * position_rows(room_of(card_.model(), rows_)) * 3);
  for (uint32_t i = 0; i < n; ++i) {
    const mqb::prefill::Part& p = chunk.parts[i];
    Card::Request& q = card_.request(p.request);
    const Control* const own = parts + size_t(first + i) * kPartControls;
    Q4PfRun& r = L.runs.emplace_back(Q4PfRun{.row0 = p.row0, .pos = p.pos, .C = p.rows, .b = &q.buffers, .ctl = own,
                                                    .ids = chunk.ids + p.row0, .head = q.head.get(), .head_ctl = own + 1});
    r.ple = p.brought;
    if (taps) r.taps = taps_.at(chunk, p), r.tap0 = p.tap0;
    if (pictures) r.pos3 = pictures->stage(q.media.get(), p.pos, p.rows);
    if (p.last) {
      r.last_at = p.request;
      heads_.put(p.request, Head{p.pos + p.rows, cards_ > 1 && tp_i8_sums(one, chunk.rows)});
    }
  }
  if (pictures) pictures->upload(cx_);

  Q4PromptChunk k{.card = &walks_, .lane = &L.own, .runs = L.runs, .ctl = words, .rctl = words + 1,
                      .pctl = parts + plan_->parts.size() * kPartControls + size_t(first) * kNgramControls, .split = split, .chunk = &chunk};
  L.ring = card_.experts() ? card_.experts()->reads(chunk) : std::nullopt;
  if (L.ring) k.ring = &*L.ring;
  if (chunk.together)
    for (uint32_t i = c - chunk.index; i < c; ++i) k.route_row += plan_->chunks[i].rows;
  k.together = chunk.together;
  if (!images_.points(chunk).empty())
    k.after = [this, first, split](uint32_t h, uint32_t layer, bool ngram_state, bool owner) {
      const std::span<const mqb::prefill::StateImages::Point> points = images_.points();
      for (size_t i = 0; i < points.size(); ++i)
        if (points[i].part == first + h)
          for (const StateCopy& x : copies_[i])
            if (x.layer == layer && x.ngram == ngram_state && (!x.ring || (split ? owner : rank_ == 0)))
              cx_.copy(images_.at(points[i]) + x.at, x.dev, x.bytes);
    };
  if (cards_ > 1) {
    L.units = chunk_units(one, shape(chunk));
    k.turned_apart = std::ranges::any_of(L.units, [&](const ChunkUnit& u) {
      return u.part == ChunkUnit::Part::First && u.block % 2 && one.forms.int3(u.block / 2);
    });
  }
  L.walk.emplace(k);
}

bool Units::unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) {
  if (unit == 0) open(chunk);
  Lane& l = lane_[chunk.lane];
  if (cards_ == 1) return l.walk->whole(), false;
  const std::optional<std::span<const mqb::prefill::Chunk>> call = std::exchange(together_, std::nullopt);
  if (!call) {
    l.walk->unit(l.units.at(unit), at);
  } else if (call->empty()) {
    l.walk->taken(l.units.at(unit), at);
  } else {
    std::vector<At> ats;
    std::vector<Q4ChunkWalk::Beside> beside;
    ats.reserve(call->size());
    for (const mqb::prefill::Chunk& other : call->subspan(1)) beside.push_back({&*lane_[other.lane].walk, &ats.emplace_back(at.of(other.index))});
    l.walk->unit(l.units.at(unit), at, beside);
  }
  return unit + 1 < l.units.size();
}

bool Units::tails(const mqb::prefill::Plan&, uint32_t) const { return cards_ > 1; }
void Units::tail(const mqb::prefill::Chunk& chunk, At& at) { lane_[chunk.lane].walk->tail(at); }

mqb::prefill::PromptUnits::Staged Units::staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const {
  if (rank_ != 0) return {};
  return taps_.staged(chunk, part, s_.partials.ptr(), prefill_sizes(card_.desc(), card_.model().max_len, walks_.rows).partials);
}

void Units::walked(const mqb::prefill::Plan&, uint32_t, uint32_t) {
  if (rank_ == 0) moe_counts_flush();
}

void Units::end(const mqb::prefill::Plan&, std::span<const uint32_t> rows) {
  if (card_.experts()) card_.experts()->end(rows);
  images_.end();
  plan_ = nullptr;
  runs_ = {};
}

void Units::dropped() {
  heads_.begin(runs_);
  if (card_.experts()) card_.experts()->dropped();
  images_.dropped();
  plan_ = nullptr;
  runs_ = {};
}

// Decode's final mixer and head over the prompt's last row. The Control is written into the card's before it and read
// back behind it, as around a decode list.
void Units::head(uint32_t request) {
  const Head h = heads_.take(request);
  Card::Request& q = card_.request(request);
  Control& c = *q.control.host;
  c.pos = h.end - 1;
  c.n_active = 1;
  c.cut_rows = c.cut_rows_hi = 0;
  cx_.copy(q.control.card, &c, sizeof(Control));
  const void* const kept = static_cast<const uint8_t*>(last_.ptr()) + size_t(request) * q4_last_row_bytes(card_.one());
  // the MTP head's pass left the prompt's last row where its first draft reads it
  q4_prompt_head(cx_, kc_, card_.copy().loaded, card_.part(), q.buffers, kept, q.head ? q.head->hh_row(0) : nullptr,
                     card_.desc(), cards_, rank_, h.int8_sums);
  if (cards_ == 1)   // one card's head leaves the id where the next step reads it: a step's answers lie elsewhere
    cx_.copy(static_cast<uint8_t*>(q.control.card) + offsetof(Control, out_token),
             static_cast<const uint8_t*>(q.control.card) + offsetof(Control, cur_token), 4);
  cx_.copy(&c, q.control.card, sizeof(Control));
}

}  // namespace model::qwen4
