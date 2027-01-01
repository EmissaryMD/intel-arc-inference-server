// A chat's bytes on a card: its state (model/qwen4/pieces.h says how a run of the image lies on N cards; a share names
// its own card's part of it), and its rows on the pool's pages (mqb/speculation/chat_pieces.h).
#include <algorithm>
#include <cstring>

#include "kernels/experts/kernels.h"
#include "model/qwen4/card.h"
#include "model/qwen4/pieces.h"
#include "model/qwen4/units.h"

namespace model::qwen4 {
using mqb::mnemosyne::CopyPiece;

namespace {
// Of the copy's pieces, this card's: what is zero in the image and on no card is named by card 0.
void own_pieces(std::vector<CopyPiece>&& all, uint32_t rank, std::vector<CopyPiece>& out) {
  for (CopyPiece& p : all)
    if (p.card == rank) out.push_back(p);
}
}  // namespace

SnapBase Card::tensors(uint32_t r) const {
  const Request& q = request(r);
  // asked for every card; the other cards' pieces are not kept, so this card's tensor stands for theirs
  return [this, &q](uint32_t, SnapTensor t) -> uint8_t* {
    const l0::Mem* m = snap_mem(q.buffers, q.head.get(), t);
    return m ? m->as<uint8_t>() : nullptr;
  };
}

void Card::state_pieces(uint32_t r, uint32_t pos, bool load, bool snapshot, std::vector<CopyPiece>& out) {
  const Q4Placement whole = Q4Placement::one(one());
  const std::vector<SnapRun> runs = state_runs(one(), whole, pos, model().head);
  // (no image: the prompt pass stopped at the point, and the request stands there)
  const uint8_t* const image = snapshot ? units_->image_of(r, pos) : nullptr;
  if (image) return own_pieces(image_pieces(runs, cards(), image, 0), rank(), out);
  if (load) {
    claim(r);
    request(r).control->gdn_pend = 0;   // rows kept before go with the state they belong to
  }
  own_pieces(run_pieces(one(), runs, cards(), load, tensors(r)), rank(), out);
}

// The pool's tensors in the image's order: every sparse layer's K and V, their scales, its index keys, then the MTP head's
// the same way. A card's K and V are its heads' rows; an index key stands for idx_compress positions and is the same on
// every card; the head's lie whole on the card that has it (the others name them without a base), one row
// behind: a row needs the next id.
std::vector<mqb::speculation::CardRows> Card::kv_tensors() const {
  // a tensor this card has not is the other card's
  return pool_layout(desc_, pool_->placement, pool_->rows, model().head ? &one() : nullptr, has_head()).tensors(pool_->at());
}

void Card::saved(uint32_t, uint32_t pos, std::span<uint8_t> image) {
  if (rank() != 0 || !desc_.has_ple()) return;
  // before a prompt's first position the n-gram ids are the end-of-sequence id, which the gather reads there
  size_t at = 0;
  for (const SnapRun& r : state_runs(one(), Q4Placement::one(one()), pos, model().head)) {
    if (r.zero && r.tensor == SnapTensor::PleIds)
      for (size_t i = 0; i < r.bytes; i += 4) std::memcpy(image.data() + at + i, &desc_.ple_eos, 4);
    at += r.bytes;
  }
}

void Card::restored(uint32_t r, uint32_t pos, std::span<const uint8_t> image) {
  if (rank() != 0 || copy_->rows.empty()) return;
  // the host's copy of the id history, from the image the cards' rings were filled from
  std::vector<CopyPiece> pieces;
  own_pieces(run_pieces(one(), state_runs(one(), Q4Placement::one(one()), pos, model().head), cards(), true, tensors(r)),
             0, pieces);
  ring_after(copy_->rows[r].stage.get(), pieces, image.data(),
                 static_cast<const uint8_t*>(request(r).buffers.ple_ids_ring()), kPleRing)();
}

void Card::taken(uint32_t r, uint32_t from) {   // the host's copy of the id history
  if (rank() == 0 && !copy_->rows.empty()) copy_->rows[r].stage->take_ring(*copy_->rows[from].stage);
}

size_t Card::state_bytes() const { return state_snapshot_bytes(one(), model().head); }
uint64_t Card::kv_key() const {
  // the rows' form, the head's rows among them, and the cards: a run's bytes lie card after card
  return uint64_t(1) | uint64_t(one().kv8) << 1 | uint64_t(model().head) << 2 | uint64_t(cards()) << 8;
}

FamilyCard::Memory Card::memory() const {
  namespace gs = mqb::blocks::gpu_state;
  Memory m;
  const Q4DevicePart& p = copy_->loaded.parts[rank()];
  m.weights = p.bytes + p.rope_bytes;
  for (const std::unique_ptr<l0::Mem>* x : {&p.mixer_slab, &p.hc_slab, &p.hc_up_i8})
    if (*x) m.weights += (*x)->size();
  m.host = copy_->loaded.mirror_bytes / cards();
  const auto add = [&](const auto& b) {
    m.kv += b.bytes(gs::Group::Kv);
    m.state += b.bytes(gs::Group::State) + b.bytes(gs::Group::Scratch);
  };
  for (const std::unique_ptr<Request>& q : requests_) {
    add(q->buffers);
    if (q->head) add(*q->head);
  }
  for (const std::unique_ptr<Stage>& s : stages_) add(s->buffers);
  m.kv += pool_->bytes(gs::Group::Kv);
  m.state += pool_->bytes(gs::Group::State) + step_taps_.bytes();
  if (units_) m.scratch = units_->bytes() + (experts_ ? experts_->bytes() : 0);
  if (units_ && units_->int8_mixers()) m.int8.add(ProductKind::Mixers);
  if (p.hc_up_i8) m.int8.add(ProductKind::Residuals);
  if (kernels::experts::pf_moe_i8(one())) m.int8.add(ProductKind::Experts);
  if (rank() == 0) m.later = state_images(state_bytes(), room_of(model(), copy_->loaded.pf_rows).images).most();   // one memory for the cards
  return m;
}

}  // namespace model::qwen4
