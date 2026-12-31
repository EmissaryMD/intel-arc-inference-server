#pragma once
// A chat's bytes on one card of Inkling 2 Mini, as pieces: the window visits' rings and the convolutions' histories
// (its state), and the full visits' rows of the pool's pages. Where they lie, on the card and in the stored image; the
// copies are the copier's.
//
// The image has one layout whatever the cards: a row is every head's part side by side in rank order. The rings lie by
// position, rows [pos - 1023, pos) of each window visit, the last one last; the attention's and the
// experts' histories are the same on every card and stand there once.
#include <cstdint>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "model/inkling2/share.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/speculation/chat_pieces.h"

namespace model::inkling2 {

// The state of a request that stands at `pos`. `image` not null: the card's own copy of it at a snapshot point.
void state_pieces(const Share& share, uint32_t request, uint32_t pos, bool load, const std::byte* image,
                  std::vector<mqb::mnemosyne::CopyPiece>& out);
size_t state_bytes(const Share& share);

// A visit's part of that state copied into `image`, the card's own copy (StateLayout for one card).
void snapshot_visit(const Share& share, l0::CmdList& list, uint32_t request, uint32_t pos, uint32_t visit,
                    std::byte* image);

// The pool's rows of every full visit's keys, then values, then their scales.
std::vector<mqb::speculation::CardRows> kv_tensors(const Share& share);

}  // namespace model::inkling2
