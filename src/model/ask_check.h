#pragma once
// What no copy of any model is, refused once for every family from its own facts (FamilyInfo, pool_growth): a family's
// plan and cards call it before they read the ask.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "model/limits.h"
#include "model/model_family.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/speculation/speculation_engine.h"

namespace model {

inline void check_ask(const ModelFamily& family, const CopyAsk& ask, uint32_t rank, uint32_t cards) {
  const FamilyInfo& info = family.info();
  const std::string name(info.name);
  if (!info.settings->splits.find(cards) || rank >= cards) {
    std::string on;
    for (const uint32_t c : info.settings->cards()) on += (on.empty() ? "" : " or ") + std::to_string(c);
    throw std::invalid_argument(name + ": a copy lies on " + on + " card(s), not on " + std::to_string(cards));
  }
  if (ask.requests == 0 || ask.requests > info.requests_a_card * cards)
    throw std::invalid_argument(name + ": a copy on " + std::to_string(cards) + " card(s) holds 1 to " +
                                std::to_string(info.requests_a_card * cards) + " requests, not " +
                                std::to_string(ask.requests));
  if (ask.max_len == 0 || ask.max_len > info.trained_context)
    throw std::invalid_argument(name + ": a request holds 1 to " + std::to_string(info.trained_context) +
                                " positions, not " + std::to_string(ask.max_len));
  if (const uint32_t most = info.limits->rows(ask.pass == mqb::prefill::Pass::L0Int8); ask.chunk_rows == 0 || ask.chunk_rows > most)
    throw std::invalid_argument(name + ": a prompt chunk holds 1 to " + std::to_string(most) + " rows, not " +
                                std::to_string(ask.chunk_rows));
  if (!info.writes) {
    if (ask.pool_pages != 0 || ask.drafter != 0)
      throw std::invalid_argument(name + ": it does not write, so a copy of it has no K/V pages and no drafter");
    return;
  }
  // a pool that grows may start below the context: its loans bring it there
  const ModelFamily::PoolGrowth grow = family.pool_growth(ask, cards);
  if ((grow.step == 0 || ask.pool_pages < grow.start) && ask.pool_pages < mqb::mnemosyne::kv_pages(ask.max_len))
    throw std::invalid_argument(name + ": a pool of " + std::to_string(ask.pool_pages) + " pages holds no request of " +
                                std::to_string(ask.max_len) + " positions");
  if (ask.drafter != 0 && !std::ranges::contains(info.drafters, ask.drafter))
    throw std::invalid_argument(name + ": this drafter is not one of the model's");
  const auto& int8 = info.settings->prompt.int8;
  if (ask.pass == mqb::prefill::Pass::L0Int8 && int8 && int8->cache && ask.kv != int8->cache->form)
    throw std::invalid_argument(name + ": its int8 prompt pass does not run on this K/V cache: " + std::string(int8->cache->reason));
  // what a block drafter reads of the model's rows; DSpark is the model's own and lies with it
  const auto& taps = ask.taps;
  if (mqb::speculation::wants_taps(ask.drafter) && ask.drafter != mqb::speculation::kDSpark && (taps.layers.empty() || taps.window == 0))
    throw std::invalid_argument(name + ": the drafter names no layers to read, or no positions");
  if (taps.layers.empty() || info.taps.layers.empty()) return;
  if (!std::ranges::equal(taps.layers, info.taps.layers) || (info.taps.window != 0 && taps.window > info.taps.window)) {
    std::string of;
    for (const uint32_t l : info.taps.layers) of += (of.empty() ? "" : ", ") + std::to_string(l);
    throw std::invalid_argument(name + ": its lists leave a drafter the rows behind the layers " + of +
                                (info.taps.window ? ", at most " + std::to_string(info.taps.window) + " positions back" : "") +
                                "; this one reads others");
  }
}

}  // namespace model
