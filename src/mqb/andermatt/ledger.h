#pragma once
// What each request has waited for: the counts behind the bounds that no request may pass, in one place.
#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>

#include "mqb/andermatt/parts.h"

namespace mqb::andermatt {

struct Ledger {
  struct Of {
    uint32_t undrafted = 0;         // rounds that drafted since a draft of it was verified
    uint32_t waited = 0;            // prompt calls in a row that read others only, while it is the oldest prompt
    double last_ms = -1;            // when it last wrote (below 0: not yet)
    double pause_ms = 0;            // the longest time between two of its ids
    double owed_ms = 0;             // ... beside prompt calls that owed it the pause
    uint64_t ids = 0;               // written
    uint32_t skipped = 0;           // rounds it ran in and wrote nothing
  };
  std::vector<Of> of;
  explicit Ledger(uint32_t requests) : of(requests) {}

  void reset(Request r) { of[r] = {}; }
  // A prompt call ended; `oldest`: the prompt that came first, whether the call read rows of it.
  void read(Request oldest, bool rows) {
    uint32_t& waited = of[oldest].waited;
    waited = rows ? 0 : oldest == last_ ? waited + 1 : 1;
    last_ = oldest;
  }
  void wrote(Request r, uint32_t ids, double now, bool owed) {
    Of& o = of[r];
    if (o.last_ms >= 0) {
      o.pause_ms = std::max(o.pause_ms, now - o.last_ms);
      if (owed) o.owed_ms = std::max(o.owed_ms, now - o.last_ms);
    }
    o.last_ms = now;
    o.ids += ids;
  }

  // The bound a request has passed, by name; empty: none.
  // - "rounds": every round writes at least one id of every answer
  // - "drafts": a draft of it is verified within `window` rounds that draft
  // - "prompt calls": the oldest prompt has every second call at least
  // - "pause": beside a prompt call that owes it the pause, two of its ids lie at most `pause_ms` apart
  std::string_view broken(Request r, uint32_t window, double pause_ms) const {
    const Of& o = of[r];
    if (o.skipped > 0) return "rounds";
    if (o.undrafted > window) return "drafts";
    if (o.waited > 1) return "prompt calls";
    if (o.owed_ms > pause_ms) return "pause";
    return {};
  }

 private:
  Request last_ = 0;   // the oldest prompt of the last call
};

}  // namespace mqb::andermatt
