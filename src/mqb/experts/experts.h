#pragma once
// The routed experts that lie in host memory, on one card: read ahead of a prompt's chunks into places on the card
// (mqb/experts/ahead.h), and between prompts copied into the card memory nobody uses then, where the decode lists read
// them (mqb/experts/lend.h). The table the lists read an expert's address from is written only while no list of the copy
// runs.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/sync_event.h"
#include "mqb/experts/ahead.h"
#include "mqb/experts/lend.h"
#include "mqb/experts/part.h"
#include "mqb/experts/prompt_reads.h"
#include "mqb/experts/settings.h"
#include "mqb/experts/tier.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace mqb::experts {

class Experts {
 public:
  using Region = Lend::Region;
  // `part` and `settings` outlive this.
  // `changed`: the table's rows as they are now (the host's experts keep a copy of them).
  Experts(l0::Context& ctx, const Part& part, const Settings& settings,
          std::function<void(const std::vector<uint64_t>&)> changed);

  // What the settings lend of the prompt scratch's regions, of each request's buffers and of the K/V pool's segments
  // (`pool`: null where it does not grow), given once when the scratch is made; every copy lands before this returns.
  // `walks`: the rows of the prompt walks that leave a part of the scratch alone.
  void lend(const Tier& tier, Walks walks, const std::vector<Region>& scratch,
            std::span<const std::vector<std::pair<void*, size_t>>> requests, const mnemosyne::ElasticKv* pool);

  // The read ahead's memory, which is lent with the prompt scratch: the first of `scratch`'s regions.
  std::vector<Region> buffers() const;

  // --- while no list of the copy runs -------------------------------------------------------------------------------
  // Whether settle() has something to do, now or once the copies on their way have landed; settle(): those that landed since
  // are read from the card, the next ones start, and the buffers of requests given back (free()) are lent. `rests`: no
  // request runs, and the next one should wait for little.
  bool waits() const;
  void settle(bool rests = false);
  // A request's buffers are its own again; true: they held experts, and the caller zeroes them.
  bool claim(uint32_t request);
  // Request `request` begins anew, nobody uses it until its next call: its buffers are lent at the next settle(), and the
  // prompt's scratch where no other prompt goes on.
  void left(uint32_t request);
  // The K/V pool takes its next segment from the experts, or has given its last one back.
  void unlend_segment(uint32_t segment);
  void lend_segment(uint32_t segment);

  // --- a prompt call --------------------------------------------------------------------------------------------------
  // How many layers of experts the chunks of the plan's walk `walk` may stand apart, where they have some copied ahead of them:
  // the places of the read ahead. 0: they have none. By the table as begin() will leave it:
  // the prompt takes its scratch back from the experts lent there, and the K/V pool's segments are as they are. Asked behind
  // the pages the call takes, so a pool that grew for it counts.
  uint32_t copies_ahead(const prefill::Plan& plan, uint32_t walk) const;
  // Before its first walk: the scratch its chunks write is given back. Plan and runs stay until end() or dropped().
  void begin(const prefill::Plan& plan, std::span<const prefill::Run> runs);
  // Chunk `chunk` of the plan, asked once, before its first commands: what it reads ahead (prompt_reads.h), none where the
  // card holds every expert the call leaves on it or the chunk reads them in host memory.
  std::optional<View> reads(const prefill::Chunk& chunk);
  // The call read `rows[k]` ids of run k; or it failed, and its requests begin anew. The scratch is free until the next
  // prompt where none goes on: copies into it start at the next settle().
  void end(std::span<const uint32_t> rows);
  void dropped();

  size_t bytes() const;   // card memory: the read ahead's and the table's rows

 private:
  // Whether some of the plan's chunks `of` copy experts ahead: the settings and the call's rows say so, and the table that
  // begin() leaves has one in host memory: the places they are copied to, 0 where none is.
  uint32_t copies(const prefill::Plan& plan, std::span<const prefill::Chunk> of) const;
  void moved();
  void give_scratch();
  l0::Context& ctx_;
  const Part& part_;
  const Settings& settings_;
  uint32_t layers_;
  std::function<void(const std::vector<uint64_t>&)> changed_;
  std::unique_ptr<Ahead> ahead_;
  std::unique_ptr<l0::SyncEventPool> events_;   // [2 x layers]
  std::unique_ptr<Lend> lend_;
  struct Request {
    uint32_t group = 0;
    bool lent = false, free = false;
  };
  std::vector<Request> requests_;
  PromptsOpen open_;
  const prefill::Plan* plan_ = nullptr;   // the call's, where it reads ahead
  std::span<const prefill::Run> runs_;
};

}  // namespace mqb::experts
