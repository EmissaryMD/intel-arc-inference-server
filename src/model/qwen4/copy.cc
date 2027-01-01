#include "model/qwen4/copy.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "model/flash_next/ngram/table.h"
#include "model/qwen4/load.h"
#include "model/qwen4/units.h"

namespace model::qwen4 {

namespace {
// Whether two copies' n-gram tables are the same bytes: of one checkpoint, on as many cards, the rows in one place.
bool same_tables(const Copy& a, const Copy& b, const l0::Context& card) {
  return a.dir == b.dir && a.model.cards == b.model.cards && b.ctx[0]->handle() == card.handle() &&
         a.model.options.rows_on_drive == b.model.options.rows_on_drive;
}
}  // namespace

Q4LoadedModel Copy::load(std::span<l0::Context* const> cards, const CopyAsk& ask, std::span<const CardSeat> seats,
                         std::span<const std::shared_ptr<const Copy>> alive) {
  Model& m = model;
  std::vector<size_t> spare;
  for (const CardSeat& s : seats) spare.push_back(s.spare_bytes);
  const auto share = std::ranges::find_if(alive, [&](const auto& c) { return same_tables(*this, *c, *cards[0]); });
  settled = settle(m, dir, spare, mqb::experts::host_free(ask.host_free), ask.host_tables);
  const Settled& s = settled;
  LoadAsk of{.desc = m.desc, .placement = m.placement, .max_len = first_len(m.desc, m.max_len), .head = m.head,
             .prompt_rows = s.prompt_rows, .rows_on_drive = m.options.rows_on_drive, .weights_cache = m.options.weights_cache};
  if (!s.tier.empty()) of.tier = s.tier[0];
  if (s.tier.size() > 1) of.tier1 = s.tier[1];
  Q4LoadedModel out = qwen4::load(cards, dir, of, share != alive.end() ? &(*share)->loaded : nullptr);
  for (uint32_t r = 0; r < m.cards; ++r) out.mixer_slab_bytes[r] = s.mixer_slabs(r), out.hc_slab_bytes[r] = s.residual_slabs(r);
  m.desc.pool_seg = s.pool.segment;
  m.desc.pool_borrow = s.pool.borrow;
  out.desc = m.desc;
  return out;
}

std::shared_ptr<Copy> Copy::on(std::span<l0::Context* const> cards, const CheckpointFacts& checkpoint,
                               const CopyAsk& ask, std::span<const CardSeat> seats) {
  static std::mutex mu;
  static std::vector<std::weak_ptr<const Copy>> known;
  const std::lock_guard loading(mu);   // a copy waits for the tables of the one before it
  std::vector<std::shared_ptr<const Copy>> alive;
  for (const auto& w : known)
    if (auto c = w.lock()) alive.push_back(std::move(c));
  auto copy = std::make_shared<Copy>(cards, checkpoint, ask, seats, alive);
  known.assign(alive.begin(), alive.end());
  known.push_back(copy);
  return copy;
}

Copy::Copy(std::span<l0::Context* const> cards, const CheckpointFacts& checkpoint, const CopyAsk& ask,
           std::span<const CardSeat> seats, std::span<const std::shared_ptr<const Copy>> alive)
    : model(model_of(checkpoint, ask, uint32_t(cards.size()))), dir(checkpoint.dir), loaded(load(cards, ask, seats, alive)),
      ctx(cards.begin(), cards.end()) {
  if (loaded.ple_reader) {
    rows.resize(ask.requests);
    const std::vector<const l0::Context*> all(ctx.begin(), ctx.end());
    for (Rows& r : rows) {
      r.stage = std::make_unique<Q4PleStage>(*ctx[0], *loaded.ple_reader, loaded.desc, model.request_rows());
      r.ready = std::make_unique<l0::SyncEvent>(*ctx[0], all);
    }
    std::vector<Q4PleStage*> stages;
    for (const Rows& r : rows) stages.push_back(r.stage.get());
    prompt_rows = std::make_unique<flash_next::PromptRows>(loaded.desc, *loaded.ple_reader, std::move(stages));
  }
  // The lists that hand experts off to the CPU are built where it computes some: a request's run by themselves.
  std::vector<const mqb::experts::Routed*> experts;
  for (const Q4DevicePart& p : loaded.parts) experts.push_back(&p.experts);
  host_experts = mqb::experts::hosts(cards, experts, model.options.host_experts, ask.requests);
  if (!host_experts.empty()) model.lists = table_of(model, ask, true);
}

void Copy::begin(uint32_t request, uint32_t pos, const uint32_t* ids, uint32_t n, std::span<const uint8_t> parent) {
  Rows& r = rows[request];
  r.ready->host_reset();
  r.begun = true;
  r.stage->begin(pos, ids, n, parent);
}

void Copy::end(uint32_t request, Q4PleStage::Clock::time_point until) {
  Rows& r = rows[request];
  if (!std::exchange(r.begun, false)) return;
  try {
    r.stage->finish(until);
  } catch (...) {
    r.ready->host_signal();
    throw;
  }
  r.ready->host_signal();
}

void Copy::give_up(uint32_t request) noexcept {
  try {
    end(request, Q4PleStage::Clock::now() + Q4PleStage::kLimit);
  } catch (...) {   // the call that failed throws its own error
  }
}

}  // namespace model::qwen4
