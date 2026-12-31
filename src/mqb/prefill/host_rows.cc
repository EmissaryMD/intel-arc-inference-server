#include "mqb/prefill/host_rows.h"

#include <algorithm>
#include <utility>

namespace mqb::prefill {

HostRows::HostRows(std::span<l0::Context* const> cards, HostSource& source, uint32_t lanes, uint32_t rows, uint32_t requests)
    : cards_(cards.begin(), cards.end()), source_(source), lanes_(lanes), rows_(rows), requests_(requests), memory_(2 * size_t(lanes)) {}

void HostRows::begin(Plan& plan, std::span<const Run> runs) {
  drop();
  uint32_t parts = parts_;
  for (const Chunk& c : plan.chunks) parts = std::max(parts, uint32_t(c.parts.size()));
  if (parts > parts_) {
    there_ = std::make_unique<l0::SyncEventPool>(*cards_[0], std::vector<const l0::Context*>(cards_.begin(), cards_.end()),
                                                 uint32_t(memory_.size()) * parts);
    parts_ = parts;
  }
  const size_t row = source_.row_bytes();
  for (std::unique_ptr<l0::Mem>& m : memory_)
    if (!m) m = std::make_unique<l0::Mem>(*cards_[0], l0::MemKind::Host, rows_ * row);
  for (uint32_t c = 0; c < plan.chunks.size(); ++c) {
    Part* const part = plan.parts.data() + (plan.chunks[c].parts.data() - plan.parts.data());
    for (uint32_t i = 0; i < plan.chunks[c].parts.size(); ++i)
      part[i].brought = {memory_[slot(c)]->as<uint8_t>() + part[i].row0 * row, there_->handle(slot(c) * parts_ + i)};
  }
  plan_ = &plan;
  runs_ = runs;
  base_ = starts(plan);
  reads_.clear();
  checked_ = 0;
}

void HostRows::chunk(const Chunk& chunk) {
  // the chunks that have ended on every card: the walks before; of a walk of more chunks than lanes all but the last ones
  const Walk& w = plan_->walks[chunk.walk];
  const uint32_t ended = w.chunk0 + (w.chunks > lanes_ && chunk.index > lanes_ ? chunk.index - lanes_ - 1 : 0);
  this->ended(ended);
  const uint32_t c = at(chunk), upto = std::min(std::max(c, ended + 2 * lanes_ - 1), uint32_t(plan_->chunks.size()) - 1);
  while (reads_.size() <= upto) {
    const uint32_t next = uint32_t(reads_.size());
    const std::span<const Part> parts = plan_->chunks[next].parts;
    std::vector<size_t>& reads = reads_.emplace_back();
    for (uint32_t i = 0; i < parts.size(); ++i) {
      const Part& p = parts[i];
      const uint32_t event = slot(next) * parts_ + i;
      there_->host_reset(event);
      reads.push_back(source_.start(p.request, base_[p.run], runs_[p.run].ids.data(), p.pos, p.rows,
                                    memory_[slot(next)]->as<uint8_t>() + p.row0 * source_.row_bytes(),
                                    [there = there_.get(), event] { there->host_signal(event); }));
    }
  }
  for (const size_t n : reads_[c]) source_.hand(n);
}

void HostRows::recorded(const Chunk& chunk) {
  if (at(chunk) + 1 != plan_->chunks.size()) return;
  for (size_t k = 0; k < runs_.size(); ++k)
    if (const Run& r = runs_[k]; !r.ahead.empty()) {
      // the ids of both calls in a row: the first rows of the next one are named by the last ids of this
      std::vector<uint32_t> ids(r.ids.begin(), r.ids.end());
      ids.insert(ids.end(), r.ahead.begin(), r.ahead.end());
      source_.warm(r.request, base_[k], ids.data(), base_[k] + uint32_t(r.ids.size()), uint32_t(r.ahead.size()));
    }
}

void HostRows::ended(uint32_t chunks) {
  for (; checked_ < std::min<size_t>(chunks, reads_.size()); ++checked_)
    for (const size_t n : reads_[checked_]) source_.wait(n);
}

void HostRows::end(std::span<const uint32_t> rows) {
  for (size_t k = 0; k < runs_.size(); ++k)
    if (rows[k]) source_.read(runs_[k].request, base_[k], runs_[k].ids.data(), rows[k]);
  drop();
}

void HostRows::drop() noexcept {
  source_.over();
  plan_ = nullptr;
  runs_ = {};
}

std::shared_ptr<void> HostRows::expect(std::span<const uint32_t> prompt, uint32_t from, uint32_t rows) const {
  const size_t most = source_.cached() / (size_t(2) * requests_);
  rows = uint32_t(std::min({size_t(rows), most, prompt.size() - std::min<size_t>(from, prompt.size())}));
  return rows == 0 ? nullptr : source_.expect(prompt, from, rows);
}

}  // namespace mqb::prefill
