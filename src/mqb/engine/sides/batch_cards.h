#pragma once
// The conductor as MQBAndermatt sees the cards of a copy: the model's table of lists as the verify lists a round may
// pick, a step in one of them, the rows a sampler reads, and what each request keeps.
#include <functional>
#include <vector>

#include "mqb/andermatt/parts.h"
#include "mqb/engine/conductor.h"

namespace mqb::engine {

class BatchCards final : public andermatt::Cards {
 public:
  // What the copy's settings say of its lists' prices: a list's shipped times, and the host between two rounds.
  struct Prices {
    std::function<std::vector<andermatt::Timed>(const model::ListRow& list)> ms;
    double rest_ms = 0;
  };
  // `max_len`: the positions a request may reach; `vocab`: a whole row's width; `deterministic`: only lists whose
  // rows are the plain step's bits are named.
  // `head`: runs the head of a request whose prompt has ended; its first id.
  BatchCards(Conductor& conductor, const Prices& prices, uint32_t max_len, uint32_t vocab, bool deterministic,
             std::function<uint32_t(uint32_t request)> head);
  // A drafter was loaded or unloaded: the lists the rounds may pick now. While a drafter follows kept rows from the
  // model's taps, a list whose taps the model does not give is none of them.
  void lists();

  const andermatt::CardFacts& facts() const override { return facts_; }
  const model::ListRow& model_row(uint32_t list) const { return c_.card(0).table()[table_.at(list)]; }   // facts().lists[list]
  uint32_t pos(andermatt::Request r) const override { return c_.pos(r); }
  uint32_t pending(andermatt::Request r) const override { return c_.pending(r); }
  uint32_t room(andermatt::Request r) const override;
  bool in_order(andermatt::Request r) const override { return c_.pool().in_order(r); }
  std::span<const uint32_t> verify(uint32_t list, std::span<const andermatt::Run> runs,
                                   std::span<const andermatt::Request> rows_of) override;
  andermatt::Row row(uint32_t index) override;
  void read_row(uint32_t index, std::span<float> logits) override {
    c_.read_rows(at_.at(index), 1, logits.data(), logits.size());
  }
  bool rows_kept() const override { return rows_kept_; }
  void commit(std::span<const andermatt::Keep> keeps) override;
  uint32_t head(andermatt::Request r) override { return head_(r); }
  void read_head(andermatt::Request r, std::span<float> logits) override {
    c_.read_head(r, logits.data(), logits.size());
  }
  void set_pending(andermatt::Request r, uint32_t id) override { c_.set_pending(r, id); }
  bool lost(andermatt::Request r) const override { return c_.lost(r); }

 private:
  Conductor& c_;
  std::function<uint32_t(uint32_t)> head_;
  Prices prices_;
  uint32_t max_len_;
  bool deterministic_;
  andermatt::CardFacts facts_;
  uint32_t far_ = 0;              // the table's ListRow::far
  std::vector<uint32_t> table_;   // facts_.lists[i] is this row of the model's table
  std::vector<uint32_t> ids_only_;   // ... and this one where no request reads the step's rows (the same row: none)
  bool rows_kept_ = false;           // the last verify's list kept its rows' logits
  std::vector<uint32_t> both_;       // ... and this one where some do and others do not (the same row: none)
  std::vector<uint32_t> ids_, at_;   // the last step's ids as the rounds count them, and each one's row of the list
  std::vector<Run> runs_;
  std::vector<Keep> keeps_;
  std::vector<std::vector<uint8_t>> paths_;
  Conductor::Best best_;
};

}  // namespace mqb::engine
