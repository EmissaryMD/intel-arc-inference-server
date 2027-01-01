#include "mqb/engine/copy.h"

#include <algorithm>
#include <exception>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/card_fault.h"
#include "kernels/kernels.h"
#include "l0/written_once.h"
#include "model/limits.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/mnemosyne/kv_form.h"

namespace mqb::engine {

Copy::Prompt Copy::prompt_of(const model::Settings& settings, uint32_t cards, const model::CopyAsk& ask) {
  const bool int8 = ask.pass == mqb::prefill::Pass::L0Int8;
  Prompt p;
  p.cut = mqb::prefill::cut_of(settings, cards, ask.pass, ask.deterministic);
  p.split = [&settings, cards, int8](uint32_t rows, uint32_t chunks) {
    return fiber::UbersMeerFiber::of(settings, cards, rows, int8, chunks);
  };
  // no chunk is wider than the scratch, and the table's narrower entries stay
  for (mqb::prefill::Cut::Rows& r : p.cut.rows) r.rows = std::min(r.rows, ask.chunk_rows);
  if (p.cut.rows.empty()) p.cut.rows = {{0, ask.chunk_rows}};
  if (cards > 1) p.waits = settings.prompt.exchange.at(cards).waits;
  return p;
}

Copy::Copy(std::span<l0::Context* const> ctx, const model::ModelFamily& family,
           const model::CheckpointFacts& checkpoint, const model::CopyAsk& asked, const Prompt& prompt,
           const BatchCards::Prices& prices, std::span<const size_t> spare)
    : seats_(ctx) {
  kernels::check_whole_build();
  const uint32_t n = uint32_t(ctx.size());
  model::CopyAsk ask = asked;
  // the next step's rows of a table are read ahead, beside the model's own drafting layer on few cards alone
  const std::optional<model::Ngram> table = family.info().settings ? family.info().settings->ngram : std::nullopt;
  ask.tells_next = table && (!speculation::wants_head(ask.drafter) || n <= table->ahead_drafter_cards);
  std::vector<model::CardSeat> seats = seats_.add(family.crossings(ask, n));
  for (uint32_t r = 0; r < n && r < spare.size(); ++r) seats[r].spare_bytes = spare[r];
  host_plan_ = HostPlan::settle(ctx, family, checkpoint, ask, seats);
  shares_ = family.cards(ctx, checkpoint, ask, seats);
  if (const uint32_t rows = model::most_rows(shares_[0]->lists()); rows > ask.step_rows)
    throw std::logic_error(std::format("{}: a list of {} rows, and what stands beside the model takes {} of a step", family.info().name, rows,
                                       ask.step_rows));
  if (family.info().writes)   // a model that does not write has no pages, and reads as many rows as asked
    for (const auto& s : shares_)
      ask.max_len = uint32_t(std::min<uint64_t>(ask.max_len, uint64_t(ask.pool_pages + s->lends().pages) * mnemosyne::kKvPage));
  max_len_ = ask.max_len;
  std::vector<std::unique_ptr<card::Card>> engines;
  for (uint32_t r = 0; r < n; ++r) engines.push_back(std::make_unique<card::Card>(*ctx[r], *shares_[r], seats[r], ask));
  // no pages: a model that does not write
  Conductor::Memory memory{ask.requests, ask.pool_pages, ask.pool_pages == 0 ? 0 : (ask.max_len + mnemosyne::kKvPage - 1) / mnemosyne::kKvPage};
  if (const uint32_t step = family.pool_growth(ask, n).step; step != 0) memory.loan = step;
  conductor_ = std::make_unique<Conductor>(ctx, std::move(engines), seats_, memory);
  contract_assert(ask.pool_pages == 0 ||
                  conductor_->pool().keeps_order() == (model::pages_of(ask.requests) == model::Pages::InOrder));

  draft_cards_ = std::make_unique<DraftCards>(*conductor_);
  std::vector<speculation::Taps*> taps;
  std::vector<model::FamilyCard*> shares;
  for (auto& s : shares_) taps.push_back(&s->taps()), shares.push_back(s.get());
  drafters_ = std::make_unique<speculation::SpeculationEngine>(*draft_cards_, ctx, taps);
  conductor_->drafters(drafters_.get());

  prompt_copy_ = std::make_unique<PromptCopy>(
      *conductor_, ctx, shares, drafters_.get(),
      PromptCopy::Shape{prompt.cut.lanes, prompt.cut.joined, prompt.waits, ask.max_len,
                        {family.info().vocab, checkpoint.hidden}});
  // every card multiplies in the forms the model's settings name for the pass (prompt.int8_products), whatever room it had
  const bool int8_pass = ask.pass == mqb::prefill::Pass::L0Int8;
  int8_kinds_ = family.info().settings->prompt.int8_kinds(int8_pass, n);
  if (const model::Limits* const limits = family.info().limits; int8_pass && limits) both_ways_ = limits->by.at(n).both_ways;
  for (uint32_t r = 0; r < n; ++r)
    if (const auto held = shares_[r]->memory().int8; held != int8_kinds_)
      throw std::logic_error(std::format("{}: card {} multiplies {} in int8 in the prompt pass, the model names {}",
                                         family.info().name, r, model::names(held), model::names(int8_kinds_)));
  prompt_ = std::make_unique<mqb::prefill::XMXCaesar>(
      *prompt_copy_, prompt.cut, prompt.split, ask.pass);
  batch_ = std::make_unique<BatchCards>(*conductor_, prices, ask.max_len, family.info().vocab, ask.deterministic,
                                        [this](uint32_t request) { return prompt_->head(request); });
  for (uint32_t q = 0; q < ask.requests; ++q) conductor_->reset(q);
  conductor_->memory_check();   // what the start wrote is what later checks compare with
}

void Copy::int8_kinds(model::Forms<model::ProductKind> kinds) {
  if (((kinds.bits ^ int8_kinds_.bits) & ~both_ways_.bits) != 0)
    throw std::invalid_argument(std::format("the prompt pass multiplies {} in int8, asked for {}: only {} can change", model::names(int8_kinds_),
                                            model::names(kinds), model::names(both_ways_)));
  for (uint32_t r = 0; r < cards(); ++r) prompt_copy_->units(r).int8_kinds(kinds);
}

mqb::prefill::Read Copy::read(const mqb::prefill::Call& call) {
  std::string said;
  if (l0::written_once::on()) {
    size_t rows = 0;
    for (const mqb::prefill::Run& r : call.runs) {
      rows += r.ids.size();
      said += std::format("{}request {}: {} rows at {}", said.empty() ? "" : ", ", r.request, r.ids.size(), conductor_->pos(r.request));
    }
    said = std::format("a prompt call of {} rows ({})", rows, said);
  }
  mqb::prefill::Read out = prompt_copy_->read(*prompt_, call);
  if (!said.empty()) conductor_->prompt_call(std::move(said));
  return out;
}

// The components go before the conductor they stand on, the conductor before the shares, the shares before the seats.
Copy::~Copy() {
  batch_.reset();
  prompt_.reset();
  prompt_copy_.reset();
  if (!common::card_faulted()) try {
      conductor_->memory_check();
    } catch (const std::exception& e) {   // a destructor lets nothing out
      std::println(stderr, "memory check: {}", e.what());
      common::exit_faulted();
    }
  conductor_->drafters(nullptr);
  drafters_.reset();
  draft_cards_.reset();
  conductor_.reset();
  shares_.clear();
}

}  // namespace mqb::engine
