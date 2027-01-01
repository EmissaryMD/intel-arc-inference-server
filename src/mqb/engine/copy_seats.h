#pragma once
// Where each card of a copy sits and how its decode lists reach the other cards: the landings and events a part
// asked for (the model, a kind of drafter), laid out by UbersMeerFiber's mailbox. The conductor resets the events
// before a submission, reads every card's failure words behind it and starts the crossings from zero once the cards
// are idle after a failed call. One card has no crossing: every call is a no-op there.
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/sync_event.h"
#include "model/model_family.h"
#include "mqb/fiber/ubers_meer_mailbox.h"

namespace mqb::engine {

class CopySeats {
 public:
  explicit CopySeats(std::span<l0::Context* const> ctx);
  uint32_t cards() const { return uint32_t(ctx_.size()); }
  // The memory one card's ends of a part's crossings take in a copy of `cards` cards, before there is one.
  static size_t bytes(const model::CrossingAsk& ask, uint32_t cards) {
    return fiber::UbersMeerFiber::mailbox_bytes(boxes_of(ask), cards);
  }
  // The crossings of one part, laid out between the cards while they are idle: each card's ends, in rank order.
  // They live until the copy ends. `limit`: the rounds a reader polls before it gives up (0: the kernels' own).
  std::vector<model::CardSeat> add(const model::CrossingAsk& ask, uint32_t limit = 0);

  // Before a submission: the events no list has signalled yet.
  void reset_events();
  // A call failed: lists that wait on an event go on.
  void release_events() noexcept;
  // The list that copies card `card`'s failure words to the host, last in each of its submissions (null: none).
  // `held`: the one of a submission that waits behind another on the card's queue, which holds its own: a list
  // is on a queue once at a time.
  ze_command_list_handle_t report(uint32_t card, bool held = false) const;
  // Card `card`'s first failure of a crossing, as the last report read it.
  std::optional<std::string> failed(uint32_t card) const;
  // ... read now, where no report was in the lists that ended: failed() is as the cards' words are.
  void read_failures();
  // Whether a landing of these holds nothing between two calls (model::LandingAsk::words), and with every card idle the
  // words that were left in such landings.
  bool words() const;
  uint64_t left();
  // Every card idle: the landings, the counters and the failure words start from zero.
  void zero();

 private:
  static std::vector<fiber::UbersMeerFiber::Box> boxes_of(const model::CrossingAsk& ask) {
    std::vector<fiber::UbersMeerFiber::Box> out;
    for (const model::LandingAsk& a : ask.landings)
      out.push_back({"", a.rows, size_t(a.rows) * a.turns * a.row_bytes, a.counter_bytes, a.own_bytes, a.words});
    return out;
  }
  struct Part {
    std::unique_ptr<fiber::UbersMeerFiber::Mailbox> mail;
    std::vector<fiber::UbersMeerFiber::Box> boxes;
    std::vector<std::vector<model::CardSeat::Landing>> landings;   // by card
    std::unique_ptr<l0::SyncEventPool> events;
    std::vector<void*> handles;
  };
  std::vector<l0::Context*> ctx_;
  std::vector<std::unique_ptr<Part>> parts_;
  std::vector<std::unique_ptr<l0::CmdList>> reports_;   // two a card: a submission's, a held one's
};

}  // namespace mqb::engine
