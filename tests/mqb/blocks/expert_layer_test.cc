// The order of a step through a layer of routed experts (mqb/blocks/expert_layer.h), on a recorder that writes it down: a
// model's own launches stand between the hand-off to the CPU and the first product, with and without experts on the CPU,
// and without them the step is the same but for them. A layer that lies whole on one card of two: that card goes on as if the other had
// left it zeros; the other launches the finish alone, over zeros and what comes, or nothing where the model adds the parts; and a
// prompt chunk launches nothing there.
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/blocks/recorder.h"

namespace {
using namespace mqb::blocks;
using Trace = std::vector<std::string>;

struct Notes final : Recorder {
  Trace seen;
  void run(const Binding& b, const ArgList&) override { seen.push_back(b.entry); }
  void copy(void*, const void*, size_t) override { seen.push_back("copy"); }
  void fill(void*, uint32_t word, size_t) override { seen.push_back(word ? "empty box" : "zeros"); }
  void signal(ze_event_handle_t) override { seen.push_back("signal"); }
  void wait(ze_event_handle_t) override { seen.push_back("wait"); }
};

struct Form final : ExpertFormat {
  Bytes bytes(const ExpertWidths&) const override { return {4, 4}; }
  Binding bind(ExpertPart part, const ExpertStep&) const override {
    return {.entry = part == ExpertPart::Route ? "route" : part == ExpertPart::Plan ? "plan" : part == ExpertPart::Up ? "up" : part == ExpertPart::Down ? "down" : "finish"};
  }
  void before_up(const ExpertStep&, Recorder& to) const override { to.run({.entry = "before up"}, {}); }
  void before_down(const ExpertStep&, Recorder& to) const override { to.run({.entry = "before down"}, {}); }
};

Trace order(ExpertRows::Order planned, bool cpu, bool between) {
  static const Form form;
  Notes to;
  ExpertStep s;
  s.rows = {.rows = 1, .order = planned, .cpu = cpu};
  s.weights.format = &form;
  if (between) s.between = [&] { to.run({.entry = "between"}, {}); };
  ExpertLayer::step(s, to, [&](const Binding& b, const ArgList& a) { to.run(b, a); });
  return to.seen;
}
// Layer 0 on two cards that leave each other their sums, as card `away` or the one that has it.
Trace whole(bool away, bool crosses) {
  static const Form form;
  Notes to;
  ExpertStep s;
  s.rows = {.rows = 1};
  s.weights.format = &form;
  s.away = away;
  if (crosses) s.sums = ExpertMail{.takes = away};
  s.between = [&] { to.run({.entry = "between"}, {}); };
  ExpertLayer::step(s, to, [&](const Binding& b, const ArgList& a) { to.run(b, a); });
  return to.seen;
}
}  // namespace

int main() {
  using Order = ExpertRows::Order;
  CHECK((order(Order::Each, false, true) == Trace{"route", "between", "before up", "up", "before down", "down"}));
  CHECK((order(Order::Planned, true, true) == Trace{"route", "signal", "between", "before up", "plan", "up", "before down",
                                                    "wait", "down", "finish"}));
  for (const Order o : {Order::Each, Order::Once, Order::Planned})
    for (const bool cpu : {false, true}) {
      Trace with = order(o, cpu, true);
      CHECK_EQ(std::erase(with, "between"), size_t(1));
      CHECK(with == order(o, cpu, false));
    }
  CHECK((whole(false, true) == Trace{"route", "between", "before up", "up", "before down", "down", "empty box", "finish"}));
  CHECK((whole(true, true) == Trace{"between", "zeros", "zeros", "finish"}));
  CHECK((whole(true, false) == Trace{"between"}));
  for (const auto part : {ExpertChunk::Part::Whole, ExpertChunk::Part::First, ExpertChunk::Part::Second}) {
    static const Form form;
    Notes to;
    ExpertChunk c{.part = part, .away = true};
    c.weights.format = &form;
    CHECK_EQ(ExpertLayer::chunk(c, to), part == ExpertChunk::Part::First);
    CHECK(to.seen.empty());
  }
  std::printf("expert_layer_test: a model's launches between the hand-off and the products OK\n");
  return 0;
}
