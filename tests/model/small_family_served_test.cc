// The small test family served: requests through the scheduler (mqb/scheduler/mqb_scheduler.h), MQBAndermatt's rounds, the block
// drafter behind SpeculationEngine, XMXCaesar and the conductor (mqb/serve/mqb_served.h), on one card, two and four, one copy
// and two, for 1, 2, 8 and 16 requests at once. Every request writes the ids the model writes for its text alone
// (SmallText), whatever ran beside it:
//   - prompts of many lengths, their answers with and without drafts, one after the other and all together
//   - a stop string, an EOS, a length of 0 and of 1, a client that hangs up in its prompt and in its answer
//   - ids the server writes itself, in the answer and before its first id
//   - a next turn from the prefix cache, the same prompt again, a prompt that shares another's start, one that goes on behind
//     a page stored by a chat that ended there, --prefix-split-last
//   - a turn restored from host memory beside answers: a short restore is waited for, a long one is not
//   - the store's memory gone for as long as many answers take: no step waits for it, what it could not take is left out
//   - a request that samples: the same ids alone and beside others, with drafts and without; over many of them each id
//     comes as often as its whole row gives it
//   - a failed call: the requests it took are computed again, and what they sent stands
//   - a pool too small for every answer: the newest pauses and goes on, in its answer or in its prompt
//   - requests on both sides of a position from which the family's rows have another form, in one step
//   - the start's calls (MqbServed::warm) before all of it: the copy behind them is a fresh one
//   - of three prompts read in one call beside four answers, one makes the call fail, before it touches a request or
//     half way: it alone ends with an error
//   - a prompt with an id outside the vocabulary or an image at its end is refused, and changes nothing
//   - a callback that throws ends its own request; a full queue takes no more; requests sent together spread over the
//     copies; where no answer's rows are taken up again, the next turn starts at the prompt's end
//   - files of several requests at once: rows made by a tower stand in each prompt's own places
// No card, no model.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_kernels.h"
#include "model/small_family/small_media.h"
#include "model/small_family/small_served.h"
#include "mqb/media_tower/engine.h"
#include "mqb/mnemosyne/host_pieces.h"
#include "mqb/mnemosyne/standing_memory.h"
#include "mqb/speculation/spec_accept.h"

namespace {
using namespace small::served;

static_assert(small::kPromptRows == 32 && small::kBlock == 16);

// A request's drafts and those it kept, added to both sums.
uint32_t count(const Finish& fin, uint32_t& drafted, uint32_t& kept) {   // the steps that verified a tree
  uint32_t trees = 0;
  for (const mqb::scheduler::DraftCounts& d : fin.drafts) {
    trees += d.trees;
    drafted += d.drafts;
    kept += d.kept;
    CHECK(d.steps <= fin.steps && d.kept <= d.drafts && d.trees <= d.steps);
    CHECK_EQ(std::accumulate(d.depths.begin(), d.depths.end(), 0u), d.steps);
  }
  return trees;
}

// Twice as many requests as there are places, of many lengths, the second half arriving beside the first. How many
// steps verified a tree.
uint32_t together(Server& s, uint32_t requests) {
  std::vector<std::pair<std::shared_ptr<Asked>, std::vector<uint32_t>>> all;
  const uint32_t n = 2 * requests;
  const auto length = [](uint32_t i) { return 24 + 5 * (i % 4); };
  for (uint32_t i = 0; i < n; ++i) {
    std::vector<uint32_t> p = prompt_of(1 + (37 * i) % 150, i);
    if (i % 3 == 2)   // text it copies from itself
      for (uint32_t k = 0; k < 40; ++k) p.push_back(p[k % p.size()]);
    all.emplace_back(s.ask(p, length(i)), p);
    if (i + 1 == requests) s.run([&] { return all[0].first->out.size() > 4; });
  }
  s.run();
  uint32_t drafted = 0, kept = 0, trees = 0;
  for (uint32_t i = 0; i < n; ++i) {
    s.right(*all[i].first, all[i].second, length(i));
    trees += count(all[i].first->fin, drafted, kept);
  }
  if (s.form.drafts) CHECK(kept > 0 && kept <= drafted);
  CHECK_EQ(s.sched->kv_usage(), 0.0);
  return trees;
}

void ends(Server& s) {
  const std::vector<uint32_t> p = prompt_of(30, 3), q = prompt_of(41, 4), long_one = prompt_of(170, 5);
  const std::vector<uint32_t> text = s.alone(p, 40);
  // a stop string: the text ends with the id that completes it, wherever the step's drafts reached
  const auto stopped = s.ask(p, 40, [&](SchedRequest& r, Asked& a) {
    r.on_token = [&a, last = text[17], n = 0u](uint32_t id) mutable {
      a.out.push_back(id);
      return ++n < 18 || id != last;
    };
  });
  // an EOS is not passed on; the ids below min_tokens may hold one
  const uint32_t eos_at = uint32_t(std::ranges::find(text, Server::kEos) - text.begin());
  const auto eos = s.ask(p, 40, [](SchedRequest& r, Asked&) { r.ignore_eos = false; });
  const auto none = s.ask(q, 0), one = s.ask(q, 1);
  const auto gone_early = s.ask(long_one, 20), gone_late = s.ask(q, 60);
  s.run([&] { return gone_late->out.size() > 9; });
  s.sched->cancel(gone_late->job);
  s.sched->cancel(gone_early->job);
  s.run();
  Server::same(stopped->out, {text.begin(), text.begin() + 18}, "a stop string");
  CHECK_EQ(int(stopped->fin.reason), int(Finish::Stop));
  if (eos_at < 40) {
    Server::same(eos->out, {text.begin(), text.begin() + eos_at}, "an EOS");
    CHECK_EQ(int(eos->fin.reason), int(Finish::Stop));
  } else {
    CHECK(eos->out == text);
  }
  CHECK(none->out.empty() && none->fin.reason == Finish::Length);
  s.right(*one, q, 1);
  CHECK_EQ(int(gone_late->fin.reason), int(Finish::Cancelled));
  const std::vector<uint32_t> cut = s.alone(q, uint32_t(gone_late->out.size()));
  Server::same(gone_late->out, cut, "cancelled");
  CHECK(gone_early->fin.reason == Finish::Cancelled || gone_early->out == s.alone(long_one, 20));
  // the stopped text's place holds exactly that text: its next turn goes on from there
  std::vector<uint32_t> next = p;
  next.insert(next.end(), stopped->out.begin(), stopped->out.end());
  next.insert(next.end(), {7, 8, 9});
  const auto turn = s.ask(next, 20);
  s.run();
  s.right(*turn, next, 20);
  if (s.store) CHECK(turn->fin.cached_tokens + 1 >= p.size() + stopped->out.size());
}

// Ids the server writes: behind the tenth id, and before the first one.
void forced(Server& s) {
  const std::vector<uint32_t> p = prompt_of(33, 8), given{5, 6, 7, 8, 9};
  const auto with = [&](uint32_t behind) {
    return s.ask(p, 30, [&, behind](SchedRequest& r, Asked& a) {
      r.force_due = [&a, behind] { return a.forced == 0 && a.out.size() == behind; };
      r.take_forced = [&a, given](uint32_t room) {
        ++a.forced;
        CHECK(room >= given.size());
        for (const uint32_t id : given) a.fed.push_back(id);
        return given;
      };
    });
  };
  const auto late = with(10), first = with(0), beside = s.ask(prompt_of(50, 9), 30);
  s.run();
  for (const auto& [a, behind] : {std::pair{late, 10u}, {first, 0u}}) {
    std::vector<uint32_t> text = p, want = s.alone(p, behind);
    want.insert(want.end(), given.begin(), given.end());
    text.insert(text.end(), want.begin(), want.end());
    const std::vector<uint32_t> rest = s.alone(text, 30 - uint32_t(want.size()));
    want.insert(want.end(), rest.begin(), rest.end());
    Server::same(a->out, want, "ids of the server's");
    CHECK_EQ(a->forced, 1u);
    CHECK(a->fed == std::vector<uint32_t>(want.begin(), want.end() - 1));
  }
  s.right(*beside, prompt_of(50, 9), 30);
}

void cached(Server& s) {
  // a page and a part of one: the store holds whole pages, and what stands behind them at a prompt's end
  std::vector<uint32_t> p = prompt_of(mqb::mnemosyne::kKvPage + 90, 11);
  const auto first = s.ask(p, 20);
  s.run();
  s.right(*first, p, 20);
  // the same prompt again starts from the store or its place; so does the next turn, and a prompt that shares its start
  const auto again = s.ask(p, 20);
  s.run();
  s.right(*again, p, 20);
  CHECK(again->fin.cached_tokens > 0);
  std::vector<uint32_t> turn = p;
  turn.insert(turn.end(), first->out.begin(), first->out.end());
  turn.insert(turn.end(), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  std::vector<uint32_t> part(p.begin(), p.begin() + mqb::mnemosyne::kKvPage + 20);
  for (uint32_t i = 0; i < 30; ++i) part.push_back(i);
  const auto a = s.ask(turn, 20), b = s.ask(part, 20), c = s.ask(p, 20);
  s.run();
  s.right(*a, turn, 20);
  s.right(*b, part, 20);
  s.right(*c, p, 20);
  CHECK(a->fin.cached_tokens > p.size() && c->fin.cached_tokens > p.size() / 2);
  CHECK_EQ(b->fin.cached_tokens, mqb::mnemosyne::kKvPage);
  // A chat ends where a stored page ends, and another goes on with the same ids; once no card holds either, a third comes from
  // the store to a point behind that page. The rows that need the next id are its own there too (the family's kernels look).
  std::vector<uint32_t> further = prompt_of(mqb::mnemosyne::kKvPage + 90, 13);
  s.ask({further.begin(), further.begin() + mqb::mnemosyne::kKvPage}, 1);
  s.run();
  s.ask(further, 1);
  s.run();
  for (uint32_t i = 0; i < s.places->slots(); ++i) s.ask(prompt_of(40, 100 + i), 2);
  s.run();
  further.insert(further.end(), {3, 1, 2});
  const auto third = s.ask(further, 20);
  s.run();
  s.right(*third, further, 20);
  CHECK(third->fin.cached_tokens > mqb::mnemosyne::kKvPage);
  // --prefix-split-last: the prompt's last id goes in with the first step
  const std::vector<uint32_t> split = prompt_of(77, 12);
  for (uint32_t i = 0; i < 2; ++i) {
    const auto d = s.ask(split, 20, [](SchedRequest& r, Asked&) { r.split_last = true; });
    s.run();
    s.right(*d, split, 20);
    CHECK(i == 0 || d->fin.cached_tokens == split.size() - 1);
  }
}

void sampled(Server& s) {
  const std::vector<uint32_t> p = prompt_of(45, 20);
  const auto ask = [&](uint64_t seed) {
    return s.ask(p, 40, [&](SchedRequest& r, Asked&) {
      r.sampling.greedy = false;
      r.sampling.temperature = 0.8f;
      r.sampling.top_k = seed % 2 ? 2 : 20;
      r.sampling.seed = seed;
      r.sampling.has_seed = true;
    });
  };
  const auto one = ask(1), two = ask(2);
  s.run();
  std::vector<std::shared_ptr<Asked>> beside;
  for (uint32_t i = 0; i < 3; ++i) beside.push_back(s.ask(prompt_of(60 + i, 21 + i), 30));
  const auto one_again = ask(1), two_again = ask(2);
  s.run();
  CHECK_EQ(one->out.size(), size_t(40));
  Server::same(one_again->out, one->out, "sampled beside others");
  Server::same(two_again->out, two->out, "sampled beside others");
  for (uint32_t i = 0; i < 3; ++i) s.right(*beside[i], prompt_of(60 + i, 21 + i), 30);
}

// Requests that sample beside one that does not, their drafts right, wrong and in part: an id's rank in its row, as
// mqb::speculation::filter_probs gives it over the whole row of the history, comes as often as its probability says. `plain`
// drafts nothing: the same seeds write the same texts there.
void distributed(Server& s, Server& plain) {
  constexpr uint32_t kEach = 48, kIds = 64, kRanks = 6;
  const auto with = [](float t, uint32_t top_k, float top_p, float min_p) {   // the small model's logits reach 2^24
    server::Sampling x;
    x.greedy = false, x.has_seed = true;
    x.temperature = t * 0x1p22f, x.top_k = top_k, x.top_p = top_p, x.min_p = min_p;
    return x;
  };
  const std::array forms{with(0.6f, 20, 0.95f, 0), with(1.0f, 20, 1.0f, 0.05f), with(1.3f, 3, 1.0f, 0), with(0.8f, 0, 0.9f, 0)};
  struct One {
    uint32_t form;
    std::vector<uint32_t> prompt;
    std::shared_ptr<Asked> drafted, bare;
  };
  std::vector<One> all;
  for (uint32_t i = 0; i < kEach * forms.size(); ++i) all.push_back({i % uint32_t(forms.size()), prompt_of(9 + i % 50, 100 + i), {}, {}});
  for (Server* const at : {&s, &plain}) {
    for (size_t from = 0; from < all.size(); from += 32) {   // the queue takes 64
      const auto greedy = at->ask(prompt_of(40, 90), kIds);
      for (size_t i = from; i < std::min(from + 32, all.size()); ++i)
        (at == &s ? all[i].drafted : all[i].bare) = at->ask(all[i].prompt, kIds, [&](SchedRequest& r, Asked&) {
          r.sampling = forms[all[i].form];
          r.sampling.seed = 1000 + i;
        });
      at->run();
      at->right(*greedy, prompt_of(40, 90), kIds);
    }
  }
  uint32_t drafted = 0, kept = 0;
  for (uint32_t f = 0; f < forms.size(); ++f) {
    std::array<double, kRanks + 1> seen{}, due{}, spread{};   // by rank; the last: all behind them
    for (const One& o : all) {
      if (o.form != f) continue;
      Server::same(o.drafted->out, o.bare->out, "sampled with drafts and without");
      count(o.drafted->fin, drafted, kept);
      small::Walk text(small::width_of(s.form.kv));
      small::Hidden h;
      for (const uint32_t id : o.prompt) h = text.next(id);
      for (const uint32_t& id : o.drafted->out) {
        std::array<float, small::kVocab> row;
        for (uint32_t v = 0; v < small::kVocab; ++v) row[v] = small::logit(h.x, h.s, v);
        const mqb::speculation::FilteredProbs p = mqb::speculation::filter_probs(row.data(), small::kVocab, forms[f]);
        if (p.prob(id) <= 0) {
          uint32_t above = 0;
          for (uint32_t v = 0; v < small::kVocab; ++v) above += row[v] > row[id];
          std::printf("sampled, form %u: id %u of a text is %u, the %u. best of its row, which its filter leaves out (%zu ids in it), behind %zu ids of a prompt, %u from the cache\n",
                      f, uint32_t(&id - o.drafted->out.data()), id, above + 1, p.ids.size(), o.prompt.size(), o.drafted->fin.cached_tokens);
          std::exit(1);
        }
        std::array<double, kRanks + 1> bin{};
        for (size_t k = 0; k < p.ids.size(); ++k) {
          bin[std::min<size_t>(k, kRanks)] += p.probs[k] / p.mass;
          seen[std::min<size_t>(k, kRanks)] += p.ids[k] == id;
        }
        for (uint32_t k = 0; k <= kRanks; ++k) due[k] += bin[k], spread[k] += bin[k] * (1 - bin[k]);
        h = text.next(id);
      }
    }
    double worst = 0;
    for (uint32_t k = 0; k <= kRanks; ++k)
      if (spread[k] > 5) worst = std::max(worst, std::abs(seen[k] - due[k]) / std::sqrt(spread[k]));
    std::printf("sampled, form %u: ranks 0, 1, 2 came %.0f, %.0f, %.0f times where %.0f, %.0f, %.0f are due; the furthest rank "
                "%.1f deviations off\n", f, seen[0], seen[1], seen[2], due[0], due[1], due[2], worst);
    CHECK(spread[0] > 100 && worst < 4);
  }
  CHECK(kept > 0 && kept < drafted);
}

// A call fails while every place writes: the requests it took go on where they stood.
void failed(Server& s, uint32_t cards, uint32_t requests) {
  std::vector<std::pair<std::shared_ptr<Asked>, std::vector<uint32_t>>> all;
  for (uint32_t i = 0; i < requests; ++i) {
    const std::vector<uint32_t> p = prompt_of(20 + 9 * i, 40 + i);
    all.emplace_back(s.ask(p, 40), p);
  }
  s.run([&] {
    return std::ranges::all_of(all, [](const auto& a) { return a.first->out.size() > 6; });
  });
  if (cards > 1) small::lose_send(1);
  else s.served[0]->copy().conductor().lose(0);   // one card has no crossing to lose
  s.run();
  CHECK_EQ(small::sends_to_lose(), 0u);
  for (const auto& [a, p] : all) s.right(*a, p, 40);
}

// A reader that throws ends its request with what it said, and nobody else's.
void thrown(Server& s) {
  const std::vector<uint32_t> p = prompt_of(60, 61), q = prompt_of(33, 62), r = prompt_of(18, 63);
  const auto bad = s.ask(p, 30, [](SchedRequest& x, Asked& a) {
    x.on_token = [&a](uint32_t id) {
      if (a.out.size() == 2) throw std::runtime_error("the reader broke");
      a.out.push_back(id);
      return true;
    };
  });
  const auto beside = s.ask(q, 30);
  s.run();
  CHECK_EQ(int(bad->fin.reason), int(Finish::Error));
  CHECK(bad->fin.error.find("the reader broke") != std::string::npos);
  CHECK(bad->done == 1 && bad->out.size() == 2);
  s.right(*beside, q, 30);
  const auto last = s.ask(r, 12, [](SchedRequest& x, Asked&) {
    x.on_done = [done = x.on_done](const Finish& f) {
      done(f);
      throw std::runtime_error("the end's reader broke");
    };
  });
  const auto next = s.ask(p, 12);
  s.run();
  s.right(*last, r, 12);
  s.right(*next, p, 12);
}

// Four requests write and three prompts are read in one call, which fails for one of them: that one ends with what the
// call said, and the six others write what they write alone. The call names it (its ids are no prompt's), or fails
// without a word whose fault it is, before it touches a request or half way.
enum class Fails { Named, Before, HalfWay };
void spoiled(std::span<l0::Context* const> all, uint32_t cards, Fails how) {
  Server s(all, cards, 8, {});
  constexpr uint32_t kBad = small::kVocab - 2;   // prompt_of gives it to nobody
  std::vector<std::pair<std::shared_ptr<Asked>, std::vector<uint32_t>>> good;
  for (uint32_t i = 0; i < 4; ++i) {
    const std::vector<uint32_t> p = prompt_of(20 + 9 * i, 80 + i);
    good.emplace_back(s.ask(p, 60), p);
  }
  s.run([&] {
    return std::ranges::all_of(good, [](const auto& a) { return a.first->out.size() > 4; });
  });
  if (how != Fails::Named) small::spoil_prompts(kBad, how == Fails::HalfWay);
  auto image = std::make_shared<mqb::media_tower::Placed>();
  std::shared_ptr<Asked> bad;
  for (uint32_t i = 0; i < 3; ++i) {
    std::vector<uint32_t> p = prompt_of(6 + i, 90 + i);
    if (i == 1) {
      if (how != Fails::Named) p[3] = kBad;
      bad = s.ask(p, 12, [&](SchedRequest& r, Asked&) { r.media = image; });
    } else {
      good.emplace_back(s.ask(p, 12), p);
    }
  }
  // behind the check of the prompts that come in: an image at its end
  if (how == Fails::Named)
    image->files.push_back({.at = 4, .rows = {.bf16 = std::make_shared<const std::vector<uint16_t>>(3 * Server::kHidden)}});
  s.run();
  // the call of the three, then the prompt at fault in one of its own
  if (how != Fails::Named) CHECK(std::ranges::equal(small::spoiled(), std::array{3u, 1u}));
  small::spoil_prompts(small::kVocab, false);
  for (const auto& [a, p] : good) s.right(*a, p, a->fin.prompt_tokens < 10 ? 12 : 60);
  CHECK(bad->done == 1 && bad->out.empty());
  CHECK_EQ(int(bad->fin.reason), int(Finish::Error));
  CHECK_EQ(int(bad->fin.fault), int(how == Fails::Named ? Finish::Request : Finish::Server));
  const char* const says[] = {"ends inside an image", "is refused", "breaks half way"};
  CHECK(bad->fin.error.find(says[size_t(how)]) != std::string::npos);
  std::printf("small_family_served_test: a prompt call that %s, %u card%s OK\n", says[size_t(how)], cards,
              cards == 1 ? "" : "s");
}

// A prompt no model reads (an id outside the vocabulary, an image at its end) is refused as it comes, and by the prompt
// pass itself before it touches the request; everybody else goes on.
void refused(Server& s) {
  const std::vector<uint32_t> p = prompt_of(50, 64);
  const auto beside = s.ask(p, 20);
  std::vector<uint32_t> odd = p;
  odd[30] = small::kVocab;
  auto image = std::make_shared<mqb::media_tower::Placed>();
  image->files.push_back({44, {.bf16 = std::make_shared<const std::vector<uint16_t>>(6 * Server::kHidden)}});
  const size_t waiting = s.sched->waiting();
  for (const bool id : {true, false}) {
    SchedRequest r;
    r.prompt = id ? odd : p;
    if (!id) r.media = image;
    r.max_tokens = 4;
    r.on_token = [](uint32_t) {
      CHECK(false);
      return false;
    };
    r.on_done = [](const Finish&) { CHECK(false); };
    std::string why;
    try {
      (void)s.sched->submit(std::move(r));
    } catch (const std::invalid_argument& e) {
      why = e.what();
    }
    CHECK(why.find(id ? "at position 30 is outside the vocabulary" : "ends inside an image") != std::string::npos);
    CHECK_EQ(s.sched->waiting(), waiting);
  }
  s.run();
  s.right(*beside, p, 20);
  mqb::serve::MqbServed& copy = *s.served[0];
  s.sched.reset();   // its places are the test's now
  copy.reset_to_load();
  const mqb::prefill::Run run{.request = 0, .ids = odd, .last = true};
  bool threw = false;
  try {
    (void)copy.copy().prompt().read({.runs = {&run, 1}});
  } catch (const mqb::prefill::Refused&) {
    threw = true;
  }
  CHECK(threw && copy.pos(0) == 0 && copy.pages_held(0) == 0 && !copy.state_lost(0));
}

// So many as run at once and wait are taken, the next one is not until there is room.
void full_queue(std::span<l0::Context* const> all) {
  Server s(all, 1, 2, {.copies_of_it = 2, .queue = 3});
  std::vector<std::shared_ptr<Asked>> in;
  const std::vector<uint32_t> p = prompt_of(25, 71);
  for (; !s.sched->full(); in.push_back(s.ask(p, 10))) CHECK(in.size() < 100);
  CHECK_EQ(in.size(), size_t(2 * (2 + 3)));
  SchedRequest more;
  more.prompt = p;
  more.on_token = [](uint32_t) { return true; };
  more.on_done = [](const Finish&) { CHECK(false); };
  CHECK(s.sched->submit(std::move(more)) == nullptr);
  s.run();
  for (const auto& a : in) s.right(*a, p, 10);
  CHECK(!s.sched->full());
}

// Requests sent together share the copies evenly.
void spread(std::span<l0::Context* const> all) {
  for (const uint32_t n : {2u, 4u, 6u}) {
    Server s(all, 1, 4, {.copies_of_it = 2});
    std::vector<std::shared_ptr<Asked>> in;
    for (uint32_t i = 0; i < n; ++i) in.push_back(s.ask(prompt_of(40 + i, 80 + i), 12));
    s.run();
    uint32_t first = 0;
    for (uint32_t i = 0; i < n; ++i) {
      s.right(*in[i], prompt_of(40 + i, 80 + i), 12);
      first += in[i]->fin.slot < 4;
    }
    CHECK_EQ(first, n / 2);
  }
}

// What an answer has written is shown before a prompt is read beside it, not behind its call.
void shown_before(std::span<l0::Context* const> all, uint32_t cards) {
  Server s(all, cards, 4, {.drafts = false, .cache = false});
  size_t shown = 0, had = 0, seen = 0;
  const std::vector<uint32_t> p = prompt_of(40, 110), q = prompt_of(900, 111);
  const auto a = s.ask(p, 60, [&](SchedRequest& r, Asked& of) { r.on_ready = [&] { ++of.ready, shown = of.out.size(); }; });
  s.run([&] { return a->out.size() >= 10; });
  const auto b = s.ask(q, 4, [&](SchedRequest& r, Asked& of) {
    r.on_token = [&](uint32_t id) {
      if (of.out.empty()) had = a->out.size(), seen = shown;
      of.out.push_back(id);
      return true;
    };
  });
  s.run();
  CHECK(had >= 10);
  CHECK_EQ(seen, had);
  s.right(*a, p, 60);
  s.right(*b, q, 4);
}

// A short prompt that comes while long ones are read starts before them, on each copy.
void overtakes(std::span<l0::Context* const> all) {
  constexpr uint32_t kLong = 5 * mqb::mnemosyne::kKvPage;
  Server s(all, 1, 4, {.cache = false, .copies_of_it = 2, .pages = 40, .length = 6 * mqb::mnemosyne::kKvPage});
  std::vector<std::shared_ptr<Asked>> longs, shorts;
  for (uint32_t i = 0; i < 6; ++i) longs.push_back(s.ask(prompt_of(kLong + i, 90 + i), 6));
  for (uint32_t i = 0; i < 3; ++i) s.sched->tick();
  for (uint32_t i = 0; i < 2; ++i) shorts.push_back(s.ask(prompt_of(50 + i, 100 + i), 6));
  s.run([&] { return !shorts[0]->out.empty() && !shorts[1]->out.empty(); });
  CHECK(std::ranges::count_if(longs, [](const auto& a) { return !a->out.empty(); }) <= 2);
  s.run();
  for (uint32_t i = 0; i < 6; ++i) s.right(*longs[i], prompt_of(kLong + i, 90 + i), 6);
  for (uint32_t i = 0; i < 2; ++i) s.right(*shorts[i], prompt_of(50 + i, 100 + i), 6);
  CHECK((shorts[0]->fin.slot < 4) != (shorts[1]->fin.slot < 4));
}

// The start's calls run the split chunks' kernels on every card, its one row runs on each of them, and both leave the copy
// as it was loaded: no page, no position, nothing in the prefix cache.
void warmed(std::span<l0::Context* const> all) {
  for (const uint32_t cards : {1u, 2u, 4u})
    for (const uint32_t requests : {1u, 4u}) {
      Server cold(all, cards, requests, {.warm = false}), s(all, cards, requests, {.warm = false});
      ze_null::clear();
      s.served[0]->warm();
      for (uint32_t c = 0; c < cards; ++c)
        CHECK_EQ(ze_null::stream(c).find("small_prompt_join") != std::string::npos, cards > 1);
      ze_null::clear();
      s.served[0]->settle_memory();
      for (uint32_t c = 0; c < cards; ++c) CHECK(!ze_null::stream(c).empty());   // every card launches
      const auto now = s.served[0]->pages(), fresh = cold.served[0]->pages();
      CHECK(now.now == fresh.now && now.free == fresh.free && now.borrowed == fresh.borrowed);
      for (uint32_t q = 0; q < requests; ++q) {
        CHECK(s.served[0]->pos(q) == 0 && s.served[0]->pages_held(q) == 0 && !s.served[0]->state_lost(q));
      }
      CHECK_EQ(s.store->cache().bytes_used(), size_t(0));
      const std::vector<uint32_t> p = prompt_of(70, 95);
      const auto a = s.ask(p, 20), b = cold.ask(p, 20);
      s.run(), cold.run();
      s.right(*a, p, 20);
      CHECK(a->out == b->out && a->fin.cached_tokens == 0);
    }
}

// Files of several requests at once, through mqb::media_tower::Engine and mqb::media_tower::place to the model's prompt pass: each request
// writes what the model writes behind the ids its files' rows stand for, wherever the prompt is cut. The next turn finds
// its files' rows in the prefix cache; with another file in the same place it computes them again. `line`: an id between
// every five rows of a file, which the model reads as text. The first prompt's length, 185 or 204 ids, puts the store's point in
// front of its end on a cut of the small model's (every 16 rows), so its next turn has one to start from.
void files(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, uint32_t line) {
  Server s(all, cards, requests, {});
  const small::SmallUnits units{{.columns = line ? 5u : 0u, .line = line}};
  const mqb::media_tower::Engine::Seat seat{.units = &units, .card = all[cards - 1], .number = cards - 1};
  mqb::media_tower::Engine engine({&seat, 1});
  struct Prompt {
    mqb::media_tower::Placed placed;
    std::vector<uint32_t> reads;   // the ids the model computes with
  };
  // text, a file, text, a file, text
  const auto prompt = [&](uint32_t seed, const std::array<std::string, 2>& texts) {
    std::vector<uint32_t> ids = prompt_of(60 + 7 * seed, seed), reads = ids;
    std::vector<mqb::media_tower::Rows> rows;
    for (const std::string& text : texts) {
      const mqb::media_tower::File file = small::file_of(text);
      rows.push_back(engine.encode(file, engine.probe(file), [] { return false; }));
      const std::vector<uint32_t> rows_ids = small::tower_ids(text), behind = prompt_of(40, seed + 100);
      std::vector<uint32_t> stands;
      for (size_t i = 0; i < rows_ids.size(); ++i) {
        if (line && i != 0 && i % 5 == 0) stands.push_back(line);
        stands.push_back(rows_ids[i]);
      }
      ids.push_back(small::kFilePad), ids.insert(ids.end(), behind.begin(), behind.end());
      reads.insert(reads.end(), stands.begin(), stands.end()), reads.insert(reads.end(), behind.begin(), behind.end());
    }
    return Prompt{mqb::media_tower::place(ids, rows, engine.layouts()), reads};
  };
  const auto ask = [&](const Prompt& p, uint32_t n) {
    CHECK_EQ(p.placed.ids.size(), p.reads.size());
    return s.ask(p.placed.ids, n, [&](SchedRequest& r, Asked&) {
      r.keys = p.placed.keys;
      r.media = std::make_shared<const mqb::media_tower::Placed>(p.placed);
    });
  };
  const auto text = [](uint32_t seed, uint32_t rows) {
    std::string t;
    for (uint32_t i = 0; i < 8 * rows - 3; ++i) t += char('a' + (i * 7 + seed * (i / 8 + 3)) % 26);
    return t;
  };
  std::vector<Prompt> prompts;
  std::vector<std::shared_ptr<Asked>> asked;
  for (uint32_t r = 0; r < requests + 1; ++r) {
    prompts.push_back(prompt(r, {text(r, 40), text(r + 50, line ? 5 * (3 + r % 4) : 5 + r)}));
    asked.push_back(ask(prompts.back(), 24));
  }
  const std::vector<uint32_t> plain = prompt_of(150, 77);   // text alone on a place that held files
  const auto without = s.ask(plain, 24);
  s.run();
  for (uint32_t r = 0; r < asked.size(); ++r) s.right(*asked[r], prompts[r].reads, 24);
  s.right(*without, plain, 24);

  const auto again = ask(prompts[0], 24);
  s.run();
  s.right(*again, prompts[0].reads, 24);
  const auto second = [](const Prompt& p) {   // where the second file starts
    return std::ranges::find_if(p.placed.files, [&](const auto& f) { return f.rows.digest != p.placed.files[0].rows.digest; })->at;
  };
  CHECK(again->fin.cached_tokens > second(prompts[0]));
  const Prompt other = prompt(0, {text(0, 40), text(51, line ? 15 : 5)});   // the second file is another one
  const auto apart = ask(other, 24);
  s.run();
  s.right(*apart, other.reads, 24);
  CHECK(apart->fin.cached_tokens < second(other));
  std::printf("files%s: %u cards, %u requests, the next turn starts at %u, with another second file at %u\n",
              line ? " in lines" : "", cards, requests, again->fin.cached_tokens, apart->fin.cached_tokens);
}

// The store of a server whose restores end at the `asks`-th time somebody asks.
struct Late final : mqb::mnemosyne::PrefixSlots {
  using PrefixSlots::PrefixSlots;
  uint32_t asks = 0, asked = 0;
  uint32_t begin(uint32_t slot, const std::vector<uint32_t>& prompt, bool whole, bool beside) override {
    asked = 0;
    return PrefixSlots::begin(slot, prompt, whole, beside);
  }
  bool filling(uint32_t slot, bool wait) override { return (!wait && ++asked < asks) || PrefixSlots::filling(slot, wait); }
};

// A chat that left its place comes back while the other places write. Its restore is a short one: no round of theirs lies
// between its grant and its first id. It is a long one: they write on beside it.
void restored_beside(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests) {
  Server s(all, cards, requests, {.drafts = false, .copies = false, .cache = false});
  s.sched.reset();
  auto store = std::make_unique<Late>(*s.places, size_t(64) << 20, s.heap);
  Late& late = *store;
  s.store = std::move(store);
  mqb::scheduler::SchedulerOptions o;
  o.queue_depth = s.form.queue;
  s.sched = std::make_unique<mqb::scheduler::MQBScheduler>(*s.places, o, s.store.get());
  const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  std::vector<std::shared_ptr<Asked>> answers;
  std::vector<double> at;   // when the first answer's ids came
  for (uint32_t r = 0; r + 1 < requests; ++r)
    answers.push_back(s.ask(prompt_of(30 + r, 40 + r), 2000, [&, r](SchedRequest& q, Asked& a) {
      if (r != 0) return;
      q.on_token = [&](uint32_t id) {
        at.push_back(now());
        a.out.push_back(id);
        return true;
      };
    }));
  s.run([&] { return std::ranges::all_of(answers, [](const auto& a) { return a->out.size() > 2; }); });
  const std::vector<uint32_t> p = prompt_of(mqb::mnemosyne::kKvPage + 90, 60), other = prompt_of(60, 61);
  const auto first = s.ask(p, 20);
  s.run([&] { return first->done != 0; });
  std::vector<uint32_t> turn = p;
  turn.insert(turn.end(), first->out.begin(), first->out.end());
  turn.insert(turn.end(), {1, 2, 3, 4, 5});
  int rounds[2];
  for (const bool longer : {false, true}) {
    const auto between = s.ask(other, 5);   // it takes the chat's place
    s.run([&] { return between->done != 0; });
    late.asks = longer ? 400 : 3;
    double begun = 0;
    const auto again = s.ask(turn, 5, [&](SchedRequest& r, Asked& a) {
      r.on_token = [&](uint32_t id) {
        if (a.out.empty()) begun = now();
        a.out.push_back(id);
        return true;
      };
    });
    s.run([&] { return again->done != 0; });
    s.right(*again, turn, 5);
    CHECK(again->fin.cached_tokens > mqb::mnemosyne::kKvPage && late.asked >= late.asks);
    rounds[longer] = int(std::ranges::count_if(at, [&](double t) { return t > again->fin.granted && t < begun; }));
  }
  CHECK(std::ranges::all_of(answers, [](const auto& a) { return a->done == 0; }));
  std::printf("a chat back from host memory beside %u answers: %d rounds of theirs before its first id, %d where its restore is "
              "a long one\n", requests - 1, rounds[0], rounds[1]);
  CHECK_EQ(rounds[0], 0);
  CHECK(rounds[1] > 100);
  for (const auto& a : answers) s.sched->cancel(a->job);
  s.run();
}

// --deterministic: the next turn finds the prompt's end, never the rows its answer's steps wrote.
void recomputed(std::span<l0::Context* const> all) {
  Server s(all, 1, 2, {.recompute = true});
  const std::vector<uint32_t> p = prompt_of(mqb::mnemosyne::kKvPage + 90, 90);
  const auto a = s.ask(p, 20);
  s.run();
  std::vector<uint32_t> turn = p;
  turn.insert(turn.end(), a->out.begin(), a->out.end());
  turn.insert(turn.end(), {1, 2, 3, 4, 5});
  const auto b = s.ask(turn, 20);
  s.run();
  s.right(*a, p, 20);
  s.right(*b, turn, 20);
  std::printf("answers computed again: the next turn starts at %u of the prompt's %zu ids\n", b->fin.cached_tokens, p.size());
  CHECK(b->fin.cached_tokens >= mqb::mnemosyne::kKvPage && b->fin.cached_tokens <= p.size());
}

// What the cards' parts put off while the cards work (FamilyCard::idle). A server without a request ends it, a piece a tick;
// one that always has a request ends it beside the rounds. In front of a save, a restore and a reset none of it is done.
// Work that never ends is left alone once the last request is kRestS gone, work that fails at once; the next request brings
// it back, and its answer is right.
void put_off_work(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests) {
  Server s(all, cards, requests, {.cache = false});
  double clock = 1;
  s.sched.reset();
  s.sched = std::make_unique<mqb::scheduler::MQBScheduler>(
      *s.places, mqb::scheduler::SchedulerOptions{.queue_depth = 256, .clock = [&] { return clock; }}, nullptr);
  uint32_t seed = 300;
  const auto answers = [&] {
    const std::vector<uint32_t> p = prompt_of(40, seed++);
    const auto a = s.ask(p, 12);
    s.run();
    s.right(*a, p, 12);
  };
  answers();
  small::puts_off(30);
  for (uint32_t tick = 0; tick < 30; ++tick) {
    CHECK(small::put_off() >= 30 - int64_t(tick));   // no more than a piece a tick
    CHECK(!s.sched->tick());
  }
  CHECK_EQ(small::put_off(), int64_t(0));

  small::puts_off(40);   // prompts one behind the other, two ids each: there is always a request
  std::vector<std::pair<std::vector<uint32_t>, std::shared_ptr<Asked>>> asked;
  const auto next = [&] {
    asked.emplace_back(prompt_of(40, seed++), nullptr);
    asked.back().second = s.ask(asked.back().first, 2);
  };
  next();
  while (small::put_off() != 0) {
    CHECK(asked.size() < 200);
    if (s.sched->waiting() == 0) next();
    CHECK(s.sched->active() + s.sched->waiting() != 0);
    s.sched->tick();
  }
  s.run();
  for (const auto& [p, a] : asked) s.right(*a, p, 2);

  answers();
  small::puts_off(5);
  mqb::serve::ServedCopy& copy = *s.served[0];
  std::vector<uint8_t> image(copy.state_bytes());
  const uint32_t pos = copy.pos(0);
  copy.save_state(0, image.data());
  copy.save_wait();
  copy.load_state(0, image.data(), pos);
  copy.restore_wait(0);
  copy.reset(0);
  CHECK_EQ(small::put_off(), int64_t(5));
  while (s.served[0]->rest()) {
  }
  CHECK_EQ(small::put_off(), int64_t(0));

  small::puts_off(1'000'000'000);
  answers();
  const int64_t beside = small::put_off();
  s.sched->tick();
  CHECK(small::put_off() == beside - 1);
  clock += mqb::scheduler::kRestS + 1;
  for (uint32_t tick = 0; tick < 10; ++tick) CHECK(!s.sched->tick());
  CHECK_EQ(small::put_off(), beside - 1);
  answers();
  CHECK(small::put_off() < beside - 1);

  small::puts_off(-1);
  for (uint32_t tick = 0; tick < 10; ++tick) CHECK(!s.sched->tick());
  small::puts_off(3);
  for (uint32_t tick = 0; tick < 10; ++tick) s.sched->tick();
  CHECK_EQ(small::put_off(), int64_t(3));   // not asked again until a request has run
  answers();
  for (uint32_t tick = 0; tick < 10; ++tick) s.sched->tick();
  CHECK_EQ(small::put_off(), int64_t(0));
  std::printf("small_family_served_test: %u card%s, %u requests: work put off ends without a request and beside %zu prompts OK\n",
              cards, cards == 1 ? "" : "s", requests, asked.size());
}

// Pages for two prompts and an answer's first page each. At the next page the pool grows into the family's own pages
// and gives them back once the requests have ended; where the family lends none, the newest request leaves the cards and
// comes back when the other has ended.
void grown_or_paused(std::span<l0::Context* const> all, uint32_t cards, bool lends, bool room_in_host) {
  small::lends_pages(lends);
  Server s(all, cards, 2, {.pages = 4});
  if (!room_in_host) {
    s.sched.reset();
    s.store = std::make_unique<mqb::mnemosyne::PrefixSlots>(*s.places, 4096, s.heap);
    s.sched = std::make_unique<mqb::scheduler::MQBScheduler>(*s.places, mqb::scheduler::SchedulerOptions{}, s.store.get());
  }
  const uint32_t n = mqb::mnemosyne::kKvPage + 80;
  const std::vector<uint32_t> p = prompt_of(mqb::mnemosyne::kKvPage - 40, 50), q = prompt_of(mqb::mnemosyne::kKvPage - 50, 51);
  const auto a = s.ask(p, n), b = s.ask(q, n);
  uint32_t borrowed = 0;
  s.run([&] {
    borrowed = std::max(borrowed, s.served[0]->pages().borrowed);
    return !lends && s.sched->waiting() != 0 && !b->out.empty();
  });
  CHECK_EQ(borrowed != 0, lends);
  if (!lends) CHECK(a->done == 0 && b->done == 0 && b->out.size() > mqb::mnemosyne::kKvPage / 2);
  s.run();
  s.right(*a, p, n);
  s.right(*b, q, n);
}

// Requests on both sides of the position from which a row has another form, their drafts and trees reaching over it, and one that
// begins there: a step holds both, the cards refuse a run that stands on both sides or a near one behind a far one, and every
// request writes the ids it writes alone.
void near_and_far(std::span<l0::Context* const> all, uint32_t cards) {
  constexpr uint32_t kFar = 300;
  for (const bool trees : {false, true}) {
    Server s(all, cards, 8, {.trees = trees, .far = kFar});
    std::vector<std::vector<uint32_t>> p;
    std::vector<std::shared_ptr<Asked>> a;
    for (const uint32_t n : {500u, 230u, kFar, 180u, kFar - 1, 260u, 700u, 40u}) {
      p.push_back(prompt_of(n, 20 + uint32_t(p.size())));
      a.push_back(s.ask(p.back(), 150));
    }
    s.run();
    for (size_t r = 0; r < p.size(); ++r) s.right(*a[r], p[r], 150);
    const auto one = s.ask(p[1], 150);   // alone it passes the same point
    s.run();
    CHECK(one->out == a[1]->out);
  }
}

// The store of a server that says where each grant's prompt starts and how far the last one was read. `full`: it has no room
// for the rows of a request that pauses.
struct Starts final : mqb::mnemosyne::PrefixSlots {
  using PrefixSlots::PrefixSlots;
  std::vector<uint32_t> at;
  uint32_t read = 0;
  bool full = false;
  uint64_t park(uint32_t slot) override { return full ? 0 : PrefixSlots::park(slot); }
  uint32_t begin(uint32_t slot, const std::vector<uint32_t>& prompt, bool whole, bool beside) override {
    read = 0;
    return at.emplace_back(PrefixSlots::begin(slot, prompt, whole, beside));
  }
  void prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) override {
    read = end;
    PrefixSlots::prefilled(slot, end, last, pass_end);
  }
};

// An answer needs a page of a full pool while the newest request still reads its prompt: that one goes back to the
// queue and reads on where it stood once pages are free. No answer ends or pauses for it, and every request writes the
// ids it writes alone. `tight`: the store has no room for its rows, and little more than its last snapshot takes: it reads
// on from there, though a chat that ends while it waits stores its own.
void newest_reads(std::span<l0::Context* const> all, uint32_t cards, uint32_t answers, bool tight) {
  constexpr uint32_t kPage = mqb::mnemosyne::kKvPage;
  small::lends_pages(false);
  uint32_t back = 0;
  for (const uint32_t left : {24u, 44u, 60u, 80u}) {   // the ids the first answer has to its page's end when it arrives
    Server s(all, cards, answers + 1 + tight, {.drafts = left % 8 == 0, .cache = false, .pages = 2 * answers + 3});
    s.sched.reset();
    auto store = std::make_unique<Starts>(*s.places, size_t(tight ? 100'000 : 64 << 20), s.heap);
    store->full = tight;
    const Starts& seen = *store;
    s.store = std::move(store);
    using mqb::scheduler::MQBScheduler;
    s.sched = std::make_unique<MQBScheduler>(*s.places, mqb::scheduler::SchedulerOptions{}, s.store.get());
    const uint32_t n = kPage + 200;
    std::vector<std::vector<uint32_t>> p;
    std::vector<std::shared_ptr<Asked>> a;
    for (uint32_t r = 0; r < answers; ++r) {
      p.push_back(prompt_of(kPage - 40 - 300 * r, 50 + r));
      a.push_back(s.ask(p.back(), n));
    }
    s.run([&] { return p[0].size() + a[0]->out.size() + left >= 2 * kPage; });
    const std::vector<uint32_t> q = prompt_of(2 * kPage - 100, 70), other = prompt_of(kPage / 2, 80);
    const auto b = s.ask(q, 30);
    std::shared_ptr<Asked> c;
    s.run([&] { return s.sched->active() == answers && s.sched->waiting() == 1 && seen.at.size() == answers + 1; });
    if (b->done == 0 && b->out.empty()) {
      ++back;
      const uint32_t stored = seen.read / kPage * kPage;
      for (const auto& w : a) CHECK_EQ(w->done, 0u);
      CHECK_EQ(s.served[0]->pos(answers), 0u);   // the prompt left, no answer
      if (tight) c = s.ask(other, 5);
      s.run();
      if (tight) CHECK_EQ(seen.at.back(), stored);
      else CHECK_EQ(seen.at.size(), answers + 1);   // its rows came back: it began once
    }
    s.run();
    for (uint32_t r = 0; r < answers; ++r) s.right(*a[r], p[r], n);
    s.right(*b, q, 30);
    if (c) s.right(*c, other, 5);
  }
  std::printf("a full pool, %u card%s, %u answers and a newer prompt%s: it went back to the queue in %u of 4 runs\n",
              cards, cards == 1 ? "" : "s", answers, tight ? ", a store with little room" : "", back);
  CHECK(back != 0);
}

// A pool of two pages that the family's six bring to eight, and a request may reach all of it. One request goes on past
// the start's pages to its cap and ends there by its length; of two that both grow past half the pool one waits for the
// other, and both write their whole answers. With a longer cap than the pool comes to, a request may reach the pool.
void grown_to_the_cap(std::span<l0::Context* const> all, uint32_t cards) {
  constexpr uint32_t kPages = 2 + small::kLends, kCap = kPages * mqb::mnemosyne::kKvPage;
  small::lends_pages(true);
  Server s(all, cards, 2, {.pages = 2, .length = (kPages + 3) * mqb::mnemosyne::kKvPage});
  CHECK_EQ(s.served[0]->max_len(), kCap);
  CHECK_EQ(s.served[0]->pages().now, 2u);
  const std::vector<uint32_t> p = prompt_of(kCap - mqb::mnemosyne::kKvPage - 30, 60);
  const auto alone = s.ask(p, kCap);
  uint32_t most = 0;
  s.run([&] {
    most = std::max(most, s.served[0]->pages().now);
    return false;
  });
  CHECK_EQ(most, kPages);
  CHECK(alone->fin.reason == Finish::Length);
  CHECK(p.size() + alone->out.size() >= kCap - 1 && p.size() + alone->out.size() <= kCap + 1);
  s.right(*alone, p, uint32_t(alone->out.size()));
  CHECK_EQ(s.served[0]->pages().borrowed, 0u);

  const uint32_t n = 3 * mqb::mnemosyne::kKvPage;
  const std::vector<uint32_t> q = prompt_of(2 * mqb::mnemosyne::kKvPage - 40, 61), r = prompt_of(2 * mqb::mnemosyne::kKvPage - 50, 62);
  const auto a = s.ask(q, n), b = s.ask(r, n);
  bool waited = false;
  s.run([&] {
    waited = waited || (s.sched->waiting() != 0 && !a->out.empty() && !b->out.empty());
    return false;
  });
  CHECK(waited);
  s.right(*a, q, n);
  s.right(*b, r, n);
}

mqb::engine::Copy::Prompt whole_rows(uint32_t cards) {   // every card a chunk's rows whole
  mqb::engine::Copy::Prompt prompt;
  prompt.cut.rows = {{0, small::kPromptRows}};
  prompt.cut.multiple = 8, prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
  prompt.cut.runs = small::kPromptRequests;
  prompt.split = [cards](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(cards, rows); };
  prompt.waits = model::Wait::Word;
  return prompt;
}

// The store's memory, which the machine takes away and gives back.
struct StandingPieces final : mqb::mnemosyne::HostPieces {
  static constexpr size_t kBytes = size_t(64) << 20;
  StandingPieces() : HostPieces(4096), memory(kBytes) { add_piece(memory.base, kBytes); }
  StandingMemory memory;
};

// The machine takes the store's memory away and keeps it while answers are written: chats end and others take their places,
// answers grow past their pages in a pool with none to spare, a prompt that restores from there is given up. The thread that
// runs the steps never touches the memory (StandingMemory ends the test where it does), every answer comes to its end, and
// once the memory is back what is in the store is whole: the next turns write what the model writes.
void store_stands(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, model::KvForm kv) {
  constexpr uint32_t kPage = mqb::mnemosyne::kKvPage;
  small::lends_pages(false);
  StandingPieces store;
  uint64_t left = 0;
  uint32_t ended = 0;
  {
    Server s(all, cards, requests, {.kv = kv, .copies = false, .pages = std::max(requests + requests / 2, 5u), .queue = 256,
                                    .ring = {.buffer = 1 << 16, .part = 4096, .hits = 1 << 15, .saves = 1 << 16, .threads = 4}},
             &store);
    const std::vector<uint32_t> kept = prompt_of(kPage + 100, 90);
    const auto before = s.ask(kept, 3);
    s.run();
    for (uint32_t i = 0; i < requests; ++i) s.ask(prompt_of(70 + i, 91 + i), 2);   // its place is another's
    s.run();
    store.memory.take();
    const uint32_t writers = requests / 2;
    std::vector<std::vector<uint32_t>> p;
    std::vector<uint32_t> n;
    std::vector<std::shared_ptr<Asked>> a;
    const auto ask = [&](uint32_t length, uint32_t ids) {
      p.push_back(prompt_of(length, 200 + uint32_t(p.size())));   // no start of a chat in the store
      n.push_back(ids);
      a.push_back(s.ask(p.back(), ids));
    };
    for (uint32_t w = 0; w < writers; ++w) ask(kPage - 30 - w, 300);   // past the end of their page
    for (uint32_t i = 0; i < 3 * requests; ++i) ask(40 + 7 * i, 4);
    s.run([&] { return std::ranges::all_of(a, [](const auto& x) { return x->done != 0; }); });
    for (size_t i = 0; i < a.size(); ++i) s.right(*a[i], p[i], n[i]);
    std::vector<uint32_t> turn = kept;
    turn.insert(turn.end(), before->out.begin(), before->out.end());
    turn.push_back(7);
    const auto stands = s.ask(turn, 5);   // it restores from the memory that is away
    const std::vector<uint32_t> last = prompt_of(50, 80);
    const auto beside = s.ask(last, 60);
    if (requests > 1) {
      std::printf("the store's memory is away: %zu chats have ended, one asks for what lies there\n", a.size());
      std::fflush(stdout);
      s.run([&] { return beside->done != 0; });
      s.right(*beside, last, 60);
      CHECK_EQ(stands->done, 0u);
    } else {
      for (uint32_t i = 0; i < 50; ++i) s.sched->tick();
    }
    CHECK(StandingMemory::out && StandingMemory::stood != 0);
    s.sched->cancel(stands->job);
    s.run([&] { return stands->done != 0; });
    CHECK_EQ(int(stands->fin.reason), int(Finish::Cancelled));
    store.memory.give();
    s.run();
    s.right(*beside, last, 60);
    for (size_t i = 0; i < a.size(); ++i) {   // the next turns, from the store and from the cards
      std::vector<uint32_t> next = p[i];
      next.insert(next.end(), a[i]->out.begin(), a[i]->out.end());
      next.push_back(9);
      const auto b = s.ask(next, 6);
      s.run();
      s.right(*b, next, 6);
    }
    const auto again = s.ask(turn, 5);
    s.run();
    s.right(*again, turn, 5);
    CHECK(again->fin.cached_tokens >= kPage);
    left = s.store->left_out();
    ended = uint32_t(a.size());
  }
  CHECK(requests == 1 || left != 0);
  std::printf("small_family_served_test: %u card%s, %u requests: %u chats ended while the store's memory was away, %u snapshots left "
              "out OK\n", cards, cards == 1 ? "" : "s", requests, ended, uint32_t(left));
}

// Two answers fill a pool of four pages while the store's memory is away: the newer one leaves the cards, and as its rows do not
// arrive it is computed again. The other goes on meanwhile, and both write their whole texts.
void pauses_while_away(std::span<l0::Context* const> all, uint32_t cards, model::KvForm kv) {
  constexpr uint32_t kPage = mqb::mnemosyne::kKvPage;
  small::lends_pages(false);
  StandingPieces store;
  Server s(all, cards, 2, {.kv = kv, .pages = 4, .ring = {.buffer = 1 << 16, .part = 4096, .hits = 1 << 15, .saves = 1 << 16, .threads = 4}},
           &store);
  const uint32_t n = kPage + 80;
  const std::vector<uint32_t> p = prompt_of(kPage - 40, 50), q = prompt_of(kPage - 50, 51);
  store.memory.take();   // before anything is stored: a prompt computed again finds nothing there to wait for
  const auto a = s.ask(p, n), b = s.ask(q, n);
  s.run([&] { return a->out.size() > 5 && b->out.size() > 5; });
  s.run([&] { return s.sched->waiting() != 0; });
  CHECK(a->done == 0 && b->done == 0);
  const size_t then = a->out.size();
  s.run([&] { return a->out.size() > then + 40 || a->done != 0; });
  CHECK(StandingMemory::out);
  s.run();
  s.right(*a, p, n);
  s.right(*b, q, n);
  store.memory.give();
}

// The int8 pass multiplies the kinds of products its settings name, and in the same copy those it is told between two calls: the
// text is the one of just these kinds. A kind that the plug-in has in int8 alone does not change, nor any in the bf16 pass.
void kinds(std::span<l0::Context* const> ctx, uint32_t requests) {
  using model::ProductKind;
  using Kinds = model::Forms<ProductKind>;
  constexpr Kinds kBoth(ProductKind::MixerIn, ProductKind::Experts), kOne(ProductKind::Experts);
  const small::SmallFamily family({.int8_pass = true});
  for (const auto pass : {mqb::prefill::Pass::L0Int8, mqb::prefill::Pass::L0}) {
    const bool int8 = pass == mqb::prefill::Pass::L0Int8;
    const model::CopyAsk ask{.max_len = 80, .requests = requests, .pool_pages = 10 * requests, .kv = model::KvForm::Bf16, .pass = pass};
    mqb::engine::Copy copy(ctx, family, {}, ask, whole_rows(uint32_t(ctx.size())), {});
    const auto reads = [&](Kinds of) {
      std::vector<uint32_t> first;
      for (const uint32_t length : {5u, 24u, 41u}) {   // up to two chunks
        std::vector<std::vector<uint32_t>> text(requests);
        std::vector<mqb::prefill::Run> runs;
        for (uint32_t q = 0; q < requests; ++q) {
          for (uint32_t i = 0; i < length + q; ++i) text[q].push_back((i * 7 + q * 5 + length) % small::kVocab);
          copy.conductor().reset(q);
          runs.push_back({.request = q, .ids = text[q], .last = true});
        }
        CHECK(!copy.read({.runs = runs}).lost);
        for (uint32_t q = 0; q < requests; ++q) {
          first.push_back(copy.prompt().head(q));
          CHECK_EQ(first.back(), small::SmallText(model::KvForm::Bf16, length + q, of).best(text[q])[0]);
        }
      }
      return first;
    };
    const auto refused = [&](Kinds of) {
      std::string why;
      try {
        copy.int8_kinds(of);
      } catch (const std::invalid_argument& e) {
        why = e.what();
      }
      return why;
    };
    if (!int8) {
      reads({});
      CHECK(refused(kOne).contains("only [] can change"));
      continue;
    }
    const std::vector<uint32_t> both = reads(kBoth);
    copy.int8_kinds(kOne);
    CHECK(reads(kOne) != both);
    CHECK(refused({}).contains("asked for []: only [\"mixer_in\"] can change"));
    reads(kOne);
    copy.int8_kinds(kBoth);
    CHECK(reads(kBoth) == both);
  }
}

// A copy whose last card multiplies a product in int8 that the model does not name for the pass does not start.
void one_form(std::span<l0::Context* const> ctx) {
  const small::SmallFamily family({.int8_by_room = true});
  const model::CopyAsk ask{.max_len = 80, .requests = 1, .pool_pages = 10, .kv = model::KvForm::Bf16};
  std::string why;
  try {
    mqb::engine::Copy copy(ctx, family, {}, ask, whole_rows(uint32_t(ctx.size())), {});
  } catch (const std::logic_error& e) {
    why = e.what();
  }
  CHECK(why.contains("card 1 multiplies [\"experts\"] in int8 in the prompt pass, the model names []"));
}
}  // namespace

int main(int argc, char** argv) {   // "store": the parts about the store's memory alone; "idle": about put-off work
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  ze_null::words(true);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  if (argc > 1 && std::string_view(argv[1]) == "idle") {
    for (const uint32_t cards : {1u, 2u, 4u})
      for (const uint32_t requests : {1u, 2u, 8u}) put_off_work(all, cards, requests);
    return 0;
  }
  for (const uint32_t cards : {1u, 2u, 4u})
    for (const uint32_t requests : {1u, 2u, 8u, 16u})
      store_stands(all, cards, requests, (cards == 2) == (requests % 8 == 0) ? model::KvForm::Bf16 : model::KvForm::Int8);
  for (const uint32_t cards : {1u, 2u})
    for (const auto kv : {model::KvForm::Bf16, model::KvForm::Int8}) pauses_while_away(all, cards, kv);
  if (argc > 1 && std::string_view(argv[1]) == "store") return 0;
  one_form(std::span(all).first(2));
  for (const uint32_t cards : {1u, 2u, 4u})
    for (const uint32_t requests : {1u, 3u}) kinds(std::span(all).first(cards), requests);
  small::drafts_wrong_from(UINT32_MAX);
  for (const uint32_t cards : {1u, 2u, 4u}) {
    for (const uint32_t requests : {1u, 2u, 8u, 16u}) {
      const bool odd = requests == 2 || requests == 16;
      Server s(all, cards, requests,
               {.kv = odd ? model::KvForm::Int8 : model::KvForm::Bf16, .defers = odd});
      small::drafts_wrong_from(requests == 8 ? 3 : UINT32_MAX);
      together(s, requests);
      ends(s);
      forced(s);
      cached(s);
      sampled(s);
      failed(s, cards, requests);
      thrown(s);
      refused(s);
      small::drafts_wrong_from(UINT32_MAX);
      std::printf("small_family_served_test: %u card%s, %u requests OK\n", cards, cards == 1 ? "" : "s", requests);
    }
    for (const uint32_t requests : {1u, 16u}) {   // experts whole on a card between cut ones, some of them the CPU's
      if (cards == 1) continue;
      Server s(all, cards, requests, {.defers = requests == 16, .whole_experts = true, .host_experts = true});
      together(s, requests);
      ends(s);
      cached(s);
      std::printf("small_family_served_test: %u cards, %u requests with layers of experts whole on a card OK\n", cards, requests);
    }
    for (const uint32_t requests : {1u, 4u, 16u})
      for (const uint32_t line : {0u, 3u}) files(all, cards, requests, line);
    {   // drafts that miss at their second id, so that a second choice is worth a row; the same without branches
      Server on(all, cards, 1, {}), off(all, cards, 1, {.trees = false}), bare(all, cards, 1, {.tree_kernels = false});
      small::drafts_wrong_from(1);
      const uint32_t trees = together(on, 1);
      CHECK_EQ(together(off, 1), 0u);
      CHECK_EQ(together(bare, 1), 0u);
      small::drafts_wrong_from(UINT32_MAX);
      const auto branches = [](const Server& s) {
        const auto lists = s.served[0]->copy().share(0).lists();
        return std::ranges::contains(lists, model::ListRole::Tree, &model::ListRow::role);
      };
      CHECK(branches(on) && !branches(off) && !branches(bare));
      CHECK(!on.served[0]->trees_missing() && !off.served[0]->trees_missing() && bare.served[0]->trees_missing());
      std::printf("small_family_served_test: %u card%s, %u steps verified a tree, none where drafts do not branch\n", cards,
                  cards == 1 ? "" : "s", trees);
      CHECK(trees > 0);
    }
    for (const uint32_t requests : {2u, 16u}) restored_beside(all, cards, requests);
    Server plain(all, cards, 2, {.drafts = false, .copies = false, .cache = false});
    together(plain, 2);
    ends(plain);
    {
      Server drafts(all, cards, 8, {}), bare(all, cards, 8, {.drafts = false, .copies = false});
      small::drafts_wrong_from(4);
      distributed(drafts, bare);
      small::drafts_wrong_from(UINT32_MAX);
    }
    for (const Fails how : {Fails::Named, Fails::Before, Fails::HalfWay}) spoiled(all, cards, how);
    if (cards * 2 <= all.size()) {
      Server two(all, cards, 2, {.copies_of_it = 2});
      together(two, 4);
      ends(two);
      cached(two);
      std::printf("small_family_served_test: two copies of %u card%s OK\n", cards, cards == 1 ? "" : "s");
    }
  }
  full_queue(all);
  spread(all);
  overtakes(all);
  for (const uint32_t cards : {1u, 2u}) shown_before(all, cards);
  recomputed(all);
  for (const uint32_t cards : {1u, 2u, 4u})
    for (const uint32_t requests : {1u, 2u, 8u}) put_off_work(all, cards, requests);
  warmed(all);
  grown_or_paused(all, 2, true, true);
  grown_or_paused(all, 2, false, true);
  grown_or_paused(all, 1, false, false);
  for (const uint32_t cards : {1u, 2u})
    for (const uint32_t answers : {1u, 2u})
      for (const bool tight : {false, true}) newest_reads(all, cards, answers, tight);
  for (const uint32_t cards : {1u, 2u}) grown_to_the_cap(all, cards);
  for (const uint32_t cards : {1u, 2u, 4u}) near_and_far(all, cards);
  std::printf("small_family_served_test: OK\n");
  return 0;
}
