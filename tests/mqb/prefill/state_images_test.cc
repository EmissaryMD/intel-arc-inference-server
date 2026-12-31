// The host memory of a state's images at the snapshot points of a prompt call (mqb/prefill/state_images.h), over cards that are
// not there (l0/ze_null.h): which image each point has with one set and with two, that the cards of a copy agree on it, what a
// call that did not happen leaves, and which memory is made.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "mqb/prefill/state_images.h"

namespace {
using mqb::prefill::Chunk;
using mqb::prefill::Plan;
using mqb::prefill::StateImages;

constexpr size_t kBytes = 4096;

// A call of walks of chunks of parts, a part of 16 rows each: true where it ends at a snapshot point. Request k has every part k of
// a chunk.
using Walks = std::vector<std::vector<std::vector<bool>>>;
Plan plan_of(const Walks& walks) {
  Plan p;
  size_t parts = 0;
  for (const auto& w : walks)
    for (const auto& c : w) parts += c.size();
  p.parts.reserve(parts);   // the chunks point into it
  std::vector<uint32_t> pos(8);
  for (uint32_t w = 0; w < walks.size(); ++w) {
    p.walks.push_back({uint32_t(p.chunks.size()), uint32_t(walks[w].size())});
    for (uint32_t c = 0; c < walks[w].size(); ++c) {
      const size_t from = p.parts.size();
      for (uint32_t k = 0; k < walks[w][c].size(); ++k) {
        p.parts.push_back({.run = k, .request = k, .pos = pos[k], .rows = 16, .row0 = 16 * k, .snap = walks[w][c][k]});
        pos[k] += 16;
      }
      p.chunks.push_back({.walk = w, .index = c, .of = uint32_t(walks[w].size()), .parts = std::span(p.parts).subspan(from)});
    }
  }
  return p;
}
std::vector<uint32_t> images(const StateImages& s) {
  std::vector<uint32_t> out;
  for (const StateImages::Point& p : s.points()) out.push_back(p.image);
  return out;
}
size_t made(const StateImages::Memory& m) {
  return size_t(std::ranges::count_if(m, [](const auto& x) { return x != nullptr; }));
}

// Two sets, a memory each: a walk with points takes the other one than the last such walk, in the next call too.
void two_sets(l0::Context& a, l0::Context& b) {
  StateImages::Memory memory;   // one for the two cards
  const StateImages::Facts facts{.bytes = kBytes, .images = 4, .sets = 2};
  CHECK_EQ(facts.most(), 8 * kBytes);
  StateImages one(a, facts, memory), other(b, facts, memory);
  const auto call = [&](const Walks& walks, const std::vector<uint32_t>& want) {
    const Plan p = plan_of(walks);
    for (StateImages* s : {&one, &other}) {
      s->begin(p);
      CHECK(images(*s) == want);
      s->end();
    }
  };
  CHECK_EQ(made(memory), size_t(0));
  call({{{false, false}}}, {});
  CHECK_EQ(made(memory), size_t(0));   // no point, no memory
  call({{{true, false}, {true, true}}}, {0, 1, 2});
  CHECK_EQ(made(memory), size_t(1));
  CHECK_EQ(memory[0]->size(), 4 * kBytes);
  call({{{true}}, {{false}}, {{true, true}}, {{true}}}, {4, 0, 1, 4});   // the walk without a point takes no turn
  CHECK_EQ(made(memory), size_t(2));
  call({{{true}}}, {0});

  // each point's own bytes, a chunk's as one span, and a point by its request and position
  const Plan p = plan_of({{{false, true}, {false, false}, {true, true}}});
  one.begin(p);
  CHECK(images(one) == (std::vector<uint32_t>{4, 5, 6}));
  uint8_t* const set = memory[1]->as<uint8_t>();
  CHECK_EQ(one.points(p.chunks[0]).size(), size_t(1));
  CHECK(one.points(p.chunks[1]).empty());
  CHECK_EQ(one.points(p.chunks[2]).size(), size_t(2));
  CHECK(one.image(p.chunks[0]).base == set && one.image(p.chunks[0]).bytes == kBytes);
  CHECK(one.image(p.chunks[1]).base == nullptr && one.image(p.chunks[1]).bytes == 0);
  CHECK(one.image(p.chunks[2]).base == set + kBytes && one.image(p.chunks[2]).bytes == 2 * kBytes);
  CHECK(one.of(1, 16) == set && one.of(0, 48) == set + kBytes && one.of(1, 48) == set + 2 * kBytes);
  CHECK(one.of(0, 16) == nullptr && one.of(2, 16) == nullptr);

  // the call did not happen: on the card that had begun it and on the one that had not, the next one has the same images
  one.dropped();
  other.dropped();
  CHECK(one.points().empty() && one.of(1, 16) == nullptr);
  call({{{true}}}, {4});
  // a call dropped once more behind its end changes nothing
  one.dropped(), other.dropped();
  call({{{true}}}, {0});

  bool threw = false;
  const Plan five = plan_of({{{true, true, true}, {true, true}}});
  try {
    one.begin(five);
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHECK(threw);
  one.dropped(), other.dropped();
  call({{{true}}}, {4});
}

// One set of images that are memories of their own: every walk begins with the first one, and only as many are made as a walk had
// points.
void one_set(l0::Context& a) {
  StateImages::Memory memory;
  StateImages s(a, {.bytes = kBytes, .images = 6, .sets = 1, .apart = true}, memory);
  CHECK_EQ(s.most(), 6 * kBytes);
  const Plan p = plan_of({{{true, false}, {true, true}}, {{true, true}}});
  s.begin(p);
  CHECK(images(s) == (std::vector<uint32_t>{0, 1, 2, 0, 1}));
  CHECK_EQ(made(memory), size_t(3));
  std::set<const uint8_t*> at;
  for (const StateImages::Point& x : s.points(p.chunks[0])) at.insert(s.at(x));
  for (const StateImages::Point& x : s.points(p.chunks[1])) at.insert(s.at(x));
  CHECK_EQ(at.size(), size_t(3));
  for (uint32_t i = 0; i < 3; ++i) CHECK(at.contains(memory[i]->as<uint8_t>()) && memory[i]->size() == kBytes);
  // the span over a chunk's holds both, whichever lies first
  const auto span = s.image(p.chunks[1]);
  const uint8_t* const from = static_cast<const uint8_t*>(span.base);
  for (const StateImages::Point& x : s.points(p.chunks[1])) CHECK(s.at(x) >= from && s.at(x) + kBytes <= from + span.bytes);
  s.end();
  const Plan next = plan_of({{{true}}});
  s.begin(next);
  CHECK(images(s) == (std::vector<uint32_t>{0}));
  CHECK_EQ(made(memory), size_t(3));
  s.end();
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(2);
  l0::Context first(0), second(first, 1);
  two_sets(first, second);
  one_set(first);
  std::printf("state_images_test: one set and two, two cards OK\n");
}
