#pragma once
// The host memory that holds a request's state as it was at a snapshot point of a prompt call, while later rows of the call
// write over the state on the cards: every point has an image, also one a walk ends at, as a later step writes the state. This
// says which image a point has. Which bytes of a state go there, and behind which layer, is the model's. A model whose images
// lie on the card, or whose saves read the rows where they are, has none of these.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/units.h"

namespace mqb::prefill {

class StateImages {
 public:
  // What is true of a model's images.
  struct Facts {
    size_t bytes = 0;      // a request's state
    uint32_t images = 1;   // the points of a walk at most (Room::images): a set
    uint32_t sets = 1;     // with two, a walk writes one while the last walk's points are still being saved out of the other
    bool apart = false;    // every image is a memory of its own, made for the first call with so many points; else a set is
    size_t most() const { return size_t(sets) * images * bytes; }
  };
  // Made when a call first needs it. The cards of a copy that write their parts of a state into one image share it.
  using Memory = std::vector<std::unique_ptr<l0::Mem>>;

  struct Point {
    uint32_t part = 0, request = 0, pos = 0;   // the plan's part that ends there
    uint32_t image = 0;                        // among the images of every set
  };

  // `memory` outlives this.
  StateImages(l0::Context& ctx, const Facts& facts, Memory& memory) : ctx_(ctx), facts_(facts), memory_(memory) {
    memory_.resize(facts.apart ? size_t(facts.sets) * facts.images : facts.sets);
  }

  size_t most() const { return facts_.most(); }   // the bytes of every image

  // The units' own calls (units.h): the call's points have their images; the call is over; it did not happen, and the next one's
  // points have the images this one's had, on every card alike.
  void begin(const Plan& plan) {
    before_ = set_;
    parts_ = plan.parts.data();
    points_.clear();
    uint32_t taken = 0;   // of the walk's set
    for (const Chunk& chunk : plan.chunks) {
      if (chunk.index == 0 && std::exchange(taken, 0) != 0) set_ = (set_ + 1) % facts_.sets;
      for (const Part& p : chunk.parts) {
        if (!p.snap) continue;
        if (taken == facts_.images) throw std::logic_error(std::format("a walk with more than {} snapshot points", facts_.images));
        const uint32_t image = set_ * facts_.images + taken++;
        if (std::unique_ptr<l0::Mem>& m = memory_[facts_.apart ? image : set_]; !m)
          m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, (facts_.apart ? 1 : facts_.images) * facts_.bytes);
        points_.push_back({uint32_t(&p - parts_), p.request, p.pos + p.rows, image});
      }
    }
    if (taken) set_ = (set_ + 1) % facts_.sets;
  }
  void end() { before_.reset(); }
  void dropped() {
    if (before_) set_ = *std::exchange(before_, std::nullopt);
    points_.clear();
  }

  // The last call's points in the order of its parts, and those that end parts of a chunk of it.
  std::span<const Point> points() const { return points_; }
  std::span<const Point> points(const Chunk& chunk) const {
    const uint32_t first = uint32_t(chunk.parts.data() - parts_), end = first + uint32_t(chunk.parts.size());
    return {std::ranges::lower_bound(points_, first, {}, &Point::part), std::ranges::lower_bound(points_, end, {}, &Point::part)};
  }
  uint8_t* at(const Point& p) const {
    return facts_.apart ? memory_[p.image]->as<uint8_t>()
                        : memory_[p.image / facts_.images]->as<uint8_t>() + size_t(p.image % facts_.images) * facts_.bytes;
  }
  // The image of `request`'s state at `pos`; null: the last call has no point there.
  uint8_t* of(uint32_t request, uint32_t pos) const {
    const auto p = std::ranges::find_if(points_, [&](const Point& x) { return x.request == request && x.pos == pos; });
    return p == points_.end() ? nullptr : at(*p);
  }
  // PromptUnits::image: one span over the chunk's images. A save that reads what lies between two that are apart is waited for
  // too.
  PromptUnits::Image image(const Chunk& chunk) const {
    uint8_t *from = nullptr, *to = nullptr;
    for (const Point& p : points(chunk)) {
      uint8_t* const im = at(p);
      from = from ? std::min(from, im) : im;
      to = std::max(to, im + facts_.bytes);
    }
    return {from, size_t(to - from)};
  }

 private:
  l0::Context& ctx_;
  const Facts facts_;
  Memory& memory_;
  const Part* parts_ = nullptr;   // the call's
  std::vector<Point> points_;
  uint32_t set_ = 0;                 // the one the next points take
  std::optional<uint32_t> before_;   // ... before the call that runs
};

// Of a model whose state is saved whole behind each snapshot point: the points of a walk, and as many images again that a save may
// still read.
inline constexpr uint32_t kImages = 4;
inline StateImages::Facts state_images(size_t state_bytes) { return {.bytes = state_bytes, .images = kImages, .sets = 2}; }

}  // namespace mqb::prefill
