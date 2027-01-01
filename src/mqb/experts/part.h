#pragma once
// The routed experts of a model as this component reads them: how many there are and how many a row takes, and on one
// card each layer's blocks and its mirror in host memory. A model fills it once its weights lie where they stay.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "mqb/experts/mirror.h"

namespace mqb::experts {

struct Shape {
  uint32_t experts = 0;   // a layer's
  uint32_t per_row = 0;   // what a row is routed to
  uint32_t hidden = 0;    // a row's width
  // How the lists hand rows to the host: the u32 words of a row's route, its experts first, and the fp32 rows of sums
  // a row gets back, its experts' first.
  uint32_t route_words = 32, slots = 0;
};

struct Layer {
  Mirror host;                     // its experts in host memory
  size_t gate_up = 0, down = 0;    // the bytes of an expert's two blocks; none: the layer's experts lie on another card
  uint32_t inter = 0;              // ... its inner width there
};

// One card's layers in order. `table`: where the lists read an expert's address, u64 [layer][2][experts] in card memory:
// the gate||up blocks', then the down blocks'.
struct Part {
  Shape shape;
  std::vector<Layer> layers;
  size_t ahead = 0;   // Tier::ahead
  void* table = nullptr;
  bool in_host() const {
    for (const Layer& l : layers)
      if (l.host.base) return true;
    return false;
  }
};

// Whether an expert's address in `rows`, a table of the part's, lies in host memory: then a step hands off or reads over the
// link, and a prompt has experts to copy ahead. Which experts have their home there does not tell it: a table points at the
// copies in lent card memory (lend.h) while they are there.
inline bool reads_host(const Part& part, std::span<const uint64_t> rows) {
  const size_t n = size_t(2) * part.shape.experts;
  for (size_t l = 0; l < part.layers.size(); ++l) {
    const Mirror& host = part.layers[l].host;
    const uint64_t from = reinterpret_cast<uint64_t>(host.base);
    if (host.base && std::ranges::any_of(rows.subspan(l * n, n), [&](uint64_t at) { return at - from < host.bytes; })) return true;
  }
  return false;
}

}  // namespace mqb::experts
