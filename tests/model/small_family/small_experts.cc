// The small test family's routed experts (small_experts.h): their kernels in host code, their form and a card's part.
#include "model/small_family/small_experts.h"

#include <algorithm>
#include <utility>

#include "l0/kernel.h"
#include "model/small_family/small_kernels.h"

namespace small {
namespace {
using mqb::blocks::args;
using mqb::blocks::Binding;
using mqb::blocks::ExpertChunk;
using mqb::blocks::ExpertPart;
using mqb::blocks::ExpertRows;
using mqb::blocks::ExpertStep;
using mqb::blocks::ExpertWidths;
using mqb::blocks::Recorder;

constexpr uint32_t kHidden = 2;    // a row is a word, two values of 16 bits
constexpr uint32_t kWords = ExpertStep::kRouteWords, kTile = 4, kItem = 8, kSortRows = 8;
constexpr mqb::blocks::ExpertShape kShape{.experts = kExperts, .per_row = kChosen, .tile = kTile, .item = kItem, .shared = true};
constexpr uint32_t kNoRow = UINT32_MAX;
constexpr uint32_t kTiles = 0, kSharedRow = 1;   // of the sort's header

// A row's experts, and which of them the CPU computes.
struct RowPlan {
  std::array<uint32_t, kChosen> id{}, cpu{};
};
uint64_t address(const ze_null::Launch& l, uint32_t arg) {   // a number that is an allocation's address comes as one
  return l.ptr(arg) ? reinterpret_cast<uint64_t>(l.ptr(arg)) : l.value<uint64_t>(arg);
}
bool has(const ze_null::Launch& l, uint32_t arg) { return l.ptrs.contains(arg) || l.values.contains(arg); }
const uint8_t* entry_of(const uint8_t* table, uint32_t e) {
  return reinterpret_cast<const uint8_t*>(get<uint64_t>(table + size_t(e) * 8));
}
uint32_t word(const uint8_t* p, size_t i) { return get<uint32_t>(p + 4 * i); }

// The first dec[n] of the n distinct experts in host memory, in the order the rows name them, are the CPU's: the rule of
// mqb::experts::Host. `at`: the arguments mlo, msz, dec from there on; 0: the CPU has none.
std::vector<RowPlan> planned(const ze_null::Launch& l, const uint8_t* routes, const uint8_t* table, uint32_t rows, uint32_t at) {
  std::vector<RowPlan> out(rows);
  std::vector<uint32_t> seen, host;
  for (uint32_t r = 0; r < rows; ++r) {
    out[r].id = get<std::array<uint32_t, kChosen>>(routes + size_t(r) * kWords * 4);
    for (const uint32_t e : out[r].id) {
      if (!at || std::ranges::contains(seen, e)) continue;
      seen.push_back(e);
      if (reinterpret_cast<uint64_t>(entry_of(table, e)) - address(l, at) < address(l, at + 1)) host.push_back(e);
    }
  }
  if (at) host.resize(word(l.ptr(at + 2), host.size()));
  for (RowPlan& p : out)
    for (uint32_t k = 0; k < kChosen; ++k) p.cpu[k] = std::ranges::contains(host, p.id[k]);
  return out;
}
std::vector<RowPlan> plan_of(const uint8_t* plan, uint32_t rows) {
  std::vector<RowPlan> out(rows);
  for (uint32_t r = 0; r < rows; ++r) out[r] = get<RowPlan>(plan + r * sizeof(RowPlan));
  return out;
}

// route(rows, the layer's word, route rows, [rows, the CPU's copies of both])
bool route(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < l.groups[1]; ++r) {
    const uint32_t x = word(l.ptr(0), r);
    std::array<uint32_t, kWords> row{};
    std::ranges::copy(chosen_by(x, word(l.ptr(1), 0)), row.begin());
    put(l.ptr(2) + r * sizeof row, row);
    if (!l.ptr(4)) continue;
    put(l.ptr(4) + 4 * r, word(l.ptr(3), r));
    put(l.ptr(5) + r * sizeof row, row);
  }
  return true;
}
// plan(route rows, plan, [table, mlo, msz, dec])
bool plan(const ze_null::Launch& l) {
  const std::vector<RowPlan> p = planned(l, l.ptr(0), l.ptr(2), l.groups[1], has(l, 3) ? 3 : 0);
  for (size_t r = 0; r < p.size(); ++r) put(l.ptr(1) + r * sizeof(RowPlan), p[r]);
  return true;
}
// up(route rows or plan, rows, table, shared, inner rows, [mlo, msz, dec])
bool up(const ze_null::Launch& l, uint32_t inter, bool from_plan) {
  const uint32_t rows = l.groups[1];
  const std::vector<RowPlan> p = from_plan ? plan_of(l.ptr(0), rows) : planned(l, l.ptr(0), l.ptr(2), rows, has(l, 5) ? 5 : 0);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t k = 0; k <= kChosen; ++k) {
      if (k < kChosen && p[r].cpu[k]) continue;
      const uint8_t* const w = k < kChosen ? entry_of(l.ptr(2), p[r].id[k]) : l.ptr(3);
      for (uint32_t i = 0; i < inter; ++i)
        put(l.ptr(4) + 4 * ((size_t(r) * kSlots + k) * inter + i), word(l.ptr(1), r) * word(w, i));
    }
  return true;
}
// down(route rows or plan, inner rows, table, shared, to, [mlo, msz, dec, table], [the CPU's sums]): the sum of each of a
// row's experts, or, by itself, a row's sum added to what stands in `to`
bool down(const ze_null::Launch& l, uint32_t inter, bool from_plan) {
  const uint32_t rows = l.groups[1];
  const std::vector<RowPlan> p = from_plan ? plan_of(l.ptr(0), rows) : planned(l, l.ptr(0), l.ptr(8), rows, has(l, 5) ? 5 : 0);
  const uint8_t* const cpu = l.ptr(from_plan ? 5 : 9);
  for (uint32_t r = 0; r < rows; ++r) {
    uint32_t sum = 0;
    for (uint32_t k = 0; k <= kChosen; ++k) {
      const size_t slot = size_t(r) * kSlots + k;
      uint32_t v = 0;
      if (k < kChosen && p[r].cpu[k]) {
        const auto y = get<std::array<float, kHidden>>(cpu + slot * kHidden * 4);
        v = uint32_t(y[0]) + (uint32_t(y[1]) << 16);
      } else {
        const uint8_t* const w = k < kChosen ? entry_of(l.ptr(2), p[r].id[k]) : l.ptr(3);
        for (uint32_t i = 0; i < inter; ++i) v += word(l.ptr(1), slot * inter + i) ^ word(w, i);
      }
      sum += v;
      if (from_plan) put(l.ptr(4) + 4 * slot, v);
    }
    if (!from_plan) put(l.ptr(4) + 4 * r, word(l.ptr(4), r) + sum);
  }
  return true;
}
// finish(route rows, each expert's sums, to)
bool finish(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < l.groups[1]; ++r) {
    uint32_t sum = word(l.ptr(2), r);
    for (uint32_t k = 0; k < kSlots; ++k) sum += word(l.ptr(1), size_t(r) * kSlots + k);
    put(l.ptr(2) + 4 * r, sum);
  }
  return true;
}

// The finish of two cards that leave each other their sums, in two launches with the same arguments: put(route rows, each
// expert's sums, the other card's box, this one's, ...): the words as cards/mail.h writes them; take(..., to): waits for the other's,
// empties the box, and adds both
uint32_t own_sum(const ze_null::Launch& l, uint32_t r) {
  uint32_t sum = 0;
  for (uint32_t k = 0; k < kSlots; ++k) sum += word(l.ptr(1), size_t(r) * kSlots + k);
  return sum;
}
bool finish_put(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < l.groups[1]; ++r) put(l.ptr(2) + 4 * r, ~own_sum(l, r));
  return true;
}
bool finish_take(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < l.groups[1]; ++r)
    if (word(l.ptr(3), r) == 0) return false;
  for (uint32_t r = 0; r < l.groups[1]; ++r) {
    put(l.ptr(7) + 4 * r, word(l.ptr(7), r) + own_sum(l, r) + ~word(l.ptr(3), r));
    put(l.ptr(3) + 4 * r, 0u);
  }
  return true;
}

// A chunk's sort. hist(route rows, counts, rows): how many rows of each block go to each expert
using Counts = std::array<uint32_t, kExperts>;
bool hist(const ze_null::Launch& l) {
  const uint32_t rows = l.value<uint32_t>(2);
  for (uint32_t b = 0; b * kSortRows < rows; ++b) {
    Counts c{};
    for (uint32_t r = b * kSortRows; r < std::min(rows, (b + 1) * kSortRows); ++r)
      for (uint32_t k = 0; k < kChosen; ++k) ++c.at(word(l.ptr(0), size_t(r) * kWords + k));
    put(l.ptr(1) + b * sizeof c, c);
  }
  return true;
}
// scan(counts, header, tiles, rows, items, rows, tiles, items): each expert's rows in whole tiles, the shared one's behind
// them; the counts become each block's first place
bool scan(const ze_null::Launch& l) {
  const uint32_t rows = l.value<uint32_t>(5), blocks = (rows + kSortRows - 1) / kSortRows, most = l.value<uint32_t>(7);
  std::vector<Counts> c(blocks);
  for (uint32_t b = 0; b < blocks; ++b) c[b] = get<Counts>(l.ptr(0) + b * sizeof(Counts));
  uint32_t at = 0, items = 0;
  const auto takes = [&](uint32_t e, uint32_t n) {
    for (uint32_t i = 0; i < n; i += kItem) {
      if (items == most) throw std::logic_error("small family: more work items than the chunk's shape has");
      put(l.ptr(4) + 16 * size_t(items++), std::array{at + i, std::min(kItem, n - i), e, 0u});
    }
    for (uint32_t t = 0; t * kTile < n; ++t) put(l.ptr(2) + 4 * (at / kTile + t), e);
    for (uint32_t i = n; i % kTile; ++i) put(l.ptr(3) + 4 * (at + i), kNoRow);
    at += (n + kTile - 1) / kTile * kTile;
  };
  for (uint32_t e = 0; e < kExperts; ++e) {
    uint32_t n = 0;
    for (uint32_t b = 0; b < blocks; ++b) n += std::exchange(c[b][e], at + n);
    takes(e, n);
  }
  put(l.ptr(1) + 4 * kSharedRow, at);
  for (uint32_t r = 0; r < rows; ++r) put(l.ptr(3) + 4 * (at + r), r);
  takes(kExperts, rows);
  put(l.ptr(1) + 4 * kTiles, at / kTile);
  if (at / kTile > l.value<uint32_t>(6)) throw std::logic_error("small family: more tiles than the chunk's shape has");
  while (items < most) put(l.ptr(4) + 16 * size_t(items++), std::array<uint32_t, 4>{});
  for (uint32_t b = 0; b < blocks; ++b) put(l.ptr(0) + b * sizeof(Counts), c[b]);
  return true;
}
// scatter(route rows, counts, rows, pairs, rows): every row into its places
bool scatter(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < l.value<uint32_t>(4); ++r)
    for (uint32_t k = 0; k < kChosen; ++k) {
      uint8_t* const next = l.ptr(1) + (r / kSortRows) * sizeof(Counts) + 4 * word(l.ptr(0), size_t(r) * kWords + k);
      const uint32_t place = get<uint32_t>(next);
      put(next, place + 1);
      put(l.ptr(2) + 4 * place, r);
      put(l.ptr(3) + 4 * (size_t(r) * kChosen + k), place);
    }
  return true;
}
// gather(rows, header, sorted rows, gathered)
bool gather(const ze_null::Launch& l) {
  for (uint32_t i = 0; i < word(l.ptr(1), kTiles) * kTile; ++i)
    if (const uint32_t r = word(l.ptr(2), i); r != kNoRow) put(l.ptr(3) + 4 * i, word(l.ptr(0), r));
  return true;
}
// rows_up(items, gathered, table, shared, inner rows); rows_down(items, inner rows, table, shared, outputs)
bool chunk_product(const ze_null::Launch& l, uint32_t inter, bool first) {
  for (uint32_t t = 0; t < l.groups[1]; ++t) {
    const auto [at, n, e, unused] = get<std::array<uint32_t, 4>>(l.ptr(0) + 16 * size_t(t));
    const uint8_t* const w = e < kExperts ? entry_of(l.ptr(2), e) : l.ptr(3);
    for (uint32_t i = at; i < at + n; ++i) {
      uint32_t sum = 0;
      for (uint32_t j = 0; j < inter; ++j) {
        const size_t place = size_t(i) * inter + j;
        if (first) put(l.ptr(4) + 4 * place, word(l.ptr(1), i) * word(w, j));
        else sum += word(l.ptr(1), place) ^ word(w, j);
      }
      if (!first) put(l.ptr(4) + 4 * i, sum);
    }
  }
  return true;
}
// combine(header, pairs, outputs, to): a chunk's rows' sums added to what stands in `to`
bool combine(const ze_null::Launch& l) {
  const uint32_t shared = word(l.ptr(0), kSharedRow);
  for (uint32_t r = 0; r < l.groups[1]; ++r) {
    uint32_t sum = word(l.ptr(3), r) + word(l.ptr(2), shared + l.value<uint32_t>(4) + r);
    for (uint32_t k = 0; k < kChosen; ++k) sum += word(l.ptr(2), word(l.ptr(1), size_t(r) * kChosen + k));
    put(l.ptr(3) + 4 * r, sum);
  }
  return true;
}

// An expert on the CPU, its part of the inner width: the halves of its sum as two values.
template <uint32_t Inter>
void cpu_run(const mqb::experts::cpu::Job* jobs, uint32_t count, mqb::experts::cpu::Pool*, mqb::experts::cpu::Isa) {
  for (const mqb::experts::cpu::Job& j : std::span(jobs, count))
    for (uint32_t r = 0; r < j.n; ++r) {
      const uint32_t x = j.x[r][0] | uint32_t(j.x[r][1]) << 16;
      uint32_t v = 0;
      for (uint32_t i = 0; i < Inter; ++i) v += (x * j.up[i]) ^ j.down[i];
      j.out[r][0] = float(v & 0xffffu), j.out[r][1] = float(v >> 16);
    }
}

// The entries by the card's part of the inner width.
const char* entry(const char* name, uint32_t inter) {
  static std::map<std::string, std::string> names;
  const std::string n = std::string(name) + "_" + std::to_string(inter);
  return names.emplace(n, n).first->second.c_str();
}

class SmallForm final : public mqb::blocks::ExpertFormat {
 public:
  Bytes bytes(const ExpertWidths& w) const override { return {size_t(w.inter) * 4, size_t(w.inter) * 4}; }
  ExpertRows::Order order(uint32_t rows, bool several, const mqb::blocks::ExpertWeights&) const override {
    return rows == 1 ? ExpertRows::Order::Each : rows <= 4 && !several ? ExpertRows::Order::Once : ExpertRows::Order::Planned;
  }
  Binding route(const ExpertWidths&, uint32_t rows) const override { return {.entry = "small_moe_route", .lanes = 16, .y = rows}; }
  mqb::blocks::ExpertShape shape(const ExpertWidths&) const override { return kShape; }
  mqb::blocks::ExpertSort sort(const ExpertWidths&) const override { return {.lanes = 16, .block = kSortRows}; }
  Binding bind(ExpertPart part, const ExpertStep& s) const override {
    if (part == ExpertPart::Route) return route(s.widths, s.rows.rows);
    const bool planned = s.rows.order == ExpertRows::Order::Planned;
    const char* const name = part == ExpertPart::Plan     ? "small_moe_plan"
                             : part == ExpertPart::Finish ? "small_moe_finish"
                             : part == ExpertPart::Up     ? entry(planned ? "small_moe_union_up" : "small_moe_up", s.widths.inter)
                                                          : entry(planned ? "small_moe_union_down" : "small_moe_down", s.widths.inter);
    return {.entry = name, .lanes = 16, .y = s.rows.rows, .host = s.rows.table};
  }
  void rows(const ExpertChunk& c, Recorder& to) const override {
    to.run({.entry = "small_moe_gather", .lanes = 16, .x = c.sorted()}, args(c.in, c.table.header, c.table.rows, c.gathered));
  }
  bool products(const ExpertChunk& c, Recorder& to) const override {
    const mqb::blocks::ExpertWeights& w = c.weights;
    const auto product = [&](const char* name) {
      return Binding{.entry = entry(name, c.widths.inter), .lanes = 16, .y = c.items(), .host = true};
    };
    to.run(product("small_moe_rows_up"), args(c.table.items, c.gathered, w.first(), w.shared_up, c.inner));
    to.run(product("small_moe_rows_down"), args(c.table.items, c.inner, w.second(c.widths), w.shared_down, c.out));
    return false;
  }
  const mqb::experts::cpu::Expert* on_cpu(const ExpertWidths& w) const override {
    static constexpr mqb::experts::cpu::Expert kWhole{kHidden, 4, cpu_run<4>}, kHalf{kHidden, 2, cpu_run<2>},
        kQuarter{kHidden, 1, cpu_run<1>};
    return w.inter == 4 ? &kWhole : w.inter == 2 ? &kHalf : &kQuarter;
  }
};
const SmallForm kForm;

struct IntoList final : Recorder {
  IntoList(l0::Module& m, l0::CmdList& l) : module(m), list(l) {}
  l0::Module& module;
  l0::CmdList& list;
  void run(const Binding& b, const mqb::blocks::ArgList& a) override {
    l0::Kernel k = module.kernel(b.entry);
    mqb::blocks::run_list([&](const std::string&, const char*) -> l0::Kernel& { return k; },
                          [&](l0::Kernel& of, uint32_t x, uint32_t y, uint32_t z) { list.launch(of, x, y, z); }, b, a.all());
  }
  void copy(void* dst, const void* src, size_t bytes) override { list.copy(dst, src, bytes); }
  void fill(void* dst, uint32_t word, size_t bytes) override { list.fill(dst, word, bytes); }
  void signal(ze_event_handle_t e) override { list.barrier_signal(e); }
  void wait(ze_event_handle_t e) override { list.wait_event(e); }
};

constexpr uint32_t kOnHost = kExperts / 2;   // the odd ones
constexpr size_t kLent = 2 * kExpertLayers * 512;   // of a chunk's buffer: two experts a layer, each block on a multiple of 256; the others stay in host memory

// `inter`: the widest layer's part of an expert on the card.
mqb::experts::Tier tier(const mqb::experts::Routed& of, uint32_t inter) {
  mqb::experts::Tier t = mqb::experts::whole(kExpertLayers, kExperts);
  t.source = "the even ones";
  // a chunk's one unit computes every layer, so another one may stand a whole pass apart: a place for each layer
  t.ahead = kExpertLayers * 2 * kOnHost * size_t(inter) * 4;
  t.rank.clear();
  for (uint32_t l = 0; l < kExpertLayers; ++l) {
    t.away.push_back(!of.here(l));
    for (uint32_t e = 0; e < kExperts; ++e) t.vram[l * kExperts + e] = t.away[l] || e % 2 == 0;
    for (const uint32_t odd : {0u, 1u})
      for (uint32_t e = odd; e < kExperts; e += 2) t.rank.push_back(uint16_t(e));
  }
  return t;
}

// A card's experts of a layer, in order: their first blocks, then their second. `at`: its part of the inner width begins there.
void fill(l0::Mem& to, uint32_t layer, uint32_t at, uint32_t inter, uint32_t first, uint32_t step, uint32_t count) {
  std::vector<uint32_t> words;
  for (const auto& of : {up_of, down_of})
    for (uint32_t e = first, n = 0; n < count; e += step, ++n)
      for (uint32_t i = 0; i < inter; ++i) words.push_back(of(layer, e, at + i));
  ze_null::write(to.as<uint8_t>(), words.data(), words.size() * 4);
}

// One reads ahead whatever the rows, the other from a few of them and two chunks on; the copies go in one piece a layer where every card computes the whole chunk.
constexpr mqb::experts::Settings kPrompt{.lend = {{mqb::experts::Memory::Prompt}, 1}, .ahead = 2, .host = {}, .copy_from_rows = 1,
                                         .copy_from_chunks = 1, .pieces_from_rows = UINT32_MAX, .copy_piece_mb = 1},
    kPool{.lend = {{mqb::experts::Memory::Pool}, 1}, .ahead = 2, .host = {}, .copy_from_rows = 6, .copy_from_chunks = 2,
          .pieces_from_rows = UINT32_MAX, .copy_piece_mb = 1};
}  // namespace

mqb::experts::Facts routed_of(bool pool, uint32_t cards, bool whole) {
  mqb::experts::Facts of{.experts = kExperts, .chosen = kChosen, .hidden = kHidden, .inter = kInner, .shared = true,
                         .layers = std::vector<const mqb::blocks::ExpertFormat*>(kExpertLayers, &kForm), .settings = pool ? &kPool : &kPrompt};
  for (uint32_t l = 0, next = 0; whole && l < kExpertLayers; ++l)
    of.whole_on.push_back(l % 3 == 0 ? mqb::experts::Facts::kCut : next++ % cards);
  return of;
}

SmallExperts::SmallExperts(l0::Context& ctx, l0::Module& module, uint32_t cards, uint32_t rank, uint32_t rows,
                           uint32_t prompt_rows, bool pool, bool whole)
    : module_(module),
      routed_(routed_of(pool, cards, whole), {rank, cards}),
      inter_(mqb::experts::widest(routed_.facts(), cards)),
      tier_(tier(routed_, inter_)),
      x_(ctx, l0::MemKind::Device, std::max(rows, prompt_rows) * size_t(4)),
      route_(ctx, l0::MemKind::Device, std::max(rows, prompt_rows) * size_t(kWords) * 4),
      plan_(ctx, l0::MemKind::Device, rows * sizeof(RowPlan)),
      inner_(ctx, l0::MemKind::Device, std::max(rows * kSlots, kShape.tiles(prompt_rows) * kTile) * size_t(inter_) * 4),
      parts_(ctx, l0::MemKind::Device, rows * size_t(kSlots) * kHidden * 4),
      counts_(ctx, l0::MemKind::Device, (prompt_rows + kSortRows - 1) / kSortRows * sizeof(Counts)),
      header_(ctx, l0::MemKind::Device, 16),
      tiles_(ctx, l0::MemKind::Device, kShape.tiles(prompt_rows) * size_t(4)),
      order_(ctx, l0::MemKind::Device, kShape.tiles(prompt_rows) * size_t(kTile) * 4),
      pairs_(ctx, l0::MemKind::Device, prompt_rows * size_t(kChosen) * 4),
      items_(ctx, l0::MemKind::Device, kShape.items(prompt_rows) * size_t(16)),
      gathered_(ctx, l0::MemKind::Device, order_.size()),
      out_(ctx, l0::MemKind::Device, std::max(order_.size(), kLent)) {
  std::vector<mqb::experts::Routed::Slots> slots;
  for (uint32_t l = 0; l < kExpertLayers; ++l) {
    Layer& layer = layers_.emplace_back();
    if (!routed_.here(l)) {
      slots.push_back({});
      continue;
    }
    const mqb::blocks::ExpertWidths w = routed_.widths(l);
    const size_t block = size_t(w.inter) * 4;
    const uint32_t at = w.split ? rank * w.inter : 0, word = word_of(l);
    layer = {.card = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, 2 * kOnHost * block),
             .host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, 2 * kOnHost * block),
             .shared = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, 2 * block),
             .word = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, 4)};
    fill(*layer.card, l, at, w.inter, 0, 2, kOnHost);
    fill(*layer.host, l, at, w.inter, 1, 2, kOnHost);
    fill(*layer.shared, l, at, w.inter, kExperts, 1, 1);
    ze_null::write(layer.word->as<uint8_t>(), &word, 4);
    slots.push_back({.up = layer.card->ptr(), .down = layer.card->as<uint8_t>() + kOnHost * block, .host = layer.host->ptr(),
                     .shared_up = layer.shared->ptr(), .shared_down = layer.shared->as<uint8_t>() + block, .bias = layer.word->ptr()});
  }
  routed_.placed(ctx, tier_, slots);
  if (pool) {
    vm_ = std::make_unique<l0::ZeVm>(ctx);
    const size_t page = vm_->page_size(1);
    pages_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Reserved, page);
    segment_ = std::make_unique<mqb::mnemosyne::ElasticKv>(*vm_, std::vector{mqb::mnemosyne::KvSlice{pages_->as<uint8_t>(), page}}, 0, 1, 1);
  }
  experts_ = routed_.loans(ctx, [this](const std::vector<uint64_t>& rows) {
    if (changed_) changed_(rows);
  });
}

void SmallExperts::lend() { experts_->lend(tier_, {}, {{.ptr = out_.ptr(), .bytes = out_.size()}}, {}, segment_.get()); }

void SmallExperts::pool(bool borrowed) {
  if (!segment_ || borrowed == (segment_->borrowed() != 0)) return;
  if (borrowed) segment_->lend(1, [&](uint32_t j) { experts_->unlend_segment(j); }, [](void*, size_t) {});
  else segment_->take_back(1, [&](uint32_t j) { experts_->lend_segment(j); });
}

const mqb::experts::cpu::Expert& SmallExperts::on_cpu(uint32_t layer) const { return *kForm.on_cpu(routed_.widths(layer)); }

void SmallExperts::step(l0::CmdList& into, uint32_t rows, bool several, const mqb::experts::Host* host, void* sums,
                        std::span<const model::CardSeat::Landing> boxes) {
  IntoList to(module_, into);
  for (uint32_t l = 0; l < kExpertLayers; ++l) {
    ExpertStep s = routed_.step(l, rows, several, host, boxes.empty() ? nullptr : &boxes[l]);
    s.logits = x_.ptr();
    s.room = {.route = route_.ptr(), .plan = plan_.ptr(), .inner = inner_.ptr(), .parts = parts_.ptr()};
    s.in = x_.ptr();
    s.out = sums;
    mqb::blocks::ExpertLayer::step(s, to, [&](Binding last, mqb::blocks::ArgList a) {
      if (s.rows.order == ExpertRows::Order::Planned) a.ptr(sums);
      if (!s.sums) return to.run(last, a);
      for (const char* const half : {"small_moe_finish_put", "small_moe_finish_take"}) last.entry = half, to.run(last, a);
    });
  }
}

void SmallExperts::chunk(l0::CmdList& into, std::span<const mqb::prefill::Chunk> chunks,
                         const std::function<void*(const mqb::prefill::Chunk&)>& sums, mqb::prefill::PromptUnits::At& at) {
  uint32_t rows = 0;
  for (const mqb::prefill::Chunk& c : chunks) rows += c.rows;
  IntoList to(module_, into);
  std::optional<mqb::experts::Reader> ahead;   // the first chunk's
  for (const mqb::prefill::Chunk& k : chunks) {
    const std::optional<mqb::experts::View> v = experts_->reads(k);
    if (!v || ahead) continue;
    ahead.emplace(routed_.reader(*v, [&](const std::function<void(ze_command_list_handle_t)>& f) {
      at.beside([&](void* list) { f(static_cast<ze_command_list_handle_t>(list)); });
    }));
    ahead->begin();
    ahead->takes(chunks.size() > 1);
  }
  for (uint32_t l = 0; l < kExpertLayers; ++l) {
    ExpertChunk c = routed_.chunk(l, rows);
    if (!c.away) routed_.route(l, rows, x_.ptr(), route_.ptr(), to);
    c.table = {.counts = counts_.ptr(), .header = header_.ptr(), .tiles = tiles_.ptr(), .rows = order_.ptr(),
               .pairs = pairs_.ptr(), .items = items_.ptr()};
    c.in = x_.ptr();
    c.routes = route_.ptr();
    c.gathered = gathered_.ptr();
    c.inner = inner_.ptr();
    c.out = out_.ptr();
    c.ahead = ahead ? &*ahead : nullptr;
    if (ahead) ahead->feed();
    mqb::blocks::ExpertLayer::chunk(c, to);
    uint32_t row = 0;
    for (const mqb::prefill::Chunk& k : chunks) {
      if (!c.away)
        to.run({.entry = "small_moe_combine", .lanes = 16, .y = k.rows},
               args(header_.ptr(), pairs_.as<uint32_t>() + size_t(row) * kChosen, out_.ptr(), sums(k)).num(row));
      row += k.rows;
    }
  }
}

void expert_kernels() {
  ze_null::kernel("small_moe_route", route);
  ze_null::kernel("small_moe_plan", plan);
  ze_null::kernel("small_moe_finish", finish);
  ze_null::kernel("small_moe_finish_put", finish_put);
  ze_null::kernel("small_moe_finish_take", finish_take);
  ze_null::kernel("experts_prompt_sort_hist", hist);
  ze_null::kernel("experts_prompt_sort_scan", scan);
  ze_null::kernel("experts_prompt_sort_scatter", scatter);
  ze_null::kernel("small_moe_gather", gather);
  ze_null::kernel("small_moe_combine", combine);
  for (const uint32_t inter : {1u, 2u, 4u})
    for (const bool other : {false, true}) {
      ze_null::kernel(entry(other ? "small_moe_union_up" : "small_moe_up", inter),
                      [=](const ze_null::Launch& l) { return up(l, inter, other); });
      ze_null::kernel(entry(other ? "small_moe_union_down" : "small_moe_down", inter),
                      [=](const ze_null::Launch& l) { return down(l, inter, other); });
      ze_null::kernel(entry(other ? "small_moe_rows_up" : "small_moe_rows_down", inter),
                      [=](const ze_null::Launch& l) { return chunk_product(l, inter, other); });
    }
}

}  // namespace small
