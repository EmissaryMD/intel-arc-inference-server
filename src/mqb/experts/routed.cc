#include "mqb/experts/routed.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "l0/cmdlist.h"
#include "mqb/experts/addresses.h"

namespace mqb::experts {

blocks::ExpertMail mail(const model::CardSeat::Landing& box, fiber::tp::Wait wait, uint32_t rank, size_t at) {
  return {.out = static_cast<std::byte*>(box.out[0]) + at, .in = static_cast<std::byte*>(box.in[0]) + at, .state = box.state,
          .spins = fiber::tp::spin_rounds(wait, box.limit), .rank = rank};
}

void Routed::placed(l0::Context& ctx, const Tier& tier, std::span<const Slots> layers) {
  constexpr uint32_t kStepRows = 64;   // the most a step's list has
  const uint32_t n = of_.drafting(), E = of_.experts;
  if (layers.size() < n || layers.size() > n + 1 || (layers.size() > n && !lies(of_, n, at_.cards).on(at_.rank)))
    throw std::logic_error("routed experts: the layers' blocks are not those this card has");
  std::vector<uint64_t> rows;
  std::vector<size_t> row_of;   // [layer]: where its row begins; none: past the end
  Part apart;
  for (uint32_t l = 0; l < layers.size(); ++l) {
    const Slots& s = layers[l];
    if (here(l) != (s.up != nullptr || s.host != nullptr))
      throw std::logic_error("routed experts: the blocks of layer " + std::to_string(l) + " are not where the layer lies");
    if (!here(l) && !sink_) sink_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, blocks::ExpertStep::mailed(of_.form(l), kStepRows, of_.hidden));
    weights_.push_back({.up = s.up, .down = s.down, .shared_up = s.shared_up, .shared_down = s.shared_down, .format = &of_.form(l),
                        .shared_format = l == n ? of_.draft_shared : nullptr, .up8 = s.up8, .bias = s.bias});
    row_of.push_back(rows.size());
    const bool draft = l == n;
    if (!of_.settings || (draft && !of_.form(l).by_table())) continue;
    const blocks::ExpertFormat::Bytes one = here(l) ? expert_bytes(of_, l, at_.cards) : blocks::ExpertFormat::Bytes{};
    const Blocks b{.gate_up = s.up, .down = s.down, .host = s.host, .gate_up_bytes = one.up, .down_bytes = one.down,
                   .inter = here(l) ? widths(l).inter : 0};
    if (draft) add_layer(apart, rows, whole(1, E), 0, b);
    else add_layer(part_, rows, tier, l, b);
  }
  if (rows.empty()) return;
  table_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, rows.size() * 8);
  l0::CmdList::immediate(ctx).copy(table_->ptr(), rows.data(), rows.size() * 8);
  for (uint32_t l = 0; l < weights_.size(); ++l)
    if (row_of[l] < rows.size()) weights_[l].table = table_->as<uint64_t>() + row_of[l];
  part_.shape = {.experts = E, .per_row = of_.chosen, .hidden = of_.hidden, .route_words = blocks::ExpertStep::kRouteWords,
                 .slots = widths(0).slots()};   // a shared expert's sums lie behind the routed ones'
  part_.table = table_->ptr();
}

std::unique_ptr<Experts> Routed::loans(l0::Context& ctx, std::function<void(const std::vector<uint64_t>&)> changed) const {
  return table_ ? std::make_unique<Experts>(ctx, part_, *of_.settings, std::move(changed)) : nullptr;
}

blocks::ExpertStep Routed::step(uint32_t layer, uint32_t rows, bool several, const Host* host, const model::CardSeat::Landing* sums,
                                const model::CardSeat::Landing* inner) const {
  blocks::ExpertStep s;
  s.widths = widths(layer);
  s.weights = weights_.at(layer);
  const blocks::ExpertFormat& form = *s.weights.format;
  s.rows = {.rows = rows, .order = form.order(rows, several, s.weights), .several = several, .table = s.weights.table != nullptr,
            .cpu = host && layer != drafting() && host->has(at_.rank, rows, layer)};
  if (s.rows.cpu) s.cpu = host->channel(at_.rank, rows, layer);
  s.away = !here(layer);
  if (sums && at_.cards > 1 && layer != drafting()) {
    s.sums = mail(*sums, form.wait(), at_.rank);
    s.sums->takes = s.away || s.widths.split;
    if (s.away) s.sums->out = sink_->ptr();
  }
  if (s.widths.split && inner) s.inner = mail(*inner, fiber::tp::Wait::Rotation, at_.rank);
  return s;
}

void Routed::route(uint32_t layer, uint32_t rows, const void* logits, void* routes, blocks::Recorder& to) const {
  const blocks::ExpertWeights& w = weights_.at(layer);
  blocks::ArgList a = blocks::args(logits);
  if (w.bias) a.ptr(w.bias);
  to.run(w.format->route(widths(layer), rows), a.ptr(routes));
}

blocks::ExpertChunk Routed::chunk(uint32_t layer, uint32_t rows, blocks::ExpertChunk::Part part) const {
  blocks::ExpertChunk c;
  c.part = part;
  c.rows = rows;
  c.laid_from = of_.laid_from;
  c.widths = widths(layer);
  c.weights = weights_.at(layer);
  const blocks::ExpertFormat& form = *c.weights.format;
  c.int8 = of_.int8 && form.int8_rows(c.weights);
  c.away = !here(layer);
  c.shape = form.shape(c.widths);
  c.sort = form.sort(c.widths);
  c.listed = c.shape.listed(rows);
  c.layer = layer;
  return c;
}

std::vector<std::unique_ptr<Host>> hosts(std::span<l0::Context* const> ctx, std::span<const Routed* const> cards, HostMode mode, uint32_t routes) {
  std::vector<std::unique_ptr<Host>> out;
  std::vector<const Part*> parts;
  for (const Routed* c : cards) parts.push_back(&c->part());
  if (mode == HostMode::Gpu || !std::ranges::any_of(parts, &Part::in_host)) return out;
  const Facts& of = cards[0]->facts();
  std::vector<const cpu::Expert*> experts;   // [layer]
  for (uint32_t l = 0; l < of.drafting(); ++l)
    if (!experts.emplace_back(of.form(l).on_cpu(cards[0]->widths(l)))) return out;
  const std::vector<l0::Context*> all(ctx.begin(), ctx.end());
  for (uint32_t r = 0; r < routes; ++r) out.push_back(std::make_unique<Host>(all, parts, experts, mode, r ? out[0].get() : nullptr));
  return out;
}

}  // namespace mqb::experts
