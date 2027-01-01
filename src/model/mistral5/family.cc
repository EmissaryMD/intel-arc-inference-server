#include "model/mistral5/family.h"

#include <array>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>

#include "model/ask_check.h"
#include "model/mistral5/card.h"
#include "model/mistral5/limits.h"
#include "model/mistral5/media.h"
#include "model/mistral5/taps.h"
#include "mqb/experts/host_room.h"
#include "mqb/loader/cards.h"
#include "mqb/speculation/planned_taps.h"

namespace model::mistral5 {
namespace {
using namespace std::string_view_literals;

constexpr std::array kPasses{mqb::prefill::Pass::L0};
constexpr std::array kOptions{"host-experts"sv};

constexpr Check kFits = fits(kMistral5, "src/model/mistral5/config.jsonc", kLimits);
static_assert(kFits.ok, kFits.error);

// A model of the architecture: its settings and its description.
class Family final : public ModelFamily {
 public:
  Family(const Settings& settings, const Mistral5Desc& d) : d_(d) {
    info_.name = settings.name;
    info_.settings = &settings;
    info_.vocab = info_.vocab_used = d.vocab;
    info_.trained_context = d.trained_max_len;
    info_.requests_a_card = settings.requests_a_card;
    info_.drafters = kDrafters;
    info_.passes = kPasses;
    info_.limits = &kLimits;
    info_.options = kOptions;
    info_.media = true;
  }
  const FamilyInfo& info() const override { return info_; }
  // The release's params.json names no kind of model: its sizes do.
  bool takes(const CheckpointFacts& c) const override {
    uint32_t sublayers = 0;
    for (const Block& b : d_.blocks) sublayers += b.feed == Feed::None ? 1 : 2;
    return c.model_type == "params" && c.hidden == d_.hidden && c.vocab == d_.vocab && c.layers == sublayers;
  }
  CrossingAsk crosses(const CopyAsk& ask, uint32_t cards) const override {
    return Crossings::ask(d_, model::most_rows(mqb::blocks::row_lists(mqb::andermatt::lists_ask(ask, kMistral5, cards))), ask.requests,
                          mqb::speculation::wants_head(ask.drafter));
  }
  FamilyCard::Memory plan(const CheckpointFacts& c, const CopyAsk& ask, uint32_t rank, uint32_t cards) const override {
    check_ask(*this, ask, rank, cards);
    return least(model(c, ask, cards), rank);
  }
  std::shared_ptr<mqb::speculation::Taps> beside(const CheckpointFacts& c, const CopyAsk& ask, uint32_t rank, uint32_t cards,
                                                 mqb::prefill::Room& room) const override {
    const Model m = model(c, ask, cards);
    const Dims s = m.of(rank);
    room = Prompt::room_of(s);
    const auto* const some = &mqb::speculation::kNoMemory;
    return std::make_shared<mqb::speculation::PlannedTaps>(mqb::speculation::PlannedTaps::Facts{
        .rows = {.layers = ask.taps.layers, .slots = uint32_t(ask.taps.layers.size()), .hidden = s.d.hidden},
        .here = !s.tap_layers.empty(), .step_rows = m.step_rows(), .embedding = embedding_of(s.d, some), .head = head_of(s, some, some),
        .max_len = ask.max_len, .requests = ask.requests, .positions = {.row_bytes = s.tap_kept}});
  }
  AtWidth at_width(const CheckpointFacts& c, const CopyAsk& ask, std::span<const size_t> spare) const override {
    const Model m = model(c, ask, uint32_t(spare.size()));
    return mistral5::at_width(m, spare, mqb::experts::host_free(ask.host_free));
  }
  // The pool grows into the expert cache by whole segments, which begin behind a whole number of them.
  PoolGrowth pool_growth(const CopyAsk& ask, uint32_t cards) const override {
    Model m;
    m.cards = cards;
    m.dims = {.d = d_, .at = {0, cards}, .requests = ask.requests, .max_len = ask.max_len, .draft = mqb::speculation::wants_head(ask.drafter),
              .tap_kept = ask.taps.row_bytes / cards};
    const uint32_t step = segment(m).pages, start = mqb::experts::start_pages(ask.pool_pages, step, ask.requests, ask.max_len);
    return start ? PoolGrowth{.start = start, .step = step} : PoolGrowth{};
  }
  std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const override {
    return media_units(ask, *info_.settings->media.image);
  }
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts& c, const CopyAsk& ask,
                                                 std::span<const CardSeat> seats) const override {
    check_ask(*this, ask, 0, uint32_t(ctx.size()));
    return mqb::loader::as_cards<FamilyCard>(shares(ctx, model(c, ask, uint32_t(ctx.size())), seats));
  }

 private:
  Model model(const CheckpointFacts& c, const CopyAsk& ask, uint32_t cards) const {
    auto files = mqb::loader::Checkpoint::open(c.dir);
    if (mistral5_desc(files->config()) != d_)
      throw std::runtime_error(std::string(info_.name) + ": the checkpoint's params.json describes another model");
    return model_of(std::move(files), d_, ask, cards);
  }
  const Mistral5Desc& d_;
  FamilyInfo info_;
};

}  // namespace

std::vector<std::unique_ptr<Card>> shares(std::span<l0::Context* const> ctx, Model m, std::span<const CardSeat> seats, bool load) {
  if (ctx.empty() || ctx.size() != seats.size()) throw std::invalid_argument("mistral5: a context a seat");
  std::vector<size_t> spare;
  for (const CardSeat& s : seats) spare.push_back(s.spare_bytes);
  auto common = std::make_shared<Common>();
  common->settled = settle(m, spare, mqb::experts::host_free(m.host_free));
  common->model = std::move(m);
  const Model& of = common->model;

  auto made = mqb::loader::load_cards(ctx, {.name = std::string(kMistral5.name), .cache = of.weights_cache},
                                      [&](uint32_t r) { return std::make_unique<Card>(*ctx[r], common, seats[r]); }, load);
  const void* const embed = made[0]->share().w.embed.ptr();
  std::vector<const mqb::experts::Routed*> experts;
  for (const auto& c : made) {
    c->loaded(embed);
    experts.push_back(&c->share().experts);
  }
  // one for the copy, whose lists take the rows of any requests; without weights the CPU has nothing to compute
  if (auto host = mqb::experts::hosts(ctx, experts, load ? of.host_experts : mqb::experts::HostMode::Gpu, 1); !host.empty()) {
    common->host = std::move(host[0]);
    for (const auto& c : made) c->with_host();
  }
  return made;
}

const ModelFamily& family() {
  static const Family nano_(kMistral5, nano());
  return nano_;
}

}  // namespace model::mistral5
