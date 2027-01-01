#include "model/qwen4/load.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <future>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "l0/cmdlist.h"
#include "model/qwen4/checkpoint.h"
#include "model/qwen4/expert_forms.h"
#include "model/qwen4/tensors.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"

namespace model::qwen4 {
namespace {
constexpr size_t kCheckEvery = size_t(1) << 20;   // bytes between two words a block is checked by

// What the engine does not serve of a checkpoint it can read.
void check_served(const Qwen4ExpDesc& d, const LoadAsk& ask, const mqb::loader::QuantConfig& q) {
  const std::string name = q4_model_name(d);
  if (d.forms.any_int3() && q.extra_int3 == 0)
    throw std::runtime_error(name + ": the routed experts are 3-bit in some layers and quantization_config has no int3 experts rule "
                             "and expert_rotation, so their basis is not known");
  if (d.forms.int8() != (q.bits == 8))
    throw std::runtime_error(std::format("{}: quantization_config says bits {} and the tensors are int{}", name, q.bits, d.forms.bits));
  if (q.group_size != 64)
    throw std::runtime_error(std::format("{}: quantization_config.group_size is {}; the engine serves the exports with a scale for "
                                         "64 inputs", name, q.group_size));
  if (d.forms.int8() && !ask.placement.tp)
    throw std::runtime_error(std::format("{}: the int8 (W8A16) export's weights are {:.1f} GB, more than one 32 GB card holds - run "
                                         "it on two cards (--parallel tp) or four (--parallel replica-tp)", name,
                                         (q4_device_weight_bytes(d, Q4Placement::one(d), 0, true, false) + q4_expert_weights(d, 0, 1)) / 1e9));
  if (d.forms.any_int3() && !ask.placement.tp)
    throw std::runtime_error(name + ": int3 routed experts run under --parallel tp only (the int3 export does not fit one 32 GB card "
                             "with every expert resident, and the CPU route computes int4 experts only)");
  if (d.dense() && d.pf_int8)
    throw std::runtime_error(name + ": --prefill-backend l0-int8 is not built for a dense model's MLP; use --prefill-backend l0, or "
                             "omit it");
  if (ask.max_len == 0 || ask.max_len > d.trained_max_len || ask.max_len % mqb::serve::kMaxLenQuantum != 0)
    throw std::runtime_error(std::format("{}: max_len {} is no multiple of {} up to the trained context {}", name, ask.max_len,
                                         mqb::serve::kMaxLenQuantum, d.trained_max_len));
}

// The numbers the n-gram table's hash follows from, as the checkpoint ships them, against the formula.
void check_ple_constants(const Qwen4ExpDesc& d, const mqb::loader::Checkpoint& c) {
  const std::string p = Qwen4ExpDesc::layer_prefix(d.ple_layer) + "ple.ple_embedding.";
  const auto held = [&](const char* name, std::span<const uint64_t> want, const std::string& what) {
    std::vector<uint64_t> have(want.size());
    std::memcpy(have.data(), c.tensor(p + name, "I64", want.size()), want.size_bytes());
    if (!std::ranges::equal(have, want)) throw std::runtime_error(c.dir() + ": " + p + name + " is not " + what);
  };
  const std::vector<uint64_t> sizes = q4_ple_primes(d.ple_base, d.ple_heads, 0);
  held("layer_multipliers", q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed), std::format("the formula's of seed {}", d.ple_seed));
  held("ngram_heads_vocab_sizes", sizes, std::format("the primes after {} (ngram_vocab_size_base)", d.ple_base));
  held("ngram_heads_offsets", q4_ple_offsets(sizes), "the head sizes' running sum");
}

std::unique_ptr<l0::Mem> on_card(l0::Context& ctx, const std::vector<uint64_t>& words) {
  auto m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, words.size() * 8);
  l0::CmdList::immediate(ctx).copy(m->ptr(), words.data(), words.size() * 8);
  return m;
}
// The addresses of the n-gram table's ranges, rows then scales, on `ctx`'s card.
std::unique_ptr<l0::Mem> ranges_on(l0::Context& ctx, const Q4PleTable& t) {
  const size_t heads = t.s.size();
  std::vector<uint64_t> at(2 * heads);
  for (size_t i = 0; i < heads; ++i) {
    at[i] = t.q.empty() ? 0 : reinterpret_cast<uint64_t>(t.q[i]->ptr());
    at[heads + i] = reinterpret_cast<uint64_t>(t.s[i]->ptr());
  }
  return on_card(ctx, at);
}
// Another copy's table in host memory, with addresses on this one's first card.
Q4PleTable shared_table(const Q4PleTable& of, l0::Context& ctx) {
  Q4PleTable t;
  t.q = of.q;
  t.s = of.s;
  t.bytes = of.bytes;
  t.scale = of.scale;
  t.tag_checksum = of.tag_checksum;
  t.page_words = of.page_words;
  t.rows_checked = of.rows_checked;
  t.check_skipped = true;
  t.ptrs = ranges_on(ctx, t);
  return t;
}
std::string table_line(const Q4PleTable& t, bool on_drive) {
  if (t.check_skipped && t.seconds == 0) return "";
  const std::string rows =
      t.check_skipped ? std::format("{} compared by an earlier load of these files", t.rows_checked) : std::format("{} compared", t.rows_checked);
  return std::format("  n-gram    {:.1f} GB of {} in host memory in {:.1f} s (allocated {:.1f} s, read {:.1f} s); rows: {}\n", t.bytes / 1e9,
                     on_drive ? "scales, the rows on the drive," : "rows and scales", t.seconds, t.alloc_seconds, t.copy_seconds, rows);
}

// Where an expert's words are checked: each block's first word, one every 1 MiB, its last.
std::vector<uint32_t> words_of(size_t block) {
  std::vector<uint32_t> at;
  for (size_t off = 0; off + 8 < block; off += kCheckEvery) at.push_back(uint32_t(off));
  at.push_back(uint32_t(block - 8));
  return at;
}

// Where the blocks of a card's experts lie. `one`: the model on `cards` cards.
void place_experts(l0::Context& ctx, Q4DevicePart& p, const Qwen4ExpDesc& one, uint32_t cards, const mqb::experts::Tier& tier) {
  std::vector<mqb::experts::Routed::Slots> layers;
  p.experts = {routed_of(one, cards), {p.device, cards}};
  const auto add = [&](const Q4Layer& L, const Qwen4ExpDesc& of) {
    if (!p.experts.here(uint32_t(layers.size()))) return layers.push_back({});
    layers.push_back({.up = L.gate_up.ptr(), .down = L.down.ptr(), .host = L.mirror.ptr(), .shared_up = L.shared.ptr(),
                      .shared_down = static_cast<const uint8_t*>(L.shared.ptr()) + q4_shared_gate_up_bytes(of)});
  };
  const Qwen4ExpDesc card = q4_card(one, p.device, cards);
  for (uint32_t l = 0; l < p.layers.size(); ++l) add(p.layers[l], p.experts.widths(l).split ? card : one);
  if (p.mtp) add(*p.mtp, q4_mtp_desc(one));
  p.experts.placed(ctx, tier, layers);
}
}  // namespace

Q4LoadedModel load(std::span<l0::Context* const> cards, const std::string& dir, const LoadAsk& ask, const Q4LoadedModel* share) {
  const auto checkpoint = mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(dir));
  const Qwen4ExpDesc& d = ask.desc;
  const uint32_t n = uint32_t(cards.size());
  validate(ask.placement, d);
  if (n != ask.placement.devices) throw std::invalid_argument(std::format("{} cards for a placement on {}", n, ask.placement.devices));
  check_served(d, ask, check_config(checkpoint->config()));
  Q4LoadedModel m;
  m.desc = d;
  m.placement = ask.placement;
  m.pf_rows = ask.prompt_rows;
  m.tier = ask.tier.layers ? ask.tier : mqb::experts::whole(d.layers, d.experts);
  if (n > 1) m.tier1 = ask.tier1.layers ? ask.tier1 : mqb::experts::whole(d.layers, d.experts);

  // the n-gram table: its memory first, its rows read beside the weights
  std::optional<Q4PleHost> files;
  if (d.has_ple()) {
    check_ple_constants(d, *checkpoint);
    if (share) {
      m.ple = shared_table(share->ple, *cards[0]);
      m.ple_reader = share->ple_reader;
    } else {
      files.emplace(q4_ple_dir(checkpoint->dir()));
      m.ple = q4_ple_alloc(*cards[0], d, *files, ask.rows_on_drive);
      if (ask.rows_on_drive) {
        if (files->scale() != Q4PleScale::Bf16)
          throw std::runtime_error("--n-gram-location ssd reads the int8 n-gram table with bf16 scales (ple_int8.py's default and "
                                   "the shipped ple-int8/); " + files->dir + " has f32 scales - use --n-gram-location ram");
        std::string line;
        m.ple_reader = q4_ple_open_reader(*files, *q4_settings(d).ngram, &line);
        std::print("{}\n", line);
      }
    }
    if (n > 1) m.ple_ptrs1 = ranges_on(*cards[1], m.ple);
  }

  m.parts.resize(n);
  std::vector<mqb::loader::Table> tables;
  std::vector<mqb::loader::Table*> of;
  tables.reserve(n);
  const uint32_t E = d.experts;
  std::vector<std::array<std::vector<uint32_t>, 2>> words;   // [card x layer][gate||up, down]: the words' places
  std::vector<uint32_t> first;                               // ... and the first one's number among the card's
  for (uint32_t r = 0; r < n; ++r) {
    Q4DevicePart& p = m.parts[r];
    p.device = r;
    p.end = d.layers;
    const mqb::experts::Tier &tier = r ? m.tier1 : m.tier;
    const mqb::experts::Facts facts = routed_of(d, n);
    tables.push_back(table_of(p, d, {.max_len = ask.max_len, .head = ask.head}, mqb::experts::residence(facts, r, n, tier.vram), {r, n}, checkpoint));
    of.push_back(&tables.back());
    if (d.dense()) continue;
    for (uint32_t l = 0; l < d.layers; ++l) {
      const mqb::blocks::ExpertFormat::Bytes one = mqb::experts::expert_bytes(facts, l, n);
      words.push_back({words_of(one.up), words_of(one.down)});
      first.push_back(uint32_t(p.check_idx.size()));
      if (!mqb::experts::lies(facts, l, n).on(r)) continue;
      for (uint32_t i = 0; i < 2 * E; ++i)
        for (const uint32_t at : words.back()[i / E]) p.check_idx.push_back(l * 2 * E + i), p.check_off.push_back(at);
    }
    p.check_words.resize(p.check_idx.size());
  }
  // an expert's words, as its block passes on the way to the card
  const auto item = [&](uint32_t r, const mqb::loader::Fill& f, uint32_t e, std::span<const uint8_t> block) {
    Q4DevicePart& p = m.parts[r];
    const auto* const bytes = reinterpret_cast<const std::byte*>(f.slot);
    const auto* const begin = reinterpret_cast<const std::byte*>(p.layers.data());
    if (bytes < begin || bytes >= begin + p.layers.size() * sizeof(Q4Layer)) return;   // the drafting head's
    const uint32_t l = uint32_t(size_t(bytes - begin) / sizeof(Q4Layer));
    const bool down = f.slot == &p.layers[l].down;
    const auto& at = words[size_t(r) * d.layers + l];
    size_t g = first[size_t(r) * d.layers + l] + (down ? size_t(E) * at[0].size() + size_t(e) * at[1].size() : size_t(e) * at[0].size());
    for (const uint32_t off : at[down]) std::memcpy(&p.check_words[g++], block.data() + off, 8);
  };
  std::future<void> rows;
  if (files) rows = std::async(std::launch::async, [&] { q4_ple_fill(m.ple, *files); });
  mqb::loader::load(of, cards, {.name = q4_model_name(d), .cache = ask.weights_cache, .item = d.dense() ? nullptr : decltype(mqb::loader::Options::item)(item)});
  if (rows.valid()) rows.get();
  if (d.has_ple()) std::print("{}", table_line(m.ple, ask.rows_on_drive));

  for (uint32_t r = 0; r < n; ++r) {
    Q4DevicePart& p = m.parts[r];
    const Qwen4ExpDesc c = n > 1 ? q4_tp_card(d, r) : d;
    const mqb::experts::Tier& tier = r ? m.tier1 : m.tier;
    p.rope_bytes = p.rope.bytes();
    p.bytes = tables[r].bytes(mqb::loader::Place::Card) - p.rope_bytes - p.hc_sig.bytes();
    size_t in_host = 0;
    if (!d.dense()) {
      for (const Q4Layer& L : p.layers)
        if (!L.mirror.filled) m.mirror_bytes += L.mirror.bytes();
      place_experts(*cards[r], p, d, n, tier);
      in_host = mqb::experts::host_bytes(p.experts.facts(), r, n, tier);
    }
    // the plan's count of the same buffers
    const size_t want = q4_device_weight_bytes(c, Q4Placement::one(c), 0, true, false) + q4_expert_weights(d, r, n) +
                        (p.mtp ? q4_mtp_bytes(d) : 0) - in_host;
    if (p.bytes != want)
      throw std::logic_error(std::format("card {} holds {} B of weights, and the plan counted {}", r, p.bytes, want));
  }
  return m;
}

}  // namespace model::qwen4
