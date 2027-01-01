#pragma once
// What a model's plug-in takes of its settings (model/settings.h): the widest prompt chunk its scratch can be planned
// for, the chunks in flight its lists are recorded for, and so on. A family states once what is true of its plug-in, from
// the constants its buffers and lists are made with (`Plug`, model/<family>/limits.h); `limits_of` works out what the
// plug-in takes on each number of cards; and the family holds its settings file to that while it is compiled (`fits`, a
// static_assert in its family.cc). A file that asks for more stops the build:
//   src/model/inkling2/config.jsonc: prompt.cut.2.rows[1].rows asks for 16384, the plug-in takes 4096 (2 cards)
// Which limit a field is held to is the field's own annotation (model/holders.h).
#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "common/enum_reflect.h"
#include "model/holders.h"
#include "model/settings.h"
#include "mqb/experts/settings.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/speculation/kinds/dflash/built.h"

namespace model {

// On one number of cards: limits_on.
struct SplitLimits {
  uint32_t rows_l0 = 0, rows_l0_int8 = 0;         // the widest prompt chunk its scratch can be planned for, by pass
  uint32_t lanes = 1;                             // the most chunks in flight
  uint32_t runs = 1;                              // the most runs a prompt call
  uint32_t requests = 1;                          // the most requests a step
  Forms<Wait> waits{};                            // how its lists can wait for rows that cross
  Forms<SumForm> sums_l0{}, sums_l0_int8{};       // the forms its partial sums can cross in, by pass
  bool split_l0 = false, split_l0_int8 = false;   // it has lists that split a chunk's rows between the cards, by pass
  uint32_t tile = 0;                              // the one RowSplit::tile its products are padded to; 0: any
  std::optional<uint32_t> back{}, last{};         // RowSplit's `back` and `last` as its layers reach; none: not known
  bool joined = false;                            // it records walks of more chunks than lanes (Cut::joined)
  bool trees = false;                             // it records lists that verify draft trees
  Forms<mqb::blocks::LinearInputs> linear_inputs{};   // the quantised activations its steps can hand the linears
  Forms<Ending> activation{}, sum{};              // the ends its lists have for InProduct's two products
  Forms<ProductKind> int8{}, both_ways{};         // the kinds its int8 pass has int8 launches for; those of them it has in bf16 too
  uint32_t span_rows = 0;                         // the widest chunk whose reads in spans have memory for their sums
  uint32_t slice_rows = 0;                        // ... whose groups' best of each slice have
  uint32_t read_groups = 1;                       // the most work-groups a block of keys its step's attention is built for
};
struct Limits {
  BySplit<SplitLimits> by;                // a number of cards without an entry: the plug-in does not run on it
  std::span<const uint32_t> drafters{};   // the SpeculationEngine's kinds
  mqb::media_tower::Built towers{};       // what the kernels of its towers are compiled for
  mqb::experts::Built experts{};          // what serves its experts in host memory
  Forms<Read> reads{};                    // the optional settings it computes from
  // The widest chunk a pass takes on any number of cards.
  constexpr uint32_t rows(bool int8_pass) const {
    uint32_t most = 0;
    for (const std::optional<SplitLimits>& s : by.v)
      if (s) most = std::max(most, int8_pass ? s->rows_l0_int8 : s->rows_l0);
    return most;
  }
};

// What is true of a plug-in, whatever the number of cards.
struct Plug {
  uint32_t least_cards = 1, most_cards = 2;   // the cards its kernels and crossings are made for
  uint32_t rows = 0;                          // the widest prompt chunk its scratch can be planned for
  uint32_t lanes = kMostLanes;                // the chunks in flight its buffers can be sized for on several cards
  uint32_t runs = 0;                          // the most runs a prompt call; 0: one a request
  bool joined = false;   // a chunk's ids and words are its own, its lane free once the chunk before in it has ended
  bool tails = false;    // on several cards a chunk has commands behind every chunk's units (PromptUnits::tails)
  bool trees = false;    // it records lists that verify draft trees
  Forms<mqb::blocks::LinearInputs> linear_inputs{};   // the quantised activations its steps can hand the linears
  Forms<Ending> activation{}, sum{};        // the ends its lists have for InProduct's two products
  // The kinds of products its int8 pass has int8 launches for, on any number of cards and on several alone; and those of them it
  // has bf16 launches for in that pass too: the settings choose, and a test changes the choice between two calls.
  Forms<ProductKind> int8{}, int8_several{}, both_ways{};
  uint32_t span_rows = 0;                   // the widest chunk whose reads in spans have memory for their sums
  uint32_t slice_rows = 0;                  // ... whose groups' best of each slice have
  uint32_t read_groups = 1;                 // the most work-groups a block of keys its step's attention is built for
  Forms<Read> reads{};                      // the optional settings it computes from
  Forms<SumForm> sums_l0{SumForm::Bf16}, sums_l0_int8{SumForm::Bf16};   // the forms its partial sums can cross in, by pass
  bool splits = false;                      // it has lists that split a chunk's rows between the cards
  uint32_t tile = 0;                        // the rows its split products are padded to; 0: any
  std::optional<uint32_t> back{}, last{};   // the rows a split row reads behind itself; the rows the next call starts from
  std::span<const uint32_t> drafters{};
  mqb::media_tower::Built towers{};
  mqb::experts::Built experts{};
};
constexpr SplitLimits limits_on(const Plug& p, uint32_t cards) {
  using mqb::mnemosyne::SlotDims;
  const bool several = cards > 1;
  SplitLimits l;
  l.rows_l0 = l.rows_l0_int8 = p.rows;
  l.requests = std::min<uint32_t>(SlotDims::kMaxSeqs * cards, SlotDims::kMaxTpSeqs);
  l.runs = p.runs != 0 ? p.runs : l.requests;
  l.waits = Forms<Wait>(Wait::Event, Wait::Word);   // UbersMeerLists records either
  l.sums_l0 = p.sums_l0, l.sums_l0_int8 = p.sums_l0_int8;
  l.joined = p.joined && !(several && p.tails);   // a walk with tails has no more chunks than lanes
  l.trees = p.trees;
  l.linear_inputs = p.linear_inputs;
  l.activation = p.activation, l.sum = p.sum;
  l.int8 = p.int8, l.both_ways = p.both_ways;
  l.span_rows = p.span_rows, l.slice_rows = p.slice_rows, l.read_groups = p.read_groups;
  if (!several) return l;
  l.int8.bits |= p.int8_several.bits;
  l.lanes = p.lanes;
  l.split_l0 = l.split_l0_int8 = p.splits;
  l.tile = p.tile, l.back = p.back, l.last = p.last;
  return l;
}
constexpr Limits limits_of(const Plug& p) {
  Limits l{.by = {}, .drafters = p.drafters, .towers = p.towers, .experts = p.experts, .reads = p.reads};
  for (size_t i = 0; i < kSplits.size(); ++i)
    if (kSplits[i] >= p.least_cards && kSplits[i] <= p.most_cards) l.by.v[i] = limits_on(p, kSplits[i]);
  return l;
}

// The walk over a model's settings: where it stands, and the first field that asks for what the plug-in does not take.
struct Fitting {
  std::string_view file;
  const Settings& settings;
  const Limits& plug;
  uint32_t cards = 0;   // of the BySplit it is inside; 0: outside every one
  common::jsonc::Text path{};
  Check out{};

  constexpr size_t enter(std::string_view name) {
    const size_t before = path.n;
    if (before != 0) path.add(".");
    path.add(name);
    return before;
  }
  constexpr void say_cards(uint32_t n) {
    out.error.add(uint64_t(n));
    out.error.add(n == 1 ? " card" : " cards");
  }
  constexpr void fail(std::string_view what) {
    out.ok = false;
    out.error.add(file);
    out.error.add(": ");
    out.error.add(path.view());
    out.error.add(what);
  }

  // `x`: a number, true or false as 1 or 0, or an enum's value.
  constexpr void take(Limit limit, uint64_t x, const SplitLimits& s, uint32_t n) {
    if (!out.ok) return;
    const auto refuse = [&](auto asks, auto takes) {
      fail(" asks for ");
      out.error.add(asks);
      out.error.add(", the plug-in takes ");
      takes();
      out.error.add(" (");
      say_cards(n);
      out.error.add(")");
    };
    const auto number = [&](bool fits, uint32_t takes) {
      if (!fits) refuse(x, [&] { out.error.add(uint64_t(takes)); });
    };
    const auto flag = [&](bool has) {
      if (x != 0 && !has) refuse(std::string_view("true"), [&] { out.error.add("false"); });
    };
    const auto one_of = [&]<class E>(E asked, auto has) {
      if (has(asked)) return;
      refuse(std::string_view(common::enum_name(asked)), [&] {
        std::string_view between = "";
        template for (constexpr std::meta::info m : common::enumerators<E>()) {
          if (!has([:m:])) continue;
          out.error.add(between);
          out.error.add(common::enum_name([:m:]));
          between = ", ";
        }
        if (between.empty()) out.error.add("none");
      });
    };
    const auto form = [&]<class E>(Forms<E> forms) { one_of(E(x), [&](E e) { return forms.has(e); }); };
    switch (limit) {   // every Limit has its line: -Wswitch
      case Limit::Rows: return number(x <= s.rows_l0, s.rows_l0);
      case Limit::RowsInt8: return number(x <= s.rows_l0_int8, s.rows_l0_int8);
      case Limit::Lanes: return number(x <= s.lanes, s.lanes);
      case Limit::Runs: return number(x <= s.runs, s.runs);
      case Limit::Requests: return number(x <= s.requests, s.requests);
      case Limit::Waits: return form(s.waits);
      case Limit::SumsL0: return form(s.sums_l0);
      case Limit::SumsL0Int8: return form(s.sums_l0_int8);
      case Limit::SplitL0: return flag(s.split_l0);
      case Limit::SplitL0Int8: return flag(s.split_l0_int8);
      case Limit::Tile: return number(s.tile == 0 || x == s.tile, s.tile);
      case Limit::Back: return number(!s.back || x == *s.back, s.back.value_or(0));
      case Limit::Last: return number(!s.last || x == *s.last, s.last.value_or(0));
      case Limit::Joined: return flag(s.joined);
      case Limit::Trees: return flag(s.trees);
      case Limit::LinearInputs: return form(s.linear_inputs);
      case Limit::Activation: return form(s.activation);
      case Limit::Sum: return form(s.sum);
      case Limit::SpanRows: return number(x <= s.span_rows, s.span_rows);
      case Limit::SliceRows: return number(x <= s.slice_rows, s.slice_rows);
      case Limit::ReadGroups: return number(x <= s.read_groups, s.read_groups);
      case Limit::Int8Kinds: return;   // a list of kinds: int8()
      case Limit::Drafters:
        return one_of(DrafterKind(x), [&](DrafterKind k) { return std::ranges::contains(plug.drafters, uint32_t(k)); });
    }
  }
  // A list of kinds against those of the plug-in on these cards: each once, in int8 only what it has in int8, in bf16 only what it
  // has in bf16 there, and none of the plug-in's left out.
  constexpr void int8(const Int8Kinds& kinds, const SplitLimits& s) {
    const auto refuse = [&](ProductKind kind, std::string_view what) {
      if (!out.ok) return;
      out.ok = false;
      for (const std::string_view t : {file, std::string_view(": "), path.view(), std::string_view(": '"),
                                       std::string_view(common::enum_name(kind)), std::string_view("' "), what, std::string_view(" (")})
        out.error.add(t);
      say_cards(cards);
      out.error.add(")");
    };
    Forms<ProductKind> named;
    for (const Int8Kind& k : kinds) {
      if (named.has(k.kind)) refuse(k.kind, "stands twice");
      if (k.int8 && !s.int8.has(k.kind)) refuse(k.kind, "is asked for in int8, the plug-in has it in bf16 alone");
      if (!k.int8 && s.int8.has(k.kind) && !s.both_ways.has(k.kind)) refuse(k.kind, "is asked for in bf16, the plug-in has it in int8 alone");
      named.add(k.kind);
    }
    template for (constexpr std::meta::info m : common::enumerators<ProductKind>())
      if (s.int8.has([:m:]) && !named.has([:m:])) refuse([:m:], "is left out, the plug-in has it in int8");
  }
  // A field outside every BySplit is held to each number of cards the settings cut a prompt for.
  constexpr void take(Limit limit, uint64_t x) {
    for (const uint32_t n : kSplits)
      if (const SplitLimits* const s = plug.by.find(n); s && (cards ? n == cards : settings.prompt.cut.find(n) != nullptr))
        take(limit, x, *s, n);
  }

  template <class T>
  constexpr void walk(const T& x, std::optional<Takes> takes) {
    if (!out.ok) return;
    if constexpr (common::jsonc::is_optional<T>) {
      if (x) walk(*x, takes);
    } else if constexpr (common::jsonc::is_list<T>) {
      if constexpr (std::is_same_v<T, Int8Kinds>) int8(x, *plug.by.find(cards));
      for (size_t i = 0; i < x.size() && out.ok; ++i) {
        const size_t before = path.n;
        path.add("[");
        path.add(uint64_t(i));
        path.add("]");
        walk(x[i], takes);
        path.n = before;
      }
    } else if constexpr (common::jsonc::Keyed<T>) {
      for (size_t i = 0; i < x.v.size() && out.ok; ++i) {
        if (!x.v[i]) continue;
        common::jsonc::Text key;
        key.add(uint64_t(T::kKeys[i]));
        const size_t before = enter(key.view());
        cards = T::kKeys[i];
        if (plug.by.find(cards)) {
          walk(*x.v[i], takes);
        } else {
          fail(": the plug-in does not run on ");
          say_cards(cards);
        }
        cards = 0;
        path.n = before;
      }
    } else if constexpr (Group<T>) {
      if constexpr (std::is_same_v<T, RowRange>)   // a range named at all asks for the lists
        if (takes) take(takes->limit, 1);
      if constexpr (std::is_same_v<T, InProduct>)   // both passes' ends are the field's
        for (const bool int8_pass : {false, true}) {
          const size_t before = enter(int8_pass ? "l0_int8" : "l0");
          take(takes->limit, uint64_t(x.on(int8_pass) ? Ending::Within : Ending::Behind));
          path.n = before;
        }
      template for (constexpr std::meta::info m : common::jsonc::members<T>()) {
        const size_t before = enter(std::meta::identifier_of(m));
        if constexpr (constexpr std::optional<ReadBy> read = common::jsonc::annotation<ReadBy>(m); read)
          if (out.ok && x.[:m:] && !plug.reads.has(read->what)) fail(" is set, the plug-in does not read it");
        constexpr std::optional<Takes> own = common::jsonc::annotation<Takes>(m);
        constexpr bool entry = m == ^^CutRows::rows || m == ^^CutStart::rows || m == ^^CutWidth::rows;   // a list of chunk rows hands its limit to each entry's rows
        walk(x.[:m:], entry ? takes : own);
        path.n = before;
      }
    } else if constexpr (!std::is_same_v<T, std::string_view> && !std::is_same_v<T, double>) {
      if (takes) take(takes->limit, uint64_t(x));
    }
  }
};

// Whether the plug-in takes all a model's settings ask for; `file` names them in the refusal.
consteval Check fits(const Settings& settings, std::string_view file, const Limits& plug) {
  Fitting f{.file = file, .settings = settings, .plug = plug};
  f.walk(settings, std::nullopt);
  for (const uint32_t n : kSplits)
    if (const SplitLimits* const s = plug.by.find(n);
        f.out.ok && s && s->int8.bits != 0 && settings.prompt.cut.find(n) && !(settings.prompt.int8_products && settings.prompt.int8_products->find(n))) {
      f.enter("prompt.int8_products");
      f.fail(" says nothing of the plug-in's int8 pass on ");
      f.say_cards(n);
    }
  if (const std::string_view field = mqb::media_tower::not_built(settings.media, plug.towers); f.out.ok && !field.empty()) {
    f.enter("media");
    f.enter(field);
    f.fail(" is not what the plug-in's kernels are compiled for");
  }
  if (settings.experts && f.out.ok)
    if (const std::string_view field = mqb::experts::not_built(*settings.experts, plug.experts); !field.empty()) {
      f.enter("experts");
      f.enter(field);
      f.fail(" is not what the plug-in is built for");
    }
  for (size_t i = 0; i < settings.drafters.size() && f.out.ok; ++i) {
    const std::string_view field = mqb::speculation::dflash::not_built(settings.drafters[i]);
    if (field.empty()) continue;
    f.enter("drafters[");
    f.path.add(uint64_t(i));
    f.path.add("]");
    f.enter(field);
    f.fail(" is not what the drafter's kernels are compiled for");
  }
  return f.out;
}

}  // namespace model
