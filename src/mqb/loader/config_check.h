#pragma once
// A model's configuration file (config.json) held to what the engine is written for: the refusal every model gives, and
// the entries that more than one model's file has - the architecture, the text model's object, the type of each layer and
// the rotary embedding. The plain keys are held by common::json::expect, which takes a ConfigCheck as its `fail`.
#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/json.h"

namespace mqb::loader {

// A name layer_types gives a layer, and the kind of layer it stands for; a kind may have several names.
template <class K>
struct LayerName {
  std::string_view name;
  K kind;
};

// The kinds of the `layers` layers `list` names, `key` its name in the file. `refuse` throws.
template <class K, size_t N, class Refuse>
std::vector<K> layer_kinds(const common::json::Value* list, std::string_view key, uint32_t layers,
                           const std::array<LayerName<K>, N>& names, const Refuse& refuse) {
  if (!list || !list->is_array() || list->arr().size() != layers)
    refuse(std::format("'{}' is not a list of {} entries, one a layer", key, layers));
  std::vector<K> kinds;
  for (const common::json::Value& v : list->arr()) {
    auto is = names.end();
    if (v.is_string()) is = std::ranges::find(names, std::string_view(v.str()), &LayerName<K>::name);
    if (is == names.end()) {
      std::string known;
      for (const LayerName<K>& n : names) known += std::format("{}'{}'", known.empty() ? "" : ", ", n.name);
      refuse(std::format("'{}'[{}] is {}, not one of {}", key, kinds.size(),
                         v.is_string() ? "'" + v.str() + "'" : std::string("not a string"), known));
    }
    kinds.push_back(is->kind);
  }
  return kinds;
}

// The same list held to a model whose layer l is of the kind `kind_of(l)`.
template <class K, size_t N, class KindOf, class Refuse>
void check_layer_kinds(const common::json::Value* list, std::string_view key, uint32_t layers,
                       const std::array<LayerName<K>, N>& names, const KindOf& kind_of, const Refuse& refuse) {
  const std::vector<K> kinds = layer_kinds(list, key, layers, names, refuse);
  for (uint32_t l = 0; l < layers; ++l)
    if (const K want = kind_of(l); kinds[l] != want)
      refuse(std::format("'{}'[{}] is '{}', the model's layer {} is '{}'", key, l, list->arr()[l].str(), l,
                         std::ranges::find(names, want, &LayerName<K>::kind)->name));
}

class ConfigCheck {
 public:
  // `model`: as a message names it. `header`: the engine's file that holds its sizes. The texts outlive the check.
  constexpr ConfigCheck(std::string_view model, std::string_view header, std::string_view file = "config.json")
      : model_(model), header_(header), file_(file) {}

  // Refuses the file for `what`.
  [[noreturn]] void operator()(const std::string& what) const {
    throw std::runtime_error(std::format("{}: {} - {} ({}) is not written for it", file_, what, model_, header_));
  }

  // The text model's object: `text_config` in a file that wraps it, else the file itself.
  const common::json::Value& text(const common::json::Value& config) const {
    if (!config.is_object()) (*this)("not a JSON object");
    const common::json::Value* const t = config.find("text_config");
    if (!t) return config;
    if (!t->is_object()) (*this)("'text_config' is not an object");
    return *t;
  }

  void architecture(const common::json::Value& config, std::string_view want) const {
    const common::json::Value* const a = config.find("architectures");
    if (!a || !a->is_array() || a->arr().empty() || !a->arr()[0].is_string() || a->arr()[0].str() != want)
      (*this)(std::format("architectures[0] is not '{}'", want));
  }

  // `rope`: the object `key` of rotary parameters; the default form is the one the engine computes.
  void default_rope(const common::json::Value& rope, std::string_view key) const {
    if (const common::json::Value* t = rope.find("rope_type"); t && (!t->is_string() || t->str() != "default"))
      (*this)(std::format("'{}.rope_type' is {}, only 'default' is implemented", key,
                          t->is_string() ? "'" + t->str() + "'" : std::string("not a string")));
  }

  // The rotary embedding of the text model `text`: its own keys, or those of its rope_parameters where it has none.
  // 0: neither names one.
  struct Rope {
    double theta = 0, partial = 0;   // `partial`: the rotated part of a head
  };
  Rope rope(const common::json::Value& text) const {
    const common::json::Value* nested = text.find("rope_parameters");
    if (nested && !nested->is_object()) nested = nullptr;
    if (nested) default_rope(*nested, "rope_parameters");
    const auto of = [&](const char* key) {
      for (const common::json::Value* at : {&text, nested})
        if (const common::json::Value* v = at ? at->find(key) : nullptr; v && v->is_number()) return v->num();
      return 0.0;
    };
    return {of("rope_theta"), of("partial_rotary_factor")};
  }

 private:
  std::string_view model_, header_, file_;
};

}  // namespace mqb::loader
