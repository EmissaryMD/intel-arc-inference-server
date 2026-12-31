#pragma once
// How a product of a prompt's chunk ends, for every model alike: in what stands behind it, its activation or the sum with another
// product's rows, or in its sums, which a launch of its own takes. The bytes behind both are the same. A model states where one
// launch is the faster way (prompt.activation_in_product, prompt.sum_in_product); a build that lacks a kernel of it takes two.
#include <algorithm>
#include <initializer_list>
#include <string>

#include "model/settings.h"
#include "mqb/blocks/kernel_set.h"

namespace mqb::blocks {

struct EndedProduct {
  struct Needs {
    std::string binary{};
    const char* entry = nullptr;
  };
  // `how`: the setting on this number of cards. `one` records the product that ends in it, over the kernels `needs`; `two` the
  // product and the launch behind it.
  template <class One, class Two>
  static void record(KernelSet& kernels, const model::InProduct& how, bool int8_pass, std::initializer_list<Needs> needs, One&& one, Two&& two) {
    if (how.on(int8_pass) && std::ranges::all_of(needs, [&](const Needs& n) { return kernels.holds(n.binary, n.entry); })) one();
    else two();
  }
};

}  // namespace mqb::blocks
