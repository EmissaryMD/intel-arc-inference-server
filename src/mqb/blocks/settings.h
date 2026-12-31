#pragma once
// What the settings of a model and of its drafters say of the rows their linears read (model/settings.h; the rows:
// mqb/blocks/linear.h).
#include "common/enum_reflect.h"

namespace mqb::blocks {

// The activations a model's linears were trained on, where those were quantised.
enum class LinearInputs {
  Int8 [[=common::Name("int8")]],   // int8 codes, symmetric, a row's under one scale worked out from the row
};

}  // namespace mqb::blocks
