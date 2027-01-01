#pragma once
#include <cstdint>

#include "common/enum_reflect.h"

namespace mqb::prefill {

// The prompt pass a start runs. Both run every product on the cards; the int8 pass multiplies those a model names
// (its settings' prompt.int8_products) in int8. The names are --prefill-backend's spellings.
enum class Pass : uint8_t {
  L0 [[=common::Name("l0")]],
  L0Int8 [[=common::Name("l0-int8")]],
};

}  // namespace mqb::prefill
