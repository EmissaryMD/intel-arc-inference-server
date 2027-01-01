// Not built: the model_limits_refusal tests run the compiler over this file, a CASE each, and hold its message. A
// model's settings against its plug-in's limits with one of them lowered, a struct with a field that names no holder, a
// drafter's entry with another width, experts asked of a CPU without arithmetic for them, a setting the plug-in does not read, a
// product that ends another way than the plug-in's, reads of an attention that no kernel or memory is there for, and kinds of products of the int8 pass that are not the plug-in's.
#include "model/settings.h"
#if CASE == 1
#include "model/inkling2/limits.h"
#elif CASE == 2
#include "model/qwen38/limits.h"
#elif CASE == 3
#include "model/qwen4/limits.h"
#elif CASE == 4 || CASE == 15
#include "model/muse15/limits.h"
#elif CASE == 16
#include "model/inkling2/limits.h"
#elif CASE >= 6
#include "model/qwen4/limits.h"
#endif

using namespace model;

#if CASE == 1   // a number
constexpr Limits kLowered = [] {
  Limits l = inkling2::kLimits;
  l.by.v[1]->rows_l0 = 4096;
  return l;
}();
constexpr Check kCheck = fits(kInkling2, "src/model/inkling2/config.jsonc", kLowered);
#elif CASE == 2   // true or false, outside every number of cards
constexpr Limits kLowered = [] {
  Limits l = q38::kLimits;
  l.by.v[0]->trees = false;
  return l;
}();
constexpr Check kCheck = fits(kQwen38, "src/model/qwen38/config.jsonc", kLowered);
#elif CASE == 3   // a form
constexpr Limits kLowered = [] {
  Limits l = qwen4::kLimits;
  l.by.v[1]->sums_l0_int8 = Forms(SumForm::Bf16);
  return l;
}();
constexpr Check kCheck = fits(kQwen4, "src/model/qwen4/config.jsonc", kLowered);
#elif CASE == 4   // a number of cards
constexpr Limits kLowered = [] {
  Limits l = muse::kLimits;
  l.by.v[1].reset();
  return l;
}();
constexpr Check kCheck = fits(kMuse15, "src/model/muse15/config.jsonc", kLowered);
#elif CASE == 5   // a field without a holder
struct Bare {
  uint32_t rows = 0;
};
constexpr Check kCheck = held<Bare>("tests/model/limits_bad.cc");
#elif CASE == 6   // a drafter no kernels are compiled for
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  s.drafters.v[0].inter = 7680;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#elif CASE == 7   // experts on a CPU that has no arithmetic for them
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  s.experts->host = mqb::experts::HostMode::Cpu;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#elif CASE == 8   // a setting the plug-in does not read
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  s.far_steps = kInkling2.far_steps;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#elif CASE == 9   // a product that ends another way than the plug-in's
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  s.prompt.activation_in_product.v[1]->l0_int8 = false;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#elif CASE == 15   // reads in spans of a chunk whose sums have no memory
constexpr Settings kOther = [] {
  Settings s = kMuse15;
  s.prompt.key_spans->v[1]->rows = 512;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/muse15/config.jsonc", muse::kLimits);
#elif CASE == 16   // more work-groups a block of keys than the step's attention is built for
constexpr Settings kOther = [] {
  Settings s = kInkling2;
  s.read_groups->v[1]->steps.v[0].groups = 4;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/inkling2/config.jsonc", inkling2::kLimits);
#elif CASE == 17   // a choice in two launches for more rows than its slices have memory for
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  s.prompt.choice_slices->v[1]->rows = 128;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#elif CASE >= 10   // kinds of products: one the plug-in has in bf16 alone, one it has in int8 alone, one left out, one twice, no list
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  Int8Kinds& two = *s.prompt.int8_products->v[1];
  if (CASE == 10) two.v[two.n++] = {.kind = ProductKind::Attention, .int8 = true, .source = {.basis = Basis::Estimate}};
  if (CASE == 11) two.v[2].int8 = false;
  if (CASE == 12) --two.n;
  if (CASE == 13) two.v[two.n++] = two.v[0];
  if (CASE == 14) s.prompt.int8_products->v[1].reset();
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#endif
static_assert(kCheck.ok, kCheck.error);

int main() { return 0; }
