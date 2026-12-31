#pragma once
// The kernels of a few activation rows times a packed 4-bit weight (groups of 256 inputs with a scale and an offset
// each), of bf16 rows (linear/rows_int4_offset.cl) and of int8 codes (linear/rows_int8_int4_offset.cl), and times a dense
// bf16 one: which binary a row count and a shape take.
#include <filesystem>
#include <string>

#include "kernels/kernels.h"

namespace kernels::linear {

inline constexpr const char* kPacked4Entry = "linear_rows_int4_offset";
inline constexpr const char* kDenseRowsVariant = "linear_rows_int4_offset";   // its binary holds both entries
inline constexpr const char* kDenseRowsEntry = "linear_rows_bf16";
inline constexpr unsigned kDenseRows = 16;                        // the most rows a launch of it

// `three`: the inputs summed in 3 parts a sub-group column, else in 4. `paired`: two column tiles a sub-group.
inline std::string packed4_variant(unsigned rows, bool three, bool paired) {
  const std::string name = kPacked4Entry;
  if (three) return name + (rows <= 8 ? "_KS3_M8" : rows <= 16 ? "_KS3_M16" : "_KS3_M32");
  if (rows <= 16) return rows <= 8 ? name + "_M8" : name;
  return name + "_KS4_M32" + (paired ? "_C2" : "");
}
// The most rows a launch takes: 32 where the build holds those binaries, each row's bits those of the 16-row launch at
// the same split of the inputs.
inline unsigned packed4_rows() {
  static const bool wide = std::filesystem::exists(path(packed4_variant(32, true, false))) &&
                           std::filesystem::exists(path(packed4_variant(32, false, false)));
  return wide ? 32 : 16;
}
// Whether `rows` rows into N outputs have a paired form.
inline bool packed4_pairs(unsigned rows, unsigned N, bool three) {
  static const bool held = std::filesystem::exists(path(packed4_variant(32, false, true)));
  return held && rows > 16 && !three && N % 32 == 0;
}

// Of int8 codes: a binary takes up to 8, 16 or 32 rows, and a row's bits are the same in each. A work-group is 16 outputs;
// the binary says over how many lanes.
inline constexpr const char* kPacked4CodesEntry = "linear_rows_int8_int4_offset";
inline std::string packed4_codes_variant(unsigned most) { return std::string(kPacked4CodesEntry) + "_M" + std::to_string(most); }
// The one that computes K inputs and N outputs: "K<K>_N<N>_<variant>" where the build holds a binary for that shape.
inline std::string packed4_codes_variant(unsigned most, unsigned K, unsigned N) {
  return variant_for("K" + std::to_string(K) + "_N" + std::to_string(N), packed4_codes_variant(most));
}
// The rows of the smallest binary of the build that takes `rows` rows.
inline unsigned packed4_codes_binary(unsigned rows) {
  const auto held = [](unsigned most) { return std::filesystem::exists(path(packed4_codes_variant(most))); };
  static const bool eight = held(8), wide = held(32);
  return rows <= 8 && eight ? 8 : rows <= 16 || !wide ? 16 : 32;
}
// The most rows a launch takes.
inline unsigned packed4_codes_rows() { return packed4_codes_binary(32); }

}  // namespace kernels::linear
