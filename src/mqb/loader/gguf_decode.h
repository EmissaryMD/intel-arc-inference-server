#pragma once
// Exact block reference decoders for common GGUF tensor types (item 4, foundation).
//
// These functions implement the source block arithmetic into canonical fp32 values with no requantization.
// They are the reference/repack building block; device kernels for these block layouts still follow. Plain
// F32/F16/BF16 and the first quantized types Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 are decoded; other type ids throw
// with an explicit unsupported error (never a lossy fallback).
#include <cstdint>
#include <string_view>
#include <vector>

#include "mqb/loader/gguf.h"

namespace mqb::loader {

// Decodes `elements` values of ggml `type_id` from `data` (`size` bytes) into fp32. `data` starts at the
// tensor's first block. Throws std::runtime_error for unsupported types, non-block-multiple element counts,
// or truncated input.
std::vector<float> decode_gguf_blocks_f32(uint32_t type_id, const uint8_t* data, size_t size, uint64_t elements);

// Validates `t` against the header/file bounds and decodes its payload.
std::vector<float> decode_gguf_tensor_f32(const GgufHeader& header, const uint8_t* file_bytes, size_t file_size,
                                          const GgufTensor& tensor);

// The type ids whose exact reference decoder exists above.
bool gguf_reference_decoder_supported(uint32_t type_id);
std::string_view gguf_decode_type_name(uint32_t type_id);

}  // namespace mqb::loader
