#include "mqb/loader/gguf_decode.h"

#include <cstring>
#include <limits>
#include <stdexcept>

namespace mqb::loader {
namespace {

uint16_t read_u16(const uint8_t* p) { return uint16_t(p[0]) | uint16_t(p[1]) << 8; }

uint32_t read_u32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

float f32_from_bits(uint32_t bits) {
  float f = 0;
  std::memcpy(&f, &bits, 4);
  return f;
}

float bf16_to_f32(uint16_t h) { return f32_from_bits(uint32_t(h) << 16); }

float f16_to_f32(uint16_t h) {
  const uint32_t sign = uint32_t(h >> 15) & 1u;
  const uint32_t exp = uint32_t(h >> 10) & 0x1Fu;
  uint32_t mant = uint32_t(h) & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign << 31;
    } else {
      int e = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3FFu;
      bits = (sign << 31) | (uint32_t(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = (sign << 31) | 0x7F800000u | (mant << 13);
  } else {
    bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  return f32_from_bits(bits);
}

std::vector<float> decode_plain(uint32_t type, const uint8_t* data, size_t size, uint64_t elements) {
  const size_t elem_bytes = type == 0 ? 4 : 2;
  if (elements > size / elem_bytes) throw std::runtime_error("gguf decode: input shorter than element count");
  std::vector<float> out;
  out.reserve(size_t(elements));
  for (uint64_t i = 0; i < elements; ++i) {
    const uint8_t* p = data + i * elem_bytes;
    if (type == 0) {
      const uint32_t bits = read_u32(p);
      out.push_back(f32_from_bits(bits));
    } else if (type == 1) {
      out.push_back(f16_to_f32(read_u16(p)));
    } else {
      out.push_back(bf16_to_f32(read_u16(p)));
    }
  }
  return out;
}

}  // namespace

bool gguf_reference_decoder_supported(uint32_t type_id) {
  return type_id == 0 || type_id == 1 || type_id == 30 || type_id == 2 || type_id == 3 || type_id == 6 ||
         type_id == 7 || type_id == 8;
}

std::string_view gguf_decode_type_name(uint32_t type_id) {
  if (const GgufTypeInfo* t = gguf_type(type_id)) return t->name;
  return "UNKNOWN";
}

std::vector<float> decode_gguf_blocks_f32(uint32_t type_id, const uint8_t* data, size_t size, uint64_t elements) {
  if (!gguf_reference_decoder_supported(type_id))
    throw std::runtime_error("gguf decode: type " + std::to_string(type_id) + " (" +
                             std::string(gguf_decode_type_name(type_id)) + ") has no exact reference decoder");
  if (type_id == 0 || type_id == 1 || type_id == 30) return decode_plain(type_id, data, size, elements);

  const GgufTypeInfo* info = gguf_type(type_id);
  if (!info || info->block_size == 0) throw std::runtime_error("gguf decode: missing block descriptor");
  if (elements % info->block_size != 0)
    throw std::runtime_error("gguf decode: " + std::to_string(elements) + " elements is not a multiple of block size " +
                             std::to_string(info->block_size));
  const uint64_t blocks = elements / info->block_size;
  if (blocks > std::numeric_limits<size_t>::max() / info->type_size || blocks * info->type_size > size)
    throw std::runtime_error("gguf decode: input shorter than " + std::to_string(blocks) + " blocks of " +
                             info->name);
  if (elements > std::numeric_limits<size_t>::max() / sizeof(float))
    throw std::runtime_error("gguf decode: output too large");
  std::vector<float> out;
  out.reserve(size_t(elements));

  for (uint64_t b = 0; b < blocks; ++b) {
    const uint8_t* p = data + b * info->type_size;
    switch (type_id) {
      case 8: {   // Q8_0: half d; int8 qs[32]
        const float d = f16_to_f32(read_u16(p));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        for (int i = 0; i < 32; ++i) out.push_back(d * float(qs[i]));
        break;
      }
      case 2: {   // Q4_0: half d; uint8 qs[16]; low nibbles first 16 values, high nibbles next 16
        const float d = f16_to_f32(read_u16(p + 0));
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) out.push_back(d * float(int(qs[j] & 0x0F) - 8));
        for (int j = 0; j < 16; ++j) out.push_back(d * float(int(qs[j] >> 4) - 8));
        break;
      }
      case 3: {   // Q4_1: half d; half m; uint8 qs[16]
        const float d = f16_to_f32(read_u16(p + 0));
        const float m = f16_to_f32(read_u16(p + 2));
        const uint8_t* qs = p + 4;
        for (int j = 0; j < 16; ++j) out.push_back(d * float(qs[j] & 0x0F) + m);
        for (int j = 0; j < 16; ++j) out.push_back(d * float(qs[j] >> 4) + m);
        break;
      }
      case 6: {   // Q5_0: half d; uint8 qh[4] (bit j = high bit of value j); uint8 qs[16]
        const float d = f16_to_f32(read_u16(p + 0));
        const uint32_t qh = read_u32(p + 2);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
          const int q = int(qs[j] & 0x0F) | int((qh >> j) & 1u) << 4;
          out.push_back(d * float(q - 16));
        }
        for (int j = 0; j < 16; ++j) {
          const int q = int(qs[j] >> 4) | int((qh >> (j + 16)) & 1u) << 4;
          out.push_back(d * float(q - 16));
        }
        break;
      }
      case 7: {   // Q5_1: half d; half m; uint8 qh[4]; uint8 qs[16]
        const float d = f16_to_f32(read_u16(p + 0));
        const float m = f16_to_f32(read_u16(p + 2));
        const uint32_t qh = read_u32(p + 4);
        const uint8_t* qs = p + 8;
        for (int j = 0; j < 16; ++j) {
          const int q = int(qs[j] & 0x0F) | int((qh >> j) & 1u) << 4;
          out.push_back(d * float(q) + m);
        }
        for (int j = 0; j < 16; ++j) {
          const int q = int(qs[j] >> 4) | int((qh >> (j + 16)) & 1u) << 4;
          out.push_back(d * float(q) + m);
        }
        break;
      }
      default: throw std::runtime_error("gguf decode: unreachable type");
    }
  }
  return out;
}

std::vector<float> decode_gguf_tensor_f32(const GgufHeader& header, const uint8_t* file_bytes, size_t file_size,
                                          const GgufTensor& tensor) {
  if (!tensor.bytes_known)
    throw std::runtime_error("gguf decode: tensor '" + tensor.name + "' has an unknown type " + tensor.type_name);
  if (header.data_offset > file_size)
    throw std::runtime_error("gguf decode: data offset past file end");
  if (tensor.offset > file_size - header.data_offset)
    throw std::runtime_error("gguf decode: tensor '" + tensor.name + "' offset past file end");
  if (tensor.bytes > file_size - header.data_offset - tensor.offset)
    throw std::runtime_error("gguf decode: tensor '" + tensor.name + "' payload past file end");
  return decode_gguf_blocks_f32(tensor.type_id, file_bytes + header.data_offset + tensor.offset,
                                size_t(tensor.bytes), tensor.elements);
}

}  // namespace mqb::loader
