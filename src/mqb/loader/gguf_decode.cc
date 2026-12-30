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

constexpr signed char kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1, 13, 25, 38, 53, 69, 89, 113};

void decode_iq4_nl(const uint8_t* p, float* y) {
  const float d = f16_to_f32(read_u16(p + 0));
  const uint8_t* qs = p + 2;
  for (int j = 0; j < 16; ++j) {
    y[j + 0] = d * float(kIq4Nl[qs[j] & 0xF]);
    y[j + 16] = d * float(kIq4Nl[qs[j] >> 4]);
  }
}

void decode_iq4_xs(const uint8_t* p, float* y) {
  const float d = f16_to_f32(read_u16(p + 0));
  const uint16_t scales_h = read_u16(p + 2);
  const uint8_t* scales_l = p + 4;
  const uint8_t* qs = p + 8;
  for (int ib = 0; ib < 8; ++ib) {
    const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
    const float dl = d * float(ls - 32);
    for (int j = 0; j < 16; ++j) {
      y[j + 0] = dl * float(kIq4Nl[qs[j] & 0xF]);
      y[j + 16] = dl * float(kIq4Nl[qs[j] >> 4]);
    }
    y += 32;
    qs += 16;
  }
}

signed char signed8(uint8_t b) { return b < 128 ? static_cast<signed char>(b) : static_cast<signed char>(int(b) - 256); }

void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

void decode_q2_k(const uint8_t* p, float* y) {
  const uint8_t* scales = p;
  const uint8_t* q = p + 16;
  const float d = f16_to_f32(read_u16(p + 80));
  const float min = f16_to_f32(read_u16(p + 82));
  int is = 0;
  for (int n = 0; n < 256; n += 128) {
    int shift = 0;
    for (int j = 0; j < 4; ++j) {
      uint8_t sc = scales[is++];
      const float dl = d * float(sc & 0xF);
      const float ml = min * float(sc >> 4);
      for (int l = 0; l < 16; ++l) *y++ = dl * float((q[l] >> shift) & 3) - ml;
      sc = scales[is++];
      const float dl2 = d * float(sc & 0xF);
      const float ml2 = min * float(sc >> 4);
      for (int l = 0; l < 16; ++l) *y++ = dl2 * float((q[l + 16] >> shift) & 3) - ml2;
      shift += 2;
    }
    q += 32;
  }
}

void decode_q3_k(const uint8_t* p, float* y) {
  const uint8_t* q = p + 32;
  const uint8_t* hm = p;
  const uint8_t* scales_in = p + 96;
  const float d_all = f16_to_f32(read_u16(p + 108));
  const uint32_t a0 = read_u32(scales_in);
  const uint32_t a1 = read_u32(scales_in + 4);
  const uint32_t a2 = read_u32(scales_in + 8);
  constexpr uint32_t kmask1 = 0x03030303u;
  constexpr uint32_t kmask2 = 0x0f0f0f0fu;
  uint32_t aux[4];
  aux[0] = (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4);
  aux[1] = (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4);
  aux[2] = ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4);
  aux[3] = ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4);
  signed char scales[16];
  for (int w = 0; w < 4; ++w)
    for (int b = 0; b < 4; ++b) scales[w * 4 + b] = signed8(uint8_t(aux[w] >> (8 * b)));
  uint8_t m = 1;
  int is = 0;
  for (int n = 0; n < 256; n += 128) {
    int shift = 0;
    for (int j = 0; j < 4; ++j) {
      float dl = d_all * float(int(scales[is++]) - 32);
      for (int l = 0; l < 16; ++l) {
        const int qv = (q[l] >> shift) & 3;
        *y++ = dl * float(qv - ((hm[l] & m) ? 0 : 4));
      }
      dl = d_all * float(int(scales[is++]) - 32);
      for (int l = 0; l < 16; ++l) {
        const int qv = (q[l + 16] >> shift) & 3;
        *y++ = dl * float(qv - ((hm[l + 16] & m) ? 0 : 4));
      }
      shift += 2;
      m = uint8_t(m << 1);
    }
    q += 32;
  }
}

void decode_q4_k(const uint8_t* p, float* y) {
  const float d = f16_to_f32(read_u16(p + 0));
  const float min = f16_to_f32(read_u16(p + 2));
  const uint8_t* scales = p + 4;
  const uint8_t* q = p + 16;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    uint8_t sc = 0, m = 0;
    get_scale_min_k4(is + 0, scales, sc, m);
    const float d1 = d * float(sc);
    const float m1 = min * float(m);
    get_scale_min_k4(is + 1, scales, sc, m);
    const float d2 = d * float(sc);
    const float m2 = min * float(m);
    for (int l = 0; l < 32; ++l) *y++ = d1 * float(q[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * float(q[l] >> 4) - m2;
    q += 32;
    is += 2;
  }
}

void decode_q5_k(const uint8_t* p, float* y) {
  const float d = f16_to_f32(read_u16(p + 0));
  const float min = f16_to_f32(read_u16(p + 2));
  const uint8_t* scales = p + 4;
  const uint8_t* qh = p + 16;
  const uint8_t* ql = p + 48;
  int is = 0;
  uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < 256; j += 64) {
    uint8_t sc = 0, m = 0;
    get_scale_min_k4(is + 0, scales, sc, m);
    const float d1 = d * float(sc);
    const float m1 = min * float(m);
    get_scale_min_k4(is + 1, scales, sc, m);
    const float d2 = d * float(sc);
    const float m2 = min * float(m);
    for (int l = 0; l < 32; ++l)
      *y++ = d1 * float(int(ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
    for (int l = 0; l < 32; ++l)
      *y++ = d2 * float(int(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
    ql += 32;
    is += 2;
    u1 = uint8_t(u1 << 2);
    u2 = uint8_t(u2 << 2);
  }
}

void decode_q6_k(const uint8_t* p, float* y) {
  const uint8_t* ql = p;
  const uint8_t* qh = p + 128;
  const uint8_t* scales = p + 192;
  const float d = f16_to_f32(read_u16(p + 208));
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l + 0] = d * float(int(signed8(scales[is + 0]))) * float(q1);
      y[l + 32] = d * float(int(signed8(scales[is + 2]))) * float(q2);
      y[l + 64] = d * float(int(signed8(scales[is + 4]))) * float(q3);
      y[l + 96] = d * float(int(signed8(scales[is + 6]))) * float(q4);
    }
    y += 128;
    ql += 64;
    qh += 32;
    scales += 8;
  }
}

void decode_q8_k(const uint8_t* p, float* y) {
  const uint32_t dbits = read_u32(p);
  const float d = f32_from_bits(dbits);
  const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
  for (int j = 0; j < 256; ++j) y[j] = d * float(qs[j]);
}

}  // namespace

bool gguf_reference_decoder_supported(uint32_t type_id) {
  return type_id == 0 || type_id == 1 || type_id == 30 || type_id == 2 || type_id == 3 || type_id == 6 ||
         type_id == 7 || type_id == 8 || (type_id >= 10 && type_id <= 15) || type_id == 20 || type_id == 23;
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
  std::vector<float> out(size_t{elements});
  size_t at = 0;

  for (uint64_t b = 0; b < blocks; ++b) {
    const uint8_t* p = data + b * info->type_size;
    switch (type_id) {
      case 8: {   // Q8_0: half d; int8 qs[32]
        const float d = f16_to_f32(read_u16(p));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        for (int i = 0; i < 32; ++i) out[at++] = d * float(qs[i]);
        break;
      }
      case 2: {   // Q4_0: half d; uint8 qs[16]; low nibbles first 16 values, high nibbles next 16
        const float d = f16_to_f32(read_u16(p + 0));
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) out[at++] = d * float(int(qs[j] & 0x0F) - 8);
        for (int j = 0; j < 16; ++j) out[at++] = d * float(int(qs[j] >> 4) - 8);
        break;
      }
      case 3: {   // Q4_1: half d; half m; uint8 qs[16]
        const float d = f16_to_f32(read_u16(p + 0));
        const float m = f16_to_f32(read_u16(p + 2));
        const uint8_t* qs = p + 4;
        for (int j = 0; j < 16; ++j) out[at++] = d * float(qs[j] & 0x0F) + m;
        for (int j = 0; j < 16; ++j) out[at++] = d * float(qs[j] >> 4) + m;
        break;
      }
      case 6: {   // Q5_0: half d; uint8 qh[4] (bit j = high bit of value j); uint8 qs[16]
        const float d = f16_to_f32(read_u16(p + 0));
        const uint32_t qh = read_u32(p + 2);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
          const int q = int(qs[j] & 0x0F) | int((qh >> j) & 1u) << 4;
          out[at++] = d * float(q - 16);
        }
        for (int j = 0; j < 16; ++j) {
          const int q = int(qs[j] >> 4) | int((qh >> (j + 16)) & 1u) << 4;
          out[at++] = d * float(q - 16);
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
          out[at++] = d * float(q) + m;
        }
        for (int j = 0; j < 16; ++j) {
          const int q = int(qs[j] >> 4) | int((qh >> (j + 16)) & 1u) << 4;
          out[at++] = d * float(q) + m;
        }
        break;
      }
      case 10: decode_q2_k(p, out.data() + at); at += 256; break;
      case 11: decode_q3_k(p, out.data() + at); at += 256; break;
      case 12: decode_q4_k(p, out.data() + at); at += 256; break;
      case 13: decode_q5_k(p, out.data() + at); at += 256; break;
      case 14: decode_q6_k(p, out.data() + at); at += 256; break;
      case 15: decode_q8_k(p, out.data() + at); at += 256; break;
      case 20: decode_iq4_nl(p, out.data() + at); at += 32; break;
      case 23: decode_iq4_xs(p, out.data() + at); at += 256; break;
      default: throw std::runtime_error("gguf decode: unreachable type");
    }
  }
  if (at != out.size()) throw std::logic_error("gguf decode: output element count mismatch");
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
