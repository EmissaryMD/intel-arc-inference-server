#include "mqb/loader/gguf.h"

#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "mqb/loader/safetensors.h"

namespace mqb::loader {
namespace {

class Reader {
 public:
  Reader(const uint8_t* data, size_t size, std::string_view source) : data_(data), size_(size), source_(source) {}

  size_t pos() const { return pos_; }
  size_t left() const { return size_ - pos_; }
  [[noreturn]] void fail(const std::string& why) const {
    throw std::runtime_error(std::string(source_) + ": gguf at byte " + std::to_string(pos_) + ": " + why);
  }
  void need(size_t n) const {
    if (n > size_ - pos_) fail("unexpected end of file");
  }
  const uint8_t* take(size_t n) {
    need(n);
    const uint8_t* p = data_ + pos_;
    pos_ += n;
    return p;
  }
  uint8_t u8() { return *take(1); }
  uint16_t u16() {
    const uint8_t* p = take(2);
    return uint16_t(p[0]) | uint16_t(p[1]) << 8;
  }
  uint32_t u32() {
    const uint8_t* p = take(4);
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
  }
  uint64_t u64() {
    const uint8_t* p = take(8);
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
  }
  int8_t i8() { return int8_t(u8()); }
  int16_t i16() { return int16_t(u16()); }
  int32_t i32() { return int32_t(u32()); }
  int64_t i64() { return int64_t(u64()); }
  float f32() {
    const uint32_t bits = u32();
    float v = 0;
    std::memcpy(&v, &bits, 4);
    return v;
  }
  double f64() {
    const uint64_t bits = u64();
    double v = 0;
    std::memcpy(&v, &bits, 8);
    return v;
  }
  std::string str() {
    const uint64_t n = u64();
    if (n > left()) fail("string length " + std::to_string(n) + " past end of file");
    const uint8_t* p = take(size_t(n));
    return std::string(reinterpret_cast<const char*>(p), size_t(n));
  }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_ = 0;
  std::string_view source_;
};

GgufValue parse_typed(Reader& r, uint32_t type, uint32_t depth) {
  if (depth > 16) r.fail("metadata array nested too deeply");
  if (type > uint32_t(GgufValueType::FLOAT64)) r.fail("unknown metadata value type " + std::to_string(type));
  GgufValue v;
  v.type = GgufValueType(type);
  switch (v.type) {
    case GgufValueType::UINT8: v.u = r.u8(); break;
    case GgufValueType::INT8: v.i = r.i8(); break;
    case GgufValueType::UINT16: v.u = r.u16(); break;
    case GgufValueType::INT16: v.i = r.i16(); break;
    case GgufValueType::UINT32: v.u = r.u32(); break;
    case GgufValueType::INT32: v.i = r.i32(); break;
    case GgufValueType::FLOAT32: v.f = r.f32(); break;
    case GgufValueType::BOOL: {
      const uint8_t b = r.u8();
      if (b > 1) r.fail("BOOL metadata value is neither 0 nor 1");
      v.b = b != 0;
      break;
    }
    case GgufValueType::STRING: v.s = r.str(); break;
    case GgufValueType::ARRAY: {
      const uint32_t elem_type = r.u32();
      if (elem_type > uint32_t(GgufValueType::FLOAT64))
        r.fail("unknown metadata array element type " + std::to_string(elem_type));
      const uint64_t count = r.u64();
      // Every element takes at least one byte on disk; reject impossible counts before reserving.
      if (count > r.left()) r.fail("array length " + std::to_string(count) + " past end of file");
      v.a.reserve(size_t(count));
      for (uint64_t i = 0; i < count; ++i) v.a.push_back(parse_typed(r, elem_type, depth + 1));
      break;
    }
    case GgufValueType::UINT64: v.u = r.u64(); break;
    case GgufValueType::INT64: v.i = r.i64(); break;
    case GgufValueType::FLOAT64: v.f = r.f64(); break;
  }
  return v;
}

GgufValue parse_value(Reader& r, uint32_t depth) {
  return parse_typed(r, r.u32(), depth);
}

uint32_t alignment_of(const GgufHeader& h) {
  const auto it = h.metadata.find("general.alignment");
  if (it == h.metadata.end()) return 32;
  if (it->second.type != GgufValueType::UINT32 && it->second.type != GgufValueType::UINT64 &&
      it->second.type != GgufValueType::INT32 && it->second.type != GgufValueType::INT64)
    throw std::runtime_error("gguf: general.alignment is not an integer");
  const auto n = it->second.as_u64();
  if (!n || *n == 0 || *n > (1u << 20) || (*n & (*n - 1)) != 0)
    throw std::runtime_error("gguf: general.alignment must be a power of two up to 1 MiB");
  return uint32_t(*n);
}

}  // namespace

std::optional<uint64_t> GgufValue::as_u64() const {
  switch (type) {
    case GgufValueType::UINT8:
    case GgufValueType::UINT16:
    case GgufValueType::UINT32:
    case GgufValueType::UINT64: return u;
    case GgufValueType::INT8:
    case GgufValueType::INT16:
    case GgufValueType::INT32:
    case GgufValueType::INT64: return i >= 0 ? std::optional<uint64_t>(uint64_t(i)) : std::nullopt;
    default: return std::nullopt;
  }
}

std::optional<int64_t> GgufValue::as_i64() const {
  switch (type) {
    case GgufValueType::UINT8:
    case GgufValueType::UINT16:
    case GgufValueType::UINT32:
    case GgufValueType::UINT64:
      return u <= uint64_t(std::numeric_limits<int64_t>::max()) ? std::optional<int64_t>(int64_t(u)) : std::nullopt;
    case GgufValueType::INT8:
    case GgufValueType::INT16:
    case GgufValueType::INT32:
    case GgufValueType::INT64: return i;
    default: return std::nullopt;
  }
}

std::optional<std::string_view> GgufValue::as_string() const {
  if (type != GgufValueType::STRING) return std::nullopt;
  return s;
}

std::string_view gguf_value_type_name(GgufValueType t) {
  switch (t) {
    case GgufValueType::UINT8: return "UINT8";
    case GgufValueType::INT8: return "INT8";
    case GgufValueType::UINT16: return "UINT16";
    case GgufValueType::INT16: return "INT16";
    case GgufValueType::UINT32: return "UINT32";
    case GgufValueType::INT32: return "INT32";
    case GgufValueType::FLOAT32: return "FLOAT32";
    case GgufValueType::BOOL: return "BOOL";
    case GgufValueType::STRING: return "STRING";
    case GgufValueType::ARRAY: return "ARRAY";
    case GgufValueType::UINT64: return "UINT64";
    case GgufValueType::INT64: return "INT64";
    case GgufValueType::FLOAT64: return "FLOAT64";
  }
  return "UNKNOWN";
}

const GgufTypeInfo* gguf_type(uint32_t id) {
  static constexpr std::array<GgufTypeInfo, 29> kTypes{{
      {0, "F32", 1, 4},
      {1, "F16", 1, 2},
      {2, "Q4_0", 32, 18},
      {3, "Q4_1", 32, 20},
      {6, "Q5_0", 32, 22},
      {7, "Q5_1", 32, 24},
      {8, "Q8_0", 32, 34},
      {9, "Q8_1", 32, 36},
      {10, "Q2_K", 256, 84},
      {11, "Q3_K", 256, 110},
      {12, "Q4_K", 256, 144},
      {13, "Q5_K", 256, 176},
      {14, "Q6_K", 256, 210},
      {15, "Q8_K", 256, 292},
      {16, "IQ2_XXS", 256, 66},
      {17, "IQ2_XS", 256, 74},
      {18, "IQ3_XXS", 256, 98},
      {19, "IQ1_S", 256, 50},
      {20, "IQ4_NL", 32, 18},
      {21, "IQ3_S", 256, 110},
      {22, "IQ2_S", 256, 82},
      {23, "IQ4_XS", 256, 136},
      {24, "I8", 1, 1},
      {25, "I16", 1, 2},
      {26, "I32", 1, 4},
      {27, "I64", 1, 8},
      {28, "F64", 1, 8},
      {29, "IQ1_M", 256, 56},
      {30, "BF16", 1, 2},
  }};
  for (const GgufTypeInfo& t : kTypes)
    if (t.id == id) return &t;
  return nullptr;
}
const GgufTypeInfo* gguf_type_by_name(std::string_view name) {
  for (uint32_t id = 0; id <= 30; ++id)
    if (const GgufTypeInfo* t = gguf_type(id); t && t->name == name) return t;
  return nullptr;
}

GgufExactRoute gguf_exact_route(uint32_t type_id) {
  const GgufTypeInfo* t = gguf_type(type_id);
  if (!t) return GgufExactRoute::Unsupported;
  if (t->id == 0 || t->id == 1 || t->id == 30) return GgufExactRoute::PlainExact;   // F32, F16, BF16
  return GgufExactRoute::NeedsNativeBlock;
}

std::string_view gguf_route_name(GgufExactRoute r) {
  switch (r) {
    case GgufExactRoute::PlainExact: return "plain-exact";
    case GgufExactRoute::NeedsNativeBlock: return "needs-native-block";
    case GgufExactRoute::Unsupported: return "unsupported";
  }
  return "unsupported";
}

const GgufValue* GgufHeader::meta(std::string_view key) const {
  const auto it = metadata.find(std::string(key));
  return it == metadata.end() ? nullptr : &it->second;
}

std::optional<std::string_view> GgufHeader::architecture() const {
  if (const GgufValue* v = meta("general.architecture")) return v->as_string();
  return std::nullopt;
}

GgufHeader parse_gguf(const uint8_t* data, size_t size, std::string_view source) {
  Reader r(data, size, source);
  const uint8_t* magic = r.take(4);
  if (std::memcmp(magic, "GGUF", 4) != 0) r.fail("bad magic (expected GGUF)");
  GgufHeader h;
  h.version = r.u32();
  if (h.version < 2 || h.version > 3) r.fail("unsupported GGUF version " + std::to_string(h.version));
  h.tensor_count = r.u64();
  h.metadata_count = r.u64();
  // Each metadata entry takes at least a string length + type + key length; each tensor at least its name and
  // dims. Reject impossible counts before allocation.
  if (h.metadata_count > r.left() || h.tensor_count > r.left()) r.fail("tensor/metadata count past end of file");

  for (uint64_t i = 0; i < h.metadata_count; ++i) {
    const std::string key = r.str();
    if (key.empty()) r.fail("empty metadata key");
    if (h.metadata.contains(key)) r.fail("duplicate metadata key '" + key + "'");
    GgufValue value = parse_value(r, 0);
    h.metadata.emplace(key, std::move(value));
  }

  h.tensors.reserve(size_t(h.tensor_count));
  std::map<std::string, bool> names;
  for (uint64_t i = 0; i < h.tensor_count; ++i) {
    GgufTensor t;
    t.name = r.str();
    if (t.name.empty()) r.fail("empty tensor name");
    if (!names.emplace(t.name, true).second) r.fail("duplicate tensor name '" + t.name + "'");
    const uint32_t ndim = r.u32();
    if (ndim == 0 || ndim > 8) r.fail("tensor '" + t.name + "' has unsupported rank " + std::to_string(ndim));
    t.dims.reserve(ndim);
    uint64_t elems = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
      const uint64_t dim = r.u64();
      if (dim == 0) r.fail("tensor '" + t.name + "' has a zero dimension");
      if (elems > std::numeric_limits<uint64_t>::max() / dim) r.fail("tensor '" + t.name + "' element count overflows");
      elems *= dim;
      t.dims.push_back(dim);
    }
    t.elements = elems;
    t.type_id = r.u32();
    t.offset = r.u64();
    if (const GgufTypeInfo* info = gguf_type(t.type_id)) {
      t.type_name = std::string(info->name);
      const uint64_t blocks = (elems + info->block_size - 1) / info->block_size;
      if (blocks > std::numeric_limits<uint64_t>::max() / info->type_size)
        r.fail("tensor '" + t.name + "' byte size overflows");
      t.bytes = blocks * info->type_size;
      t.bytes_known = true;
      t.route = gguf_exact_route(t.type_id);
    } else {
      t.type_name = "UNKNOWN(" + std::to_string(t.type_id) + ")";
      t.route = GgufExactRoute::Unsupported;
    }
    h.tensors.push_back(std::move(t));
  }
  h.header_end = r.pos();
  h.alignment = alignment_of(h);

  const uint64_t rem = h.header_end % h.alignment;
  h.data_offset = h.header_end + (rem == 0 ? 0 : h.alignment - rem);
  h.file_size = size;
  if (h.data_offset > size) r.fail("data offset " + std::to_string(h.data_offset) + " past end of file");
  for (const GgufTensor& t : h.tensors) {
    if (!t.bytes_known) continue;
    if (t.offset > size - h.data_offset) r.fail("tensor '" + t.name + "' offset past end of file");
    if (t.bytes > size - h.data_offset - t.offset) r.fail("tensor '" + t.name + "' data past end of file");
  }
  return h;
}

GgufHeader read_gguf_header(const std::string& path) {
  const MappedFile file(path);
  return parse_gguf(file.data(), file.size(), path);
}

}  // namespace mqb::loader
