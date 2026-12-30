#pragma once
// GGUF container reader (item 4 of the more-models plan): header, metadata KV and tensor table only, with the
// source type's block arithmetic preserved. No weights are decoded or modified here.
//
// A GGUF tensor's exact route is decided from its ggml type: plain F32/F16/BF16 tensors can be read byte-for-byte;
// quantized types need an internal block descriptor and a kernel that implements the same arithmetic (a
// load-time "requantize to GPTQ" would be lossy and is never chosen by this header).
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mqb::loader {

enum class GgufValueType : uint32_t {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
};

struct GgufValue {
  GgufValueType type = GgufValueType::UINT8;
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0.0;
  bool b = false;
  std::string s;
  std::vector<GgufValue> a;

  std::optional<uint64_t> as_u64() const;
  std::optional<int64_t> as_i64() const;
  std::optional<std::string_view> as_string() const;
};

struct GgufTypeInfo {
  uint32_t id = 0;
  std::string_view name;
  uint32_t block_size = 0;        // elements per block
  uint32_t type_size = 0;         // bytes per block
};

// Known ggml tensor types (the names and block shapes used by llama.cpp GGUF). Unknown ids return null.
const GgufTypeInfo* gguf_type(uint32_t id);
const GgufTypeInfo* gguf_type_by_name(std::string_view name);

// What an exact load of a GGUF tensor would require.
enum class GgufExactRoute : uint8_t {
  PlainExact,       // F32/F16/BF16: source values can be read without changing arithmetic
  NeedsNativeBlock, // known ggml quantized type: requires an exact block descriptor and kernel
  Unsupported,      // unknown/unlisted tensor type
};
GgufExactRoute gguf_exact_route(uint32_t type_id);

struct GgufTensor {
  std::string name;
  std::vector<uint64_t> dims;   // as stored in the GGUF tensor table
  uint64_t elements = 0;
  uint32_t type_id = 0;
  std::string type_name;        // "UNKNOWN(<id>)" when the id is not in gguf_type()
  uint64_t offset = 0;          // relative to data_offset
  uint64_t bytes = 0;
  bool bytes_known = false;
  GgufExactRoute route = GgufExactRoute::Unsupported;
};

struct GgufHeader {
  uint32_t version = 0;
  uint64_t tensor_count = 0;
  uint64_t metadata_count = 0;
  uint32_t alignment = 32;
  uint64_t header_end = 0;      // first byte after the tensor table, before alignment padding
  uint64_t data_offset = 0;     // aligned start of tensor data
  uint64_t file_size = 0;
  std::map<std::string, GgufValue> metadata;
  std::vector<GgufTensor> tensors;

  const GgufValue* meta(std::string_view key) const;
  std::optional<std::string_view> architecture() const;
};

// Parses a GGUF header from memory. Throws std::runtime_error naming the offset and failure on malformed data.
GgufHeader parse_gguf(const uint8_t* data, size_t size, std::string_view source = "<gguf>");

// Opens `path`, maps it read-only and parses the header; the mapping is released before returning.
GgufHeader read_gguf_header(const std::string& path);

std::string_view gguf_value_type_name(GgufValueType t);
std::string_view gguf_route_name(GgufExactRoute r);

}  // namespace mqb::loader
