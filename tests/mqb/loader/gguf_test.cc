// Host tests for the GGUF header parser: metadata value types, tensor table, ggml type metadata, bounds checks.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <unistd.h>

#include "check.h"
#include "mqb/loader/gguf.h"

namespace {

using namespace mqb::loader;

struct Bytes {
  std::vector<uint8_t> b;
  void u8(uint8_t v) { b.push_back(v); }
  void u16(uint16_t v) { for (int i = 0; i < 2; ++i) b.push_back(uint8_t(v >> (8 * i))); }
  void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i))); }
  void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i))); }
  void raw(const void* p, size_t n) {
    const auto* c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
  }
  void str(const std::string& s) {
    u64(s.size());
    raw(s.data(), s.size());
  }
  void meta_str(const std::string& key, const std::string& v) {
    str(key);
    u32(8);
    str(v);
  }
  void meta_u32(const std::string& key, uint32_t v) {
    str(key);
    u32(4);
    u32(v);
  }
};

struct TensorSpec {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type = 0;
  uint64_t offset = 0;
};

Bytes build_gguf(const std::vector<std::function<void(Bytes&)>>& metas, const std::vector<TensorSpec>& tensors,
                 uint32_t version = 3, uint32_t alignment = 32, bool append_data = true) {
  Bytes out;
  out.raw("GGUF", 4);
  out.u32(version);
  out.u64(tensors.size());
  out.u64(metas.size());
  for (const auto& m : metas) m(out);
  for (const auto& t : tensors) {
    out.str(t.name);
    out.u32(uint32_t(t.dims.size()));
    for (uint64_t d : t.dims) out.u64(d);
    out.u32(t.type);
    out.u64(t.offset);
  }
  if (append_data) {
    const size_t end = out.b.size();
    const size_t data = (end + alignment - 1) / alignment * alignment;
    out.b.resize(data, 0);
    // Enough bytes for the two tensors used by the tests: Q4_0 [64,32] = 1152 B and F32 [4] = 16 B.
    out.b.resize(data + 2048, 0);
  }
  return out;
}

Bytes standard_gguf(uint32_t second_type = 0, uint64_t second_offset = 1152) {
  return build_gguf(
      {
          [](Bytes& b) { b.meta_str("general.architecture", "tiny"); },
          [](Bytes& b) { b.meta_u32("general.alignment", 32); },
          [](Bytes& b) {
            b.str("general.tags");
            b.u32(9);          // ARRAY
            b.u32(8);          // STRING
            b.u64(2);
            b.str("alpha");
            b.str("beta");
          },
          [](Bytes& b) { b.meta_u32("tiny.block_count", 1); },
      },
      {
          {"blk.0.attn_q.weight", {64, 32}, 2, 0},                 // Q4_0
          {"blk.0.norm.weight", {4}, second_type, second_offset}, // F32 by default
      });
}

void expect_throw(const std::string& what, const std::function<void()>& fn) {
  bool thrown = false;
  try {
    fn();
  } catch (const std::exception& e) {
    thrown = true;
    const std::string msg = e.what();
    if (msg.find(what) == std::string::npos) {
      std::fprintf(stderr, "message '%s' does not contain '%s'\n", msg.c_str(), what.c_str());
      std::exit(1);
    }
  }
  CHECK(thrown);
}

void test_types() {
  CHECK(gguf_type(0) != nullptr && gguf_type(0)->name == "F32");
  CHECK(gguf_type(12) != nullptr && gguf_type(12)->name == "Q4_K");
  CHECK(gguf_type(12)->block_size == 256 && gguf_type(12)->type_size == 144);
  CHECK(gguf_type(30) != nullptr && gguf_type(30)->name == "BF16");
  CHECK(gguf_type(250) == nullptr);
  CHECK(gguf_exact_route(0) == GgufExactRoute::PlainExact);
  CHECK(gguf_exact_route(1) == GgufExactRoute::PlainExact);
  CHECK(gguf_exact_route(30) == GgufExactRoute::PlainExact);
  CHECK(gguf_exact_route(2) == GgufExactRoute::NeedsNativeBlock);
  CHECK(gguf_exact_route(12) == GgufExactRoute::NeedsNativeBlock);
  CHECK(gguf_exact_route(250) == GgufExactRoute::Unsupported);
}

void test_parse() {
  const Bytes file = standard_gguf();
  const GgufHeader h = parse_gguf(file.b.data(), file.b.size(), "standard.gguf");
  CHECK_EQ(h.version, uint32_t(3));
  CHECK_EQ(h.tensor_count, uint64_t(2));
  CHECK_EQ(h.metadata_count, uint64_t(4));
  CHECK_EQ(h.alignment, uint32_t(32));
  CHECK_EQ(h.file_size, uint64_t(file.b.size()));
  CHECK_EQ(h.data_offset, (h.header_end + h.alignment - 1) / h.alignment * h.alignment);
  CHECK(h.architecture().has_value());
  CHECK_EQ(h.architecture().value(), std::string_view("tiny"));
  const GgufValue* tags = h.meta("general.tags");
  CHECK(tags != nullptr && tags->type == GgufValueType::ARRAY);
  CHECK_EQ(tags->a.size(), size_t(2));
  CHECK_EQ(tags->a[0].s, std::string("alpha"));
  CHECK_EQ(tags->a[1].s, std::string("beta"));
  const GgufValue* blocks = h.meta("tiny.block_count");
  CHECK(blocks != nullptr);
  CHECK(blocks->as_u64().has_value() && *blocks->as_u64() == 1);

  CHECK_EQ(h.tensors.size(), size_t(2));
  const GgufTensor& q = h.tensors[0];
  CHECK_EQ(q.name, std::string("blk.0.attn_q.weight"));
  CHECK_EQ(q.dims.size(), size_t(2));
  CHECK_EQ(q.elements, uint64_t(2048));
  CHECK_EQ(q.type_id, uint32_t(2));
  CHECK_EQ(q.type_name, std::string("Q4_0"));
  CHECK(q.bytes_known);
  CHECK_EQ(q.bytes, uint64_t((2048 / 32) * 18));
  CHECK(q.route == GgufExactRoute::NeedsNativeBlock);
  CHECK_EQ(q.offset, uint64_t(0));
  const GgufTensor& f = h.tensors[1];
  CHECK_EQ(f.type_name, std::string("F32"));
  CHECK_EQ(f.bytes, uint64_t(16));
  CHECK(f.route == GgufExactRoute::PlainExact);

  // Unknown tensor type: header still parses, bytes unknown, no exact route, bounds not claimed.
  const Bytes unknown = standard_gguf(250, 0);
  const GgufHeader hu = parse_gguf(unknown.b.data(), unknown.b.size(), "unknown.gguf");
  CHECK_EQ(hu.tensors[1].type_name, std::string("UNKNOWN(250)"));
  CHECK(!hu.tensors[1].bytes_known);
  CHECK(hu.tensors[1].route == GgufExactRoute::Unsupported);

  // Version 2 also accepted; alignment defaults to 32 when metadata lacks general.alignment.
  const Bytes v2 = build_gguf({[](Bytes& b) { b.meta_str("general.architecture", "tiny"); }},
                              {{"t", {4}, 0, 0}}, 2, 32);
  const GgufHeader h2 = parse_gguf(v2.b.data(), v2.b.size());
  CHECK_EQ(h2.version, uint32_t(2));
  CHECK_EQ(h2.alignment, uint32_t(32));

  // Read from a file through the mmap reader.
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / ("b70_gguf_test_" + std::to_string(::getpid()) + ".gguf");
  {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(file.b.data()), std::streamsize(file.b.size()));
  }
  const GgufHeader hf = read_gguf_header(path.string());
  CHECK_EQ(hf.tensors.size(), size_t(2));
  CHECK_EQ(hf.metadata.size(), size_t(4));
  std::filesystem::remove(path);
}

void test_errors() {
  Bytes bad = standard_gguf();
  bad.b[0] = 'X';
  expect_throw("bad magic", [&] { (void)parse_gguf(bad.b.data(), bad.b.size()); });

  const Bytes v1 = build_gguf({}, {{"t", {4}, 0, 0}}, 1);
  expect_throw("unsupported GGUF version 1", [&] { (void)parse_gguf(v1.b.data(), v1.b.size()); });

  const Bytes truncated = standard_gguf();
  expect_throw("unexpected end of file",
               [&] { (void)parse_gguf(truncated.b.data(), std::min<size_t>(100, truncated.b.size())); });

  // Duplicate tensor name.
  expect_throw("duplicate tensor name", [&] {
    const Bytes b = build_gguf({}, {{"t", {4}, 0, 0}, {"t", {4}, 0, 0}});
    (void)parse_gguf(b.b.data(), b.b.size());
  });
  // Duplicate metadata key.
  expect_throw("duplicate metadata key", [&] {
    const Bytes b = build_gguf({[](Bytes& x) { x.meta_u32("k", 1); }, [](Bytes& x) { x.meta_u32("k", 2); }}, {});
    (void)parse_gguf(b.b.data(), b.b.size());
  });
  // Zero dimension.
  expect_throw("zero dimension", [&] {
    const Bytes b = build_gguf({}, {{"t", {0, 4}, 0, 0}});
    (void)parse_gguf(b.b.data(), b.b.size());
  });
  // Tensor data past the end of the file: Q4_0 [64,32] needs 1152 bytes, give only 200 data bytes.
  expect_throw("data past end of file", [&] {
    Bytes b = build_gguf({}, {{"t", {64, 32}, 2, 0}});
    const size_t end = b.b.size();
    const size_t keep = end - 2048 + 200;
    b.b.resize(keep);
    (void)parse_gguf(b.b.data(), b.b.size());
  });
  // Alignment not a power of two.
  expect_throw("general.alignment must be a power of two", [&] {
    const Bytes b = build_gguf({[](Bytes& x) { x.meta_u32("general.alignment", 30); }}, {{"t", {4}, 0, 0}});
    (void)parse_gguf(b.b.data(), b.b.size());
  });
  // Array count impossible; value type must be ARRAY and string element type.
  expect_throw("array length", [&] {
    const Bytes b = build_gguf({[](Bytes& x) {
                                  x.str("a");
                                  x.u32(9);
                                  x.u32(8);
                                  x.u64(1000000);
                                }},
                               {});
    (void)parse_gguf(b.b.data(), b.b.size());
  });
}

}  // namespace

int main() {
  test_types();
  test_parse();
  test_errors();
  std::printf("gguf_test: OK\n");
  return 0;
}
