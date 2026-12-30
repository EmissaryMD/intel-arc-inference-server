// Host tests for exact GGUF block reference decoders: plain F32/F16/BF16 and Q8_0/Q4_0/Q4_1/Q5_0/Q5_1.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/loader/gguf_decode.h"

namespace {

using namespace mqb::loader;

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

void put16(std::vector<uint8_t>& v, uint16_t x) {
  v.push_back(uint8_t(x));
  v.push_back(uint8_t(x >> 8));
}
void put32(std::vector<uint8_t>& v, uint32_t x) {
  for (int i = 0; i < 4; ++i) v.push_back(uint8_t(x >> (8 * i)));
}

void test_plain() {
  {
    std::vector<uint8_t> b;
    put32(b, 0x3fc00000);   // 1.5f
    put32(b, 0xc0000000);   // -2.0f
    const auto y = decode_gguf_blocks_f32(0, b.data(), b.size(), 2);
    CHECK_NEAR(y[0], 1.5, 0.0);
    CHECK_NEAR(y[1], -2.0, 0.0);
  }
  {
    std::vector<uint8_t> b;
    put16(b, 0x3e00);   // f16 1.5
    put16(b, 0xc000);   // f16 -2.0
    put16(b, 0x0001);   // f16 subnormal 2^-24
    const auto y = decode_gguf_blocks_f32(1, b.data(), b.size(), 3);
    CHECK_NEAR(y[0], 1.5, 0.0);
    CHECK_NEAR(y[1], -2.0, 0.0);
    CHECK_NEAR(y[2], std::ldexp(1.0f, -24), 0.0);
  }
  {
    std::vector<uint8_t> b;
    put16(b, 0x3fc0);   // bf16 1.5
    put16(b, 0xc000);   // bf16 -2.0
    const auto y = decode_gguf_blocks_f32(30, b.data(), b.size(), 2);
    CHECK_NEAR(y[0], 1.5, 0.0);
    CHECK_NEAR(y[1], -2.0, 0.0);
  }
}

void test_q8_0() {
  std::vector<uint8_t> b;
  put16(b, 0x3800);   // d = 0.5
  for (int i = 0; i < 32; ++i) b.push_back(uint8_t(int8_t((i % 5) - 2)));   // -2,-1,0,1,2 cycle
  const auto y = decode_gguf_blocks_f32(8, b.data(), b.size(), 32);
  CHECK_EQ(y.size(), size_t(32));
  for (int i = 0; i < 32; ++i) CHECK_NEAR(y[i], 0.5f * float((i % 5) - 2), 0.0);
}

void test_q4_0_q4_1() {
  {
    std::vector<uint8_t> b;
    put16(b, 0x3800);   // d=0.5
    for (int j = 0; j < 16; ++j) b.push_back(0x87);   // low=7, high=8
    const auto y = decode_gguf_blocks_f32(2, b.data(), b.size(), 32);
    for (int j = 0; j < 16; ++j) CHECK_NEAR(y[j], 0.5f * float(7 - 8), 0.0);
    for (int j = 16; j < 32; ++j) CHECK_NEAR(y[j], 0.5f * float(8 - 8), 0.0);
  }
  {
    std::vector<uint8_t> b;
    put16(b, 0x3800);   // d=0.5
    put16(b, 0x3400);   // m=0.25
    for (int j = 0; j < 16; ++j) b.push_back(0x21);   // low=1, high=2
    const auto y = decode_gguf_blocks_f32(3, b.data(), b.size(), 32);
    for (int j = 0; j < 16; ++j) CHECK_NEAR(y[j], 0.5f * 1 + 0.25f, 0.0);
    for (int j = 16; j < 32; ++j) CHECK_NEAR(y[j], 0.5f * 2 + 0.25f, 0.0);
  }
}

void test_q5_0_q5_1() {
  {
    std::vector<uint8_t> b;
    put16(b, 0x3c00);   // d=1.0
    put32(b, 0x00010001);   // bit0 for low value0, bit16 for high value0
    for (int j = 0; j < 16; ++j) b.push_back(0);
    b[6] = 0x0F;   // j=0 low nibble 15 with bit0 -> 31
    const auto y = decode_gguf_blocks_f32(6, b.data(), b.size(), 32);
    CHECK_NEAR(y[0], 15.0, 0.0);   // (15|16)-16
    CHECK_NEAR(y[1], -16.0, 0.0);  // (0)-16
    CHECK_NEAR(y[16], 0.0, 0.0);   // (0|16)-16
    CHECK_NEAR(y[17], -16.0, 0.0);
  }
  {
    std::vector<uint8_t> b;
    put16(b, 0x3800);   // d=0.5
    put16(b, 0x3c00);   // m=1.0
    put32(b, 0x00010001);
    for (int j = 0; j < 16; ++j) b.push_back(0);
    b[8] = 0x0F;
    const auto y = decode_gguf_blocks_f32(7, b.data(), b.size(), 32);
    CHECK_NEAR(y[0], 0.5f * 31 + 1.0f, 0.0);
    CHECK_NEAR(y[1], 0.5f * 0 + 1.0f, 0.0);
    CHECK_NEAR(y[16], 0.5f * 16 + 1.0f, 0.0);
    CHECK_NEAR(y[17], 0.5f * 0 + 1.0f, 0.0);
  }
}

void test_tensor_bounds_and_errors() {
  CHECK(gguf_reference_decoder_supported(8));
  CHECK(!gguf_reference_decoder_supported(12));   // Q4_K has no reference decoder yet

  expect_throw("no exact reference decoder", [] {
    std::vector<uint8_t> b(144, 0);
    (void)decode_gguf_blocks_f32(12, b.data(), b.size(), 256);
  });
  expect_throw("not a multiple of block size", [] {
    std::vector<uint8_t> b(34, 0);
    (void)decode_gguf_blocks_f32(8, b.data(), b.size(), 31);
  });
  expect_throw("input shorter than 1 blocks of Q8_0", [] {
    std::vector<uint8_t> b(33, 0);
    (void)decode_gguf_blocks_f32(8, b.data(), b.size(), 32);
  });

  GgufHeader h;
  h.data_offset = 8;
  const std::vector<uint8_t> file(8 + 34, 0);
  GgufTensor t;
  t.name = "q";
  t.type_id = 8;
  t.elements = 32;
  t.bytes = 34;
  t.bytes_known = true;
  t.offset = 0;
  const auto y = decode_gguf_tensor_f32(h, file.data(), file.size(), t);
  CHECK_EQ(y.size(), size_t(32));
  t.offset = 1;
  expect_throw("payload past file end", [&] { (void)decode_gguf_tensor_f32(h, file.data(), file.size(), t); });
}

}  // namespace

int main() {
  test_plain();
  test_q8_0();
  test_q4_0_q4_1();
  test_q5_0_q5_1();
  test_tensor_bounds_and_errors();
  std::printf("gguf_decode_test: OK\n");
  return 0;
}
