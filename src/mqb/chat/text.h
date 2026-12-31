#pragma once
// White space at the ends of a model's text, as the call parsers read it, and what the models' chat templates take from
// Python: its white space, str.strip over UTF-8, the truth of a value.
#include <cstdint>
#include <string>

namespace mqb::chat {

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

inline std::string rtrim(const std::string& s) {
  size_t n = s.size();
  while (n > 0 && is_ws(s[n - 1])) --n;
  return s.substr(0, n);
}

inline std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && is_ws(s[b])) ++b;
  return rtrim(s.substr(b));
}

// Python's str.isspace() for one code point.
constexpr bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// The code point starting at byte i of valid UTF-8, and its length.
inline uint32_t code_at(const std::string& s, size_t i, size_t& len) {
  const auto b = [&](size_t k) { return uint32_t(uint8_t(s[i + k])); };
  const uint32_t c = b(0);
  if (c < 0x80) return len = 1, c;
  if (c < 0xE0) return len = 2, (c & 0x1F) << 6 | (b(1) & 0x3F);
  if (c < 0xF0) return len = 3, (c & 0x0F) << 12 | (b(1) & 0x3F) << 6 | (b(2) & 0x3F);
  return len = 4, (c & 0x07) << 18 | (b(1) & 0x3F) << 12 | (b(2) & 0x3F) << 6 | (b(3) & 0x3F);
}

inline std::string py_lstrip(const std::string& s) {
  size_t i = 0, len = 0;
  while (i < s.size() && py_space(code_at(s, i, len))) i += len;
  return s.substr(i);
}

inline std::string py_rstrip(const std::string& s) {
  size_t end = s.size();
  while (end > 0) {
    size_t start = end - 1, len = 0;
    while (start > 0 && (uint8_t(s[start]) & 0xC0) == 0x80) --start;
    if (!py_space(code_at(s, start, len))) break;
    end = start;
  }
  return s.substr(0, end);
}

// Python's bool() of a JSON value.
template <class Json>
bool truthy(const Json& v) {
  if (v.is_null()) return false;
  if (v.is_boolean()) return v.template get<bool>();
  if (v.is_number_unsigned()) return v.template get<uint64_t>() != 0;
  if (v.is_number_integer()) return v.template get<int64_t>() != 0;
  if (v.is_number()) return v.template get<double>() != 0.0;
  if (v.is_string()) return !v.template get_ref<const std::string&>().empty();
  return !v.empty();   // arrays, objects
}

}  // namespace mqb::chat
