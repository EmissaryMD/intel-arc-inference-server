// b70-inspect: read a model descriptor and a checkpoint's headers, report tensor-role coverage and config
// agreement. No card, no tokenizer, no weight payload read (docs/22-model-descriptors.md).
#include <cstdio>
#include <exception>
#include <filesystem>
#include <print>
#include <string>
#include <string_view>
#include <map>
#include <sstream>
#include <vector>

#include "model/descriptor/inspect.h"
#include "model/descriptor/suggest.h"
#include "model/precision/policy.h"
#include "mqb/loader/gguf.h"
#include "model/descriptor/schema.h"

namespace {

void usage() {
  std::print(stderr,
             "usage: b70-inspect --descriptor FILE SNAPSHOT [--precision-policy FILE] [--json]\n"
             "       b70-inspect --suggest SNAPSHOT\n"
             "       b70-inspect --suggest --gguf FILE\n"
             "       b70-inspect --gguf FILE [--descriptor FILE] [--json]\n"
             "  SNAPSHOT is a local snapshot directory or an <org>/<name> id in the local HF cache.\n");
}

std::string esc(std::string_view s) {
  std::string out;
  for (const char c : s) {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out += c;
  }
  return out;
}

std::string value_text(const mqb::loader::GgufValue& v) {
  using namespace mqb::loader;
  switch (v.type) {
    case GgufValueType::UINT8:
    case GgufValueType::UINT16:
    case GgufValueType::UINT32:
    case GgufValueType::UINT64: return std::to_string(v.u);
    case GgufValueType::INT8:
    case GgufValueType::INT16:
    case GgufValueType::INT32:
    case GgufValueType::INT64: return std::to_string(v.i);
    case GgufValueType::FLOAT32:
    case GgufValueType::FLOAT64: return std::format("{}", v.f);
    case GgufValueType::BOOL: return v.b ? "true" : "false";
    case GgufValueType::STRING: return v.s.size() > 80 ? v.s.substr(0, 77) + "..." : v.s;
    case GgufValueType::ARRAY:
      return std::format("[{} x {}]", v.a.size(), v.a.empty() ? "empty" : std::string(gguf_value_type_name(v.a[0].type)));
  }
  return "?";
}

int inspect_gguf(const std::string& path, bool json, const std::string& descriptor_file) {
  using namespace mqb::loader;
  if (!descriptor_file.empty()) {
    const model::descriptor::Descriptor d = model::descriptor::read_file(descriptor_file);
    const model::descriptor::GgufInspectionReport r = model::descriptor::inspect_gguf_with_descriptor(d, path);
    std::print("{}", json ? r.render_json() : r.render_text());
    return r.ok() ? 0 : 1;
  }
  const GgufHeader h = read_gguf_header(path);
  std::map<std::string, size_t> by_type;
  std::map<std::string, size_t> by_route;
  for (const GgufTensor& t : h.tensors) {
    by_type[t.type_name]++;
    by_route[std::string(gguf_route_name(t.route))]++;
  }
  if (json) {
    std::string out = "{\"gguf\":\"" + esc(path) + "\",\"version\":" + std::to_string(h.version) +
                      ",\"tensor_count\":" + std::to_string(h.tensors.size()) + ",\"metadata_count\":" +
                      std::to_string(h.metadata.size()) + ",\"alignment\":" + std::to_string(h.alignment) +
                      ",\"data_offset\":" + std::to_string(h.data_offset) + ",\"types\":{";
    size_t i = 0;
    for (const auto& [k, v] : by_type) out += (i++ ? "," : "") + std::string("\"") + esc(k) + "\":" + std::to_string(v);
    out += "},\"routes\":{";
    i = 0;
    for (const auto& [k, v] : by_route) out += (i++ ? "," : "") + std::string("\"") + esc(k) + "\":" + std::to_string(v);
    out += "},\"tensors\":[";
    for (size_t k = 0; k < h.tensors.size(); ++k) {
      const GgufTensor& t = h.tensors[k];
      out += k ? "," : "";
      out += "{\"name\":\"" + esc(t.name) + "\",\"type\":\"" + esc(t.type_name) + "\",\"route\":\"" +
             std::string(gguf_route_name(t.route)) + "\",\"elements\":" + std::to_string(t.elements) + "}";
    }
    out += "]}\n";
    std::print("{}", out);
    return 0;
  }
  std::print("gguf: {}\nversion: {}  tensors: {}  metadata: {}  alignment: {}  data offset: {}\n", path, h.version,
             h.tensors.size(), h.metadata.size(), h.alignment, h.data_offset);
  if (h.architecture()) std::print("architecture: {}\n", *h.architecture());
  std::print("metadata:\n");
  for (const auto& [key, v] : h.metadata)
    std::print("  {:<40} {:<10} {}\n", key, gguf_value_type_name(v.type), value_text(v));
  std::print("tensors by type:\n");
  for (const auto& [k, n] : by_type) {
    GgufExactRoute route = GgufExactRoute::Unsupported;
    for (const auto& t : h.tensors)
      if (t.type_name == k) { route = t.route; break; }
    std::print("  {:<16} {:>6}  {}\n", k, n, gguf_route_name(route));
  }
  std::print("exact routes:\n");
  for (const auto& [k, n] : by_route) std::print("  {:<20} {}\n", k, n);
  std::print("tensors:\n");
  for (const GgufTensor& t : h.tensors) {
    std::string dims;
    for (size_t d = 0; d < t.dims.size(); ++d) dims += std::format("{}{}", d ? "x" : "", t.dims[d]);
    std::print("  {:<52} {:<10} {:<12} {} bytes  [{}]\n", t.name, dims, t.type_name,
               t.bytes_known ? std::to_string(t.bytes) : std::string("?"), gguf_route_name(t.route));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string descriptor_file, snapshot, gguf_file, precision_file;
  bool json = false, suggest = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      usage();
      return 0;
    }
    if (arg == "--json") {
      json = true;
    } else if (arg == "--suggest") {
      suggest = true;
    } else if (arg == "--gguf") {
      if (++i >= argc) {
        usage();
        return 2;
      }
      gguf_file = argv[i];
    } else if (arg == "--descriptor") {
      if (++i >= argc) {
        usage();
        return 2;
      }
      descriptor_file = argv[i];
    } else if (arg == "--precision-policy") {
      if (++i >= argc) {
        usage();
        return 2;
      }
      precision_file = argv[i];
    } else if (!arg.empty() && arg.front() == '-') {
      std::print(stderr, "b70-inspect: unknown flag {}\n", arg);
      usage();
      return 2;
    } else if (snapshot.empty()) {
      snapshot = arg;
    } else {
      std::print(stderr, "b70-inspect: unexpected argument {}\n", arg);
      usage();
      return 2;
    }
  }
  if (suggest && (!descriptor_file.empty() || !precision_file.empty() || json)) {
    std::print(stderr, "b70-inspect: --suggest takes only SNAPSHOT or --gguf FILE\n");
    usage();
    return 2;
  }
  if (suggest && !snapshot.empty() && !gguf_file.empty()) {
    std::print(stderr, "b70-inspect: --suggest takes either SNAPSHOT or --gguf FILE, not both\n");
    usage();
    return 2;
  }
  if (!gguf_file.empty() && !suggest && (!snapshot.empty() || !precision_file.empty())) {
    std::print(stderr, "b70-inspect: --gguf takes no snapshot/policy (a --descriptor is allowed for role mapping)\n");
    usage();
    return 2;
  }
  if (suggest && snapshot.empty() && gguf_file.empty()) {
    usage();
    return 2;
  }
  if (gguf_file.empty() && !suggest && (descriptor_file.empty() || snapshot.empty())) {
    usage();
    return 2;
  }
  try {
    if (suggest) {
      const model::descriptor::DescriptorDraft draft =
          gguf_file.empty() ? model::descriptor::suggest_descriptor(snapshot)
                            : model::descriptor::suggest_descriptor_from_gguf(gguf_file);
      for (const auto& w : draft.warnings) std::print(stderr, "b70-inspect: warning: {}\n", w);
      std::print("{}", draft.jsonc);
      return 0;
    }
    if (!gguf_file.empty()) return inspect_gguf(gguf_file, json, descriptor_file);
    const model::descriptor::Descriptor d = model::descriptor::read_file(descriptor_file);
    const model::descriptor::InspectionReport report = model::descriptor::inspect_snapshot(d, snapshot);
    if (precision_file.empty()) {
      std::print("{}", json ? report.render_json() : report.render_text());
      return report.ok() ? 0 : 1;
    }
    const model::precision::PrecisionPolicy policy = model::precision::read_policy_file(precision_file);
    const model::precision::PrecisionResolution resolved = model::precision::resolve_precision(policy, report.mapping);
    if (json) {
      std::string combined = report.render_json();
      while (!combined.empty() && (combined.back() == '\n' || combined.back() == '\r')) combined.pop_back();
      if (!combined.empty() && combined.back() == '}') {
        combined.pop_back();
        combined += ",\"precision\":" + model::precision::render_precision_json(resolved) + "}\n";
      }
      std::print("{}", combined);
    } else {
      std::print("{}", report.render_text());
      std::print("\n{}", model::precision::render_precision_text(resolved));
    }
    return report.ok() && resolved.ok() ? 0 : 1;
  } catch (const std::exception& e) {
    std::print(stderr, "b70-inspect: {}\n", e.what());
    return 2;
  }
}
