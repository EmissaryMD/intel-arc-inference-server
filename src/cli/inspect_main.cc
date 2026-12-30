// b70-inspect: read a model descriptor and a checkpoint's headers, report tensor-role coverage and config
// agreement. No card, no tokenizer, no weight payload read (docs/22-model-descriptors.md).
#include <cstdio>
#include <exception>
#include <filesystem>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "model/descriptor/inspect.h"
#include "model/descriptor/schema.h"

namespace {

void usage() {
  std::print(stderr,
             "usage: b70-inspect --descriptor FILE SNAPSHOT [--json]\n"
             "  SNAPSHOT is a local snapshot directory or an <org>/<name> id in the local HF cache.\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::string descriptor_file, snapshot;
  bool json = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      usage();
      return 0;
    }
    if (arg == "--json") {
      json = true;
    } else if (arg == "--descriptor") {
      if (++i >= argc) {
        usage();
        return 2;
      }
      descriptor_file = argv[i];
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
  if (descriptor_file.empty() || snapshot.empty()) {
    usage();
    return 2;
  }
  try {
    const model::descriptor::Descriptor d = model::descriptor::read_file(descriptor_file);
    const model::descriptor::InspectionReport report = model::descriptor::inspect_snapshot(d, snapshot);
    std::print("{}", json ? report.render_json() : report.render_text());
    return report.ok() ? 0 : 1;
  } catch (const std::exception& e) {
    std::print(stderr, "b70-inspect: {}\n", e.what());
    return 2;
  }
}
