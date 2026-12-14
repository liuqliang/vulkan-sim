#include "sm_5060_fetch_layout.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace sm_5060_fetch {

void instruction_layout::load(const char *filename, unsigned warps) {
  std::ifstream in(filename);
  std::string line;
  if (!std::getline(in, symbol) || symbol.empty()) {
    std::fprintf(stderr, "Invalid instruction layout header in %s\n", filename);
    std::abort();
  }
  while (std::getline(in, line)) {
    std::istringstream row(line);
    uint64_t offset, address;
    unsigned bytes;
    std::string extra;
    sm_5060_simt::control op;
    bool valid = bool(row >> std::hex >> offset >> address >> bytes);
    if (valid && (row >> extra)) {
      using sm_5060_simt::marker;
      if (extra == "branch") op.kind = marker::branch;
      if (extra == "fallthrough_sync") op.kind = marker::fallthrough_sync;
      if (extra == "join_sync") op.kind = marker::join_sync;
      valid = op.kind != marker::none && (row >> std::dec >> op.wait) &&
              op.wait >= 1 && op.wait <= 15 && !(row >> extra);
    }
    if (!valid ||
        address % 16 || bytes % 16 || bytes > 128 ||
        !code.emplace(offset, region{address, bytes, op}).second) {
      std::fprintf(stderr, "Invalid instruction layout entry in %s: %s\n",
                   filename, line.c_str());
      std::abort();
    }
  }
  if (!code.count(0)) {
    std::fprintf(stderr, "Missing entry PC in %s\n", filename);
    std::abort();
  }
  bases.assign(warps, UINT64_MAX);
}

void instruction_layout::bind(unsigned warp, const std::string &kernel,
                              uint64_t start) {
  bases.at(warp) = kernel == symbol ? start : UINT64_MAX;
}

const instruction_layout::region &instruction_layout::at(unsigned warp,
                                                         uint64_t pc) const {
  const uint64_t offset = pc - bases.at(warp);
  const auto it = code.find(offset);
  if (it == code.end()) {
    std::fprintf(stderr, "Missing instruction layout for %s PTX +0x%llx\n",
                 symbol.c_str(), (unsigned long long)offset);
    std::abort();
  }
  return it->second;
}

}  // namespace sm_5060_fetch
