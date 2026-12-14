#ifndef SM_5060_FETCH_LAYOUT_H
#define SM_5060_FETCH_LAYOUT_H

#include <stdint.h>

#include <map>
#include <string>
#include <vector>
#include "../sm_5060_simt.h"

namespace sm_5060_fetch {
// Optional static PTX-to-machine layout for a named probe. No warp roles,
// dynamic branch decisions, issue dates, or hit/miss labels are inputs.
class instruction_layout {
 public:
  void load(const char *filename, unsigned warps);
  bool enabled() const { return !bases.empty(); }
  void bind(unsigned warp, const std::string &kernel, uint64_t start);
  uint64_t address(unsigned warp, uint64_t pc) const {
    return mapped(warp) ? at(warp, pc).address : pc;
  }
  unsigned span(unsigned warp, uint64_t pc, unsigned bytes) const {
    return mapped(warp) ? at(warp, pc).bytes : bytes;
  }
  sm_5060_simt::control control(unsigned warp, uint64_t pc) const {
    return mapped(warp) ? at(warp, pc).op : sm_5060_simt::control();
  }

 private:
  struct region {
    uint64_t address;
    unsigned bytes;
    sm_5060_simt::control op;
  };
  bool mapped(unsigned warp) const {
    return enabled() && bases.at(warp) != UINT64_MAX;
  }
  const region &at(unsigned warp, uint64_t pc) const;
  std::string symbol;
  std::vector<uint64_t> bases;
  std::map<uint64_t, region> code;
};
}  // namespace sm_5060_fetch
#endif
