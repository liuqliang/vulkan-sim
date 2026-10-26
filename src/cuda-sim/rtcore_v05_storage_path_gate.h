#ifndef RTCORE_V05_STORAGE_PATH_GATE_H
#define RTCORE_V05_STORAGE_PATH_GATE_H

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "rtcore_v05_generation2.h"

namespace rtcore {
namespace v05 {
namespace storage_path_gate {

// Context480 + Private139 is the only runtime layout (2026-10-26).
// Old selectors are consistency assertions, never a fallback to Shared352.
enum path_kind {
  kContext480Private139 = 1,
};

inline bool legacy_gate_matches(const char *value, bool expected) {
  if (value == NULL || value[0] == '\0') return true;
  if (std::strcmp(value, expected ? "1" : "0") == 0) return true;
  return false;
}

inline path_kind selected() {
  static const path_kind path = []() {
    const char *placement =
        std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT");
    const bool rtcore_sram = placement == NULL || placement[0] == '\0' ||
                             std::strcmp(placement, "rtcore_sram") == 0;
    const char *context =
        std::getenv("VULKAN_SIM_RTCORE_V05_CONTEXT480_CANDIDATE");
    const char *private139 =
        std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE139_LIVE_CANDIDATE");
    if (!rtcore_sram || !generation2::enabled() ||
        !legacy_gate_matches(context, rtcore_sram) ||
        !legacy_gate_matches(private139, rtcore_sram)) {
      std::fprintf(stderr,
                   "GPGPU-Sim RTCORE_V05_STORAGE_PATH_FAULT "
                   "context480=%s private139=%s placement=%s "
                   "expected=rtcore_sram_only_with_legacy_gates_1 "
                   "retired=Context192_Shared352\n",
                   context == NULL ? "unset" : context,
                   private139 == NULL ? "unset" : private139,
                   placement == NULL ? "unset" : placement);
      std::fflush(stderr);
      std::abort();
    }
    return kContext480Private139;
  }();
  return path;
}

inline bool context480_private139_bringup_active() {
  return selected() == kContext480Private139;
}

}  // namespace storage_path_gate
}  // namespace v05
}  // namespace rtcore

#endif
