#ifndef RTCORE_V05_STORAGE_PATH_GATE_H
#define RTCORE_V05_STORAGE_PATH_GATE_H

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "rtcore_v05_generation2.h"

namespace rtcore {
namespace v05 {
namespace storage_path_gate {

// V0.5 Generation-2 is the single production generation.  Placement selects
// one of two complete storage backends; it must never construct the retired
// Context192 + RTcore-SRAM352 migration combination.
enum path_kind {
  kSharedContext192Private352 = 0,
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
    const bool shared = placement == NULL || placement[0] == '\0' ||
                        std::strcmp(placement, "shared") == 0;
    const bool rtcore_sram = placement != NULL &&
                             std::strcmp(placement, "rtcore_sram") == 0;
    const char *context =
        std::getenv("VULKAN_SIM_RTCORE_V05_CONTEXT480_CANDIDATE");
    const char *private139 =
        std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE139_LIVE_CANDIDATE");
    if ((!shared && !rtcore_sram) || !generation2::enabled() ||
        !legacy_gate_matches(context, rtcore_sram) ||
        !legacy_gate_matches(private139, rtcore_sram)) {
      std::fprintf(stderr,
                   "GPGPU-Sim RTCORE_V05_STORAGE_PATH_FAULT "
                   "context480=%s private139=%s placement=%s "
                   "expected=shared_with_legacy_gates_0_or_"
                   "rtcore_sram_with_legacy_gates_1\n",
                   context == NULL ? "unset" : context,
                   private139 == NULL ? "unset" : private139,
                   placement == NULL ? "unset" : placement);
      std::fflush(stderr);
      std::abort();
    }
    return rtcore_sram ? kContext480Private139
                       : kSharedContext192Private352;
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
