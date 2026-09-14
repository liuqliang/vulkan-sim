#ifndef RTCORE_V05_STORAGE_PATH_GATE_H
#define RTCORE_V05_STORAGE_PATH_GATE_H

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "rtcore_v05_generation2.h"

namespace rtcore {
namespace v05 {
namespace storage_path_gate {

// This selects the layout bring-up path, not architecture acceptance. The
// candidate still has legacy timing dependencies until its producer and
// consumer migration is complete.
enum path_kind {
  kExistingPath = 0,
  kContext480Private139Bringup = 1,
};

inline path_kind selected() {
  static const path_kind path = []() {
    const char *context =
        std::getenv("VULKAN_SIM_RTCORE_V05_CONTEXT480_CANDIDATE");
    if (context == NULL || context[0] == '\0' ||
        std::strcmp(context, "0") == 0) {
      return kExistingPath;
    }
    const char *private139 =
        std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE139_LIVE_CANDIDATE");
    const char *placement =
        std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT");
    if (std::strcmp(context, "1") != 0 ||
        !generation2::enabled() || private139 == NULL ||
        std::strcmp(private139, "1") != 0 || placement == NULL ||
        std::strcmp(placement, "rtcore_sram") != 0) {
      std::fprintf(stderr,
                   "GPGPU-Sim RTCORE_V05_STORAGE_PATH_FAULT "
                   "context480=%s private139=%s placement=%s "
                   "expected=context480_1_private139_1_rtcore_sram\n",
                   context, private139 == NULL ? "unset" : private139,
                   placement == NULL ? "unset" : placement);
      std::fflush(stderr);
      std::abort();
    }
    return kContext480Private139Bringup;
  }();
  return path;
}

inline bool context480_private139_bringup_active() {
  return selected() == kContext480Private139Bringup;
}

}  // namespace storage_path_gate
}  // namespace v05
}  // namespace rtcore

#endif
