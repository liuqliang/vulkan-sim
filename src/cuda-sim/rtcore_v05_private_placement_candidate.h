#ifndef RTCORE_V05_PRIVATE_PLACEMENT_CANDIDATE_H
#define RTCORE_V05_PRIVATE_PLACEMENT_CANDIDATE_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "rtcore_v05_private_state_352_codec.h"
#include "rtcore_v05_request_owner_binding.h"

namespace rtcore {
namespace v05 {
namespace private_placement_candidate {

enum placement_kind {
  kPlacementShared = 0,
  kPlacementRtcoreSram = 1,
};

inline placement_kind placement() {
  static const placement_kind selected = []() {
    const char *value =
        std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT");
    if (value == NULL || value[0] == '\0' ||
        std::strcmp(value, "shared") == 0) {
      return kPlacementShared;
    }
    if (std::strcmp(value, "rtcore_sram") == 0) {
      return kPlacementRtcoreSram;
    }
    std::fprintf(stderr,
                 "GPGPU-Sim RTCORE_V05_PRIVATE_PLACEMENT_FAULT "
                 "value=%s expected=shared_or_rtcore_sram\n",
                 value);
    std::fflush(stderr);
    std::abort();
  }();
  return selected;
}

inline bool rtcore_sram_active() {
  return placement() == kPlacementRtcoreSram;
}

inline const char *placement_name() {
  return rtcore_sram_active() ? "rtcore_sram352" : "cta_shared352";
}

inline unsigned parse_positive_uint(const char *name,
                                    unsigned default_value) {
  const char *value = std::getenv(name);
  if (value == NULL || value[0] == '\0') return default_value;
  char *end = NULL;
  const unsigned long parsed = std::strtoul(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0 ||
      parsed > std::numeric_limits<unsigned>::max()) {
    std::fprintf(stderr,
                 "GPGPU-Sim RTCORE_V05_PRIVATE_SRAM_CONFIG_FAULT "
                 "field=%s value=%s\n",
                 name, value);
    std::fflush(stderr);
    std::abort();
  }
  return static_cast<unsigned>(parsed);
}

inline unsigned capacity_bytes() {
  static const unsigned configured = parse_positive_uint(
      "VULKAN_SIM_RTCORE_V05_PRIVATE_SRAM_CAPACITY_BYTES",
      private_state_352::kSlotBytes * request_owner::kRequestControlCapacity);
  return configured;
}

inline unsigned resident_charge_bytes(unsigned active_lane_count) {
  if (active_lane_count >
      std::numeric_limits<unsigned>::max() /
          private_state_352::kSlotBytes) {
    std::fprintf(stderr,
                 "GPGPU-Sim RTCORE_V05_PRIVATE_SRAM_CAPACITY_FAULT "
                 "active_lanes=%u fault=overflow\n",
                 active_lane_count);
    std::fflush(stderr);
    std::abort();
  }
  return active_lane_count * private_state_352::kSlotBytes;
}

}  // namespace private_placement_candidate
}  // namespace v05
}  // namespace rtcore

#endif
