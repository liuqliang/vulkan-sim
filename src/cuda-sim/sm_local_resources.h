// Simulator V/O helpers: no hardware fields or additional timed operations.
#ifndef SM_LOCAL_RESOURCES_H
#define SM_LOCAL_RESOURCES_H
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace sm_local_resources {
inline bool audit_enabled() {
  const char *value = std::getenv("VULKAN_SIM_SM_LOCAL_AUDIT");
  return value && !std::strcmp(value, "1");
}
inline bool capacity_check_enabled() {
  const char *value = std::getenv("VULKAN_SIM_SM_CALLER_SAVE");
  return value && !std::strcmp(value, "1");
}
// Validate before either stack mutation or backing allocation. Subtractions
// avoid wraparound even for malformed frames; caller is zero for root entry.
inline bool frame_fits(uint64_t base, uint64_t caller, uint64_t callee,
                       uint64_t capacity) {
  return base <= capacity && caller <= capacity - base &&
         callee <= capacity - base - caller;
}
}  // namespace sm_local_resources
#endif
