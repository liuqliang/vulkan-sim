#ifndef RTCORE_SIMPLIFIED_NUMERIC_POLICY_H
#define RTCORE_SIMPLIFIED_NUMERIC_POLICY_H
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace rtcore {
namespace custom_compute {
// M-only functional policy. The current candidate retains RTL timing.
inline bool simplified_numeric_enabled() {
  const char* p = std::getenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND");
  return p && std::strcmp(p, "simplified") == 0;
}
inline bool numeric_backend_valid() {
  const char* p = std::getenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND");
  return !p || !*p || std::strcmp(p, "rtl") == 0 ||
         std::strcmp(p, "simplified") == 0;
}
inline float simplified_inverse(float d) {
  // Zero directions are handled geometrically by slab; never evaluate 0*Inf.
  return d == 0.0f ? 0.0f : 1.0f / d;
}
}  // namespace custom_compute
}  // namespace rtcore
#endif
