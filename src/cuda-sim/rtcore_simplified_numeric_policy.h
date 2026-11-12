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
// M-only architectural timing selection. Latencies are explicit experiment
// parameters, not defaults inferred from an unrelated RTL version.
inline bool full_pipeline_enabled() {
  const char* p = std::getenv("VULKAN_SIM_RTCORE_COMPUTE_TIMING");
  return p && std::strcmp(p, "pipeline") == 0;
}
inline unsigned pipeline_latency(bool triangle) {
  const char* p =
      std::getenv(triangle ? "VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY"
                           : "VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY");
  if (!p || !*p) return 0;
  unsigned n = 0;
  for (; *p; ++p) {
    if (*p < '0' || *p > '9') return 0;
    unsigned d = unsigned(*p - '0');
    if (n > (4095u - d) / 10u) return 0;
    n = n * 10u + d;
  }
  return n;
}
inline bool compute_timing_configuration_valid() {
  const char* p = std::getenv("VULKAN_SIM_RTCORE_COMPUTE_TIMING");
  if (!p || !*p || std::strcmp(p, "rtl") == 0) return true;
  return full_pipeline_enabled() && simplified_numeric_enabled() &&
         pipeline_latency(false) > 0 && pipeline_latency(true) > 0;
}
inline float simplified_inverse(float d) {
  // Zero directions are handled geometrically by slab; never evaluate 0*Inf.
  return d == 0.0f ? 0.0f : 1.0f / d;
}
}  // namespace custom_compute
}  // namespace rtcore
#endif
