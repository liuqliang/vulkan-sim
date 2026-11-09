// Simulator review candidates; unset preserves the current execution path.
// These flags are model configuration, not hardware fields or RT ABI selectors.
#ifndef SM_PIPELINE_CANDIDATES_H
#define SM_PIPELINE_CANDIDATES_H
#include <cstdlib>
#include <cstring>
namespace sm_pipeline_candidates {
inline bool selected(const char *name) {
  const char *value = std::getenv(name);
  return value && !std::strcmp(value, "1");
}
inline bool timing() {
  static const bool on = selected("VULKAN_SIM_SM_PIPELINE_TIMING_CANDIDATE");
  return on;
}
inline bool sp_partition() {
  static const bool on = selected("VULKAN_SIM_SM_SP_PARTITION_CANDIDATE");
  return on;
}
inline bool fma_mapping() {
  static const bool on = selected("VULKAN_SIM_SM_FMA_MAPPING_CANDIDATE") ||
                         timing() || sp_partition();
  return on;
}
}  // namespace sm_pipeline_candidates
#endif
