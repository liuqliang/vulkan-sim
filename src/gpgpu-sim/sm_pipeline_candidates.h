// Simulator review candidates; unset preserves the current execution path.
// These flags are model configuration, not hardware fields or RT ABI selectors.
#ifndef SM_PIPELINE_CANDIDATES_H
#define SM_PIPELINE_CANDIDATES_H
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <limits>
namespace sm_pipeline_candidates {
inline bool selected(const char *name) {
  const char *value = std::getenv(name);
  return value && !std::strcmp(value, "1");
}
inline bool timing() {
  static const bool on = selected("VULKAN_SIM_SM_PIPELINE_TIMING_CANDIDATE");
  return on;
}
inline bool result_path() {
  static const bool on = selected("VULKAN_SIM_SM_RESULT_PATH_CANDIDATE");
  return on;
}
inline unsigned result_slots() {
  const char *s = std::getenv("VULKAN_SIM_SM_RESULT_SLOTS");
  if (!s) return 32;
  char *end = NULL; errno = 0;
  unsigned long n = std::strtoul(s, &end, 10);
  if (!*s || errno || *end || n < 1 || n > 4096) {
    std::fprintf(stderr, "SM_RESULT_CONFIG_ERROR: result slots must be 1..4096\n");
    std::abort();
  }
  return static_cast<unsigned>(n);
}
inline bool forwarding() {
  static const bool on = selected("VULKAN_SIM_SM_FORWARDING_CANDIDATE");
  return on;
}
inline bool rf_mapping() {
  static const bool on = selected("VULKAN_SIM_SM_RF_MAPPING_CANDIDATE");
  return on;
}
inline bool rf_observer() {
  static const bool on = selected("ISPASS_SM_RF_OBSERVER");
  return on;
}
inline bool rf_accounting() { return rf_mapping() || rf_observer(); }
inline unsigned forward_width() {
  const char *s = std::getenv("VULKAN_SIM_SM_FORWARD_OPERANDS");
  if (!s) return 3;
  char *end = NULL;
  errno = 0;
  unsigned long n = std::strtoul(s, &end, 10);
  if (!*s || errno || *end || n < 1 || n > 32) {
    std::fprintf(stderr, "SM_FORWARD_CONFIG_ERROR: operand width must be 1..32\n");
    std::abort();
  }
  return static_cast<unsigned>(n);
}
inline bool sp_partition() {
  static const bool on = selected("VULKAN_SIM_SM_SP_PARTITION_CANDIDATE");
  return on;
}
inline bool ffma_5060() {
  static const bool on = selected("VULKAN_SIM_SM_5060_FFMA_CANDIDATE");
  return on;
}
inline bool int_5060() {
  static const bool on = selected("VULKAN_SIM_SM_5060_INT_CANDIDATE");
  return on;
}
inline unsigned l1_hit_base_cycles(unsigned config_latency) {
  static const unsigned override_cycles = []() -> unsigned {
    const char *s = std::getenv("VULKAN_SIM_SM_5060_L1_HIT_BASE_CYCLES");
    if (!s || !*s) return 0;
    char *end = nullptr;
    errno = 0;
    const unsigned long cycles = std::strtoul(s, &end, 10);
    if (*s < '0' || *s > '9' || *end || errno || cycles == 0 ||
        cycles > std::numeric_limits<unsigned>::max()) {
      std::fprintf(stderr, "SM5060 L1: hit base cycles must be a positive unsigned integer\n");
      std::abort();
    }
    return static_cast<unsigned>(cycles);
  }();
  return override_cycles ? override_cycles : config_latency;
}
inline bool ffma_fused_rn() {
  static const bool on = selected("VULKAN_SIM_SM_FFMA_FUSED_RN_CANDIDATE");
  return on;
}
inline bool fma_mapping() {
  static const bool on = selected("VULKAN_SIM_SM_FMA_MAPPING_CANDIDATE") ||
                         timing() || sp_partition();
  return on;
}
}  // namespace sm_pipeline_candidates
#endif
