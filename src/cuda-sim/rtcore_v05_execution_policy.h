#ifndef RTCORE_V05_EXECUTION_POLICY_H
#define RTCORE_V05_EXECUTION_POLICY_H

#include <cstdlib>
#include <cstring>

namespace rtcore {
namespace v05 {
namespace execution_policy {

enum kind {
  kTiming = 0,
  kFunctionalFast,
  kInvalid,
};

struct configuration_v0 {
  kind policy;
  bool ptx_functional;
  bool detailed_observation;
};

inline bool canonical_true(const char *value) {
  return value != NULL &&
         (std::strcmp(value, "1") == 0 ||
          std::strcmp(value, "true") == 0 ||
          std::strcmp(value, "on") == 0 ||
          std::strcmp(value, "yes") == 0);
}

inline const configuration_v0 &configuration() {
  static const configuration_v0 value = []() {
    configuration_v0 config = {};
    const char *policy =
        std::getenv("VULKAN_SIM_RTCORE_V05_EXECUTION_POLICY");
    if (policy == NULL || *policy == '\0' ||
        std::strcmp(policy, "timing") == 0) {
      config.policy = kTiming;
    } else if (std::strcmp(policy, "functional_fast") == 0) {
      config.policy = kFunctionalFast;
    } else {
      config.policy = kInvalid;
    }
    config.ptx_functional =
        canonical_true(std::getenv("PTX_SIM_MODE_FUNC"));
    config.detailed_observation =
        config.policy != kFunctionalFast ||
        canonical_true(std::getenv(
            "VULKAN_SIM_RTCORE_V05_FUNCTIONAL_DETAILED_OBSERVATION"));
    return config;
  }();
  return value;
}

inline bool valid() {
  const configuration_v0 &config = configuration();
  return config.policy != kInvalid &&
         (config.policy != kFunctionalFast || config.ptx_functional);
}

inline bool functional_fast() {
  return configuration().policy == kFunctionalFast;
}

inline bool detailed_observation() {
  return configuration().detailed_observation;
}

// V/O only: legacy traversal is an optional differential reference, not
// the functional oracle for the custom RTcore. This does not disable custom
// kernel status checks, protocol validation, or resource conservation.
inline bool legacy_differential_audit() {
  static const bool enabled = canonical_true(
      std::getenv("VULKAN_SIM_RTCORE_LEGACY_DIFFERENTIAL_AUDIT"));
  return enabled && detailed_observation();
}

inline const char *name() {
  switch (configuration().policy) {
    case kTiming:
      return "timing";
    case kFunctionalFast:
      return "functional_fast";
    case kInvalid:
      return "invalid";
  }
  return "invalid";
}

}  // namespace execution_policy
}  // namespace v05
}  // namespace rtcore

#endif
