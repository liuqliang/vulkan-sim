#ifndef RTCORE_MEGAKERNEL_MODE_H
#define RTCORE_MEGAKERNEL_MODE_H

#include <stdint.h>
#include <string.h>

// Simulator-private wire values.  The detached continuation mode is named so
// callers can fail closed instead of silently running it as resident.
enum rtcore_megakernel_mode {
  RTCORE_RESIDENT_MEGAKERNEL = 0,
  RTCORE_CONTINUATION_MEGAKERNEL = 1
};

static inline int rtcore_megakernel_mode_valid(uint32_t mode) {
  return mode <= RTCORE_CONTINUATION_MEGAKERNEL;
}

static inline const char *rtcore_megakernel_mode_name(uint32_t mode) {
  switch (mode) {
    case RTCORE_RESIDENT_MEGAKERNEL:
      return "resident-megakernel";
    case RTCORE_CONTINUATION_MEGAKERNEL:
      return "continuation-megakernel";
    default:
      return "invalid";
  }
}

static inline int rtcore_parse_megakernel_mode(const char *name,
                                                uint32_t *out) {
  if (name == NULL || out == NULL) return 0;
  for (uint32_t mode = RTCORE_RESIDENT_MEGAKERNEL;
       mode <= RTCORE_CONTINUATION_MEGAKERNEL; ++mode) {
    if (strcmp(name, rtcore_megakernel_mode_name(mode)) == 0) {
      *out = mode;
      return 1;
    }
  }
  return 0;  // Do not modify the caller's output on a bad name.
}

#ifdef __cplusplus
namespace rtcore {
namespace megakernel {

enum class LaunchStatus {
  ok,
  invalid_mode,
  artifact_mismatch,
  contract_sealed,
  continuation_megakernel_unavailable
};

inline const char *status_name(LaunchStatus status) {
  switch (status) {
    case LaunchStatus::ok:
      return "ok";
    case LaunchStatus::invalid_mode:
      return "invalid_mode";
    case LaunchStatus::artifact_mismatch:
      return "artifact_mode_mismatch";
    case LaunchStatus::contract_sealed:
      return "kernel_contract_sealed";
    case LaunchStatus::continuation_megakernel_unavailable:
      return "continuation_megakernel_unavailable";
  }
  return "invalid_status";
}

// One immutable contract belongs to one launched kernel. This integration
// branch implements both named modes; no getenv(), last-launch variable or
// global setter may override the sealed per-kernel choice.
class KernelContract {
 public:
  KernelContract() : mode_(RTCORE_RESIDENT_MEGAKERNEL), sealed_(false) {}

  LaunchStatus configure(uint32_t requested, uint32_t compiled) {
    if (sealed_) return LaunchStatus::contract_sealed;
    if (!rtcore_megakernel_mode_valid(requested) ||
        !rtcore_megakernel_mode_valid(compiled)) {
      return LaunchStatus::invalid_mode;
    }
    if (requested != compiled) return LaunchStatus::artifact_mismatch;
    mode_ = requested;
    sealed_ = true;
    return LaunchStatus::ok;
  }

  void seal_default() { sealed_ = true; }
  uint32_t mode() const { return mode_; }
  bool sealed() const { return sealed_; }
  const char *name() const { return rtcore_megakernel_mode_name(mode_); }

  LaunchStatus launch_status() const {
    return rtcore_megakernel_mode_valid(mode_)
               ? LaunchStatus::ok
               : LaunchStatus::invalid_mode;
  }

 private:
  uint32_t mode_;
  bool sealed_;
};

}  // namespace megakernel
}  // namespace rtcore
#endif
#endif
