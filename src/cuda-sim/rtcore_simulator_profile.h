#ifndef RTCORE_SIMULATOR_PROFILE_H
#define RTCORE_SIMULATOR_PROFILE_H

#include <cstdlib>
#include <cstring>

namespace rtcore {
namespace simulator_profile {

static const char kSelectorEnvironmentName[] =
    "VULKAN_SIM_RTCORE_SIMULATOR_PROFILE";

enum profile_kind {
  kProfileV04 = 0,
  kProfileV03,
  kProfileInvalid,
};

inline profile_kind parse_profile(const char *value) {
  if (value == NULL || value[0] == '\0' || std::strcmp(value, "v0.4") == 0 ||
      std::strcmp(value, "v04") == 0 || std::strcmp(value, "0.4") == 0) {
    return kProfileV04;
  }
  if (std::strcmp(value, "v0.3") == 0 || std::strcmp(value, "v03") == 0 ||
      std::strcmp(value, "0.3") == 0) {
    return kProfileV03;
  }
  return kProfileInvalid;
}

inline profile_kind process_profile() {
  static const profile_kind profile =
      parse_profile(std::getenv(kSelectorEnvironmentName));
  return profile;
}

inline const char *profile_name(profile_kind profile) {
  switch (profile) {
    case kProfileV04:
      return "v0.4";
    case kProfileV03:
      return "v0.3";
    case kProfileInvalid:
      return "invalid";
  }
  return "invalid";
}

inline bool is_v04() { return process_profile() == kProfileV04; }
inline bool is_v03() { return process_profile() == kProfileV03; }
inline bool is_valid() { return process_profile() != kProfileInvalid; }

inline bool production_gate_default_enabled(const char *name) {
  if (!is_v04() || name == NULL) return false;
  static const char *const gates[] = {
      "VULKAN_SIM_RTCORE_ABI_V04_SHADOW_PUBLICATION",
      "VULKAN_SIM_RTCORE_ABI_V04_SHADOW_CONSUMER",
      "VULKAN_SIM_RTCORE_ABI_V04_SHADOW_BOUNDARY_PUBLICATION",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_HANDOFF_PUBLICATION",
      "VULKAN_SIM_RTCORE_ABI_V04_TLAS_BINDING_ENFORCEMENT",
      "VULKAN_SIM_RTCORE_ABI_V04_SHADOW_SHADER_RETURN_PUBLICATION",
      "VULKAN_SIM_RTCORE_ABI_V04_SHADOW_SHADER_RETURN_CONSUMER",
      "VULKAN_SIM_RTCORE_ABI_V04_FUNCTIONAL_SHADER_RETURN_AUTHORITY",
      "VULKAN_SIM_RTCORE_ABI_V04_SHADER_BUILTIN_CONSUMER",
      "VULKAN_SIM_RTCORE_ABI_V04_CONTINUATION_LIFECYCLE",
      "VULKAN_SIM_RTCORE_ABI_V04_REQUEST_OWNER_BINDING",
      "VULKAN_SIM_RTCORE_ABI_V04_PRIVATE_FRONTIER_OWNER_LAYOUT",
      "VULKAN_SIM_RTCORE_ABI_V04_PRIVATE_FRONTIER_LIVE_INIT",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_NODE_CANDIDATE_KERNEL",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_NODE_CHILD_ROUTE_KERNEL",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_STACK_PUSH_REMAINDER_KERNEL",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_STACK_POP_NEXT_KERNEL",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_INSTANCE_ENTER_TRANSITION_KERNEL",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_INSTANCE_BOUNDARY_SEED",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_BLAS_DECODE_CONTEXT_BRIDGE",
      "VULKAN_SIM_RTCORE_ABI_V04_PRODUCER_BACKED_BLAS_ROOT_DESCRIPTOR",
      "VULKAN_SIM_RTCORE_ABI_V04_PRODUCER_BACKED_INSTANCE_BLAS_REFERENCE_TABLE",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_PRIMITIVE_CANDIDATE_KERNEL",
      "VULKAN_SIM_RTCORE_ABI_V04_TYPED_PROCEDURAL_BOUNDARY_SEED",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_NODE_TIMING_ROUTE",
      "VULKAN_SIM_RTCORE_ABI_V04_ROOT_NODE_READY_PACKET",
      "VULKAN_SIM_RTCORE_REPLAY_V04_LIVE_GLOBAL_MEMORY_ADAPTER",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_TIMING_DRIVER_CONTROL",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_SELECTED_FETCH_TRANSITION",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_STACK_OPERATION_INGRESS",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_STACK_PUSH_COMMIT",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_STACK_SPILL_RECOVERY",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_STACK_POP_NEXT_LOOP",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_STACK_EMPTY_FRONTIER",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_INSTANCE_RESTORE_PARENT",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_INSTANCE_ENTER_TRANSITION",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_PRIMITIVE_TIMING_ROUTE",
      "VULKAN_SIM_RTCORE_ABI_V04_NATIVE_BOUNDARY_COMPLETION",
      "VULKAN_SIM_RTCORE_ABI_V04_LIVE_STACK_TERMINAL_PUBLICATION",
      "VULKAN_SIM_RTCORE_ABI_V04_GENRT_SHORT_STACK_REPLAY",
      "VULKAN_SIM_RTCORE_REPLAY_CYCLE_HOOK",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_REQUEST_OFFER",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_L1D_CLIENT",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_RESPONSE_WAIT",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_ISSUE_BANDWIDTH_GATE",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_SAME_CYCLE_32B_MERGE",
      "VULKAN_SIM_RTCORE_REPLAY_EXPLICIT_SHARED_L1D_REQUEST_ARBITER_GATE",
      "VULKAN_SIM_RTCORE_V02_LSU_HANDOFF_WINDOW_SIDEBAND",
      "VULKAN_SIM_RTCORE_ISSUE_RESOURCE_BACKPRESSURE",
      "VULKAN_SIM_RTCORE_RESIDENT_WARP_CAPACITY_BACKPRESSURE",
  };
  for (const char *gate : gates) {
    if (std::strcmp(name, gate) == 0) return true;
  }
  return false;
}

inline bool gate_enabled(const char *name, bool fallback = false) {
  const char *value = name == NULL ? NULL : std::getenv(name);
  if (value != NULL && value[0] != '\0') {
    return std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "no") != 0 &&
           std::strcmp(value, "disabled") != 0;
  }
  return production_gate_default_enabled(name) || fallback;
}

}  // namespace simulator_profile
}  // namespace rtcore

#endif
