#ifndef RTCORE_SIMULATOR_PROFILE_H
#define RTCORE_SIMULATOR_PROFILE_H

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace rtcore {
namespace simulator_profile {

static const char kSelectorEnvironmentName[] =
    "VULKAN_SIM_RTCORE_SIMULATOR_PROFILE";

enum profile_kind {
  kProfileV05 = 0,
  kProfileV04,
  kProfileV03,
  kProfileInvalid,
};

inline profile_kind parse_profile(const char *value) {
  if (value == NULL || value[0] == '\0' || std::strcmp(value, "v0.5") == 0 ||
      std::strcmp(value, "v05") == 0 || std::strcmp(value, "0.5") == 0) {
    return kProfileV05;
  }
  if (std::strcmp(value, "v0.4") == 0 || std::strcmp(value, "v04") == 0 ||
      std::strcmp(value, "0.4") == 0) {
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
    case kProfileV05:
      return "v0.5";
    case kProfileV04:
      return "v0.4";
    case kProfileV03:
      return "v0.3";
    case kProfileInvalid:
      return "invalid";
  }
  return "invalid";
}

inline bool is_v05() { return process_profile() == kProfileV05; }
inline bool is_v04() { return process_profile() == kProfileV04; }
inline bool is_v03() { return process_profile() == kProfileV03; }
inline bool is_valid() { return process_profile() != kProfileInvalid; }
inline bool uses_v04_public_abi() { return is_v05() || is_v04(); }
inline bool uses_traverse_hard_operations() {
  return uses_v04_public_abi();
}

static const char kProfileV05Id[] =
    "RTCORE_SIMULATOR_V05_KHR_CONTINUATION_CCS32_DUAL_ADDRESS";
static const char kProfileV05Version[] = "0.5.0";
static const unsigned kProfileV05SmResidentWarps = 32;
static const unsigned kProfileV05CcsRowsPerSm = 32;
static const unsigned kProfileV05SubmittedResidentHeaders = 32;
static const unsigned kProfileV05RequestControlLaneEntries = 256;
static const unsigned kProfileV05ContinuationStackBytesPerLane = 4096;
static const char kV05BackendAttributionComputeX2EnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_BACKEND_ATTRIBUTION_COMPUTE_X2";
static const char kV05BackendAttributionMemoryFrontendX2EnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_BACKEND_ATTRIBUTION_MEMORY_FRONTEND_X2";
static const char kV05BackendAttributionLogEnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_BACKEND_ATTRIBUTION_LOG";
static const char kV05DisjointPipelineTimingCandidateEnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_DISJOINT_PIPELINE_TIMING_CANDIDATE";

inline bool gate_value_is_disabled(const char *value) {
  return value != NULL &&
         (std::strcmp(value, "0") == 0 ||
          std::strcmp(value, "false") == 0 ||
          std::strcmp(value, "off") == 0 ||
          std::strcmp(value, "no") == 0 ||
          std::strcmp(value, "disabled") == 0);
}

inline bool gate_value_is_enabled(const char *value) {
  return value != NULL &&
         (std::strcmp(value, "1") == 0 ||
          std::strcmp(value, "true") == 0 ||
          std::strcmp(value, "on") == 0 ||
          std::strcmp(value, "yes") == 0 ||
          std::strcmp(value, "enabled") == 0);
}

inline bool gate_value_is_boolean(const char *value) {
  return value == NULL || value[0] == '\0' || gate_value_is_disabled(value) ||
         gate_value_is_enabled(value);
}

inline bool v05_backend_attribution_configuration_valid() {
  const char *compute =
      std::getenv(kV05BackendAttributionComputeX2EnvironmentName);
  const char *memory =
      std::getenv(kV05BackendAttributionMemoryFrontendX2EnvironmentName);
  const bool present = (compute != NULL && compute[0] != '\0') ||
                       (memory != NULL && memory[0] != '\0');
  if (!present) return true;
  return is_v05() && gate_value_is_boolean(compute) &&
         gate_value_is_boolean(memory);
}

inline bool v05_backend_attribution_compute_x2_enabled() {
  return is_v05() && gate_value_is_enabled(
                         std::getenv(
                             kV05BackendAttributionComputeX2EnvironmentName));
}

inline bool v05_backend_attribution_memory_frontend_x2_enabled() {
  return is_v05() &&
         gate_value_is_enabled(std::getenv(
             kV05BackendAttributionMemoryFrontendX2EnvironmentName));
}

inline bool v05_backend_attribution_log_enabled() {
  return is_v05() && gate_value_is_enabled(
                         std::getenv(kV05BackendAttributionLogEnvironmentName));
}

inline unsigned v05_backend_attribution_compute_scale(unsigned value) {
  return v05_backend_attribution_compute_x2_enabled() ? value * 2u : value;
}

inline unsigned v05_backend_attribution_memory_frontend_scale(
    unsigned value) {
  return v05_backend_attribution_memory_frontend_x2_enabled() ? value * 2u
                                                               : value;
}

inline bool v05_disjoint_pipeline_timing_candidate_enabled() {
  return is_v05() &&
         gate_value_is_enabled(std::getenv(
             kV05DisjointPipelineTimingCandidateEnvironmentName));
}

inline bool v05_disjoint_pipeline_timing_candidate_configuration_valid() {
  const char *value = std::getenv(
      kV05DisjointPipelineTimingCandidateEnvironmentName);
  if (value == NULL || value[0] == '\0') return true;
  if (!is_v05() || !gate_value_is_boolean(value)) return false;
  if (!gate_value_is_enabled(value)) return true;
  return !v05_backend_attribution_compute_x2_enabled() &&
         !v05_backend_attribution_memory_frontend_x2_enabled();
}

inline const char *const *v04_production_gates(std::size_t *count) {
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
      "VULKAN_SIM_RTCORE_RESIDENT_WARP_CAPACITY_BACKPRESSURE",
  };
  if (count != NULL) *count = sizeof(gates) / sizeof(gates[0]);
  return gates;
}

inline bool v04_production_gate(const char *name) {
  if (name == NULL) return false;
  std::size_t count = 0;
  const char *const *gates = v04_production_gates(&count);
  for (std::size_t index = 0; index < count; ++index) {
    if (std::strcmp(name, gates[index]) == 0) return true;
  }
  return false;
}

inline const char *const *v05_exclusive_gates(std::size_t *count) {
  static const char *const gates[] = {
      "VULKAN_SIM_RTCORE_MEGAKERNEL_CONTINUATION_STACK",
      "VULKAN_SIM_RTCORE_V05_DUAL_ADDRESS_SM_INIT_ADMISSION",
      "VULKAN_SIM_RTCORE_V04_ELASTIC_SUBMITTED_WARP_RESIDENCY",
      "VULKAN_SIM_RTCORE_ABI_V04_CONTROL_FIRST_ROOT_SCHEDULER",
      "VULKAN_SIM_RTCORE_V04_INTERNAL_RESOURCE_SCALE2",
  };
  if (count != NULL) *count = sizeof(gates) / sizeof(gates[0]);
  return gates;
}

inline bool v05_exclusive_gate(const char *name) {
  if (name == NULL) return false;
  std::size_t count = 0;
  const char *const *gates = v05_exclusive_gates(&count);
  for (std::size_t index = 0; index < count; ++index) {
    if (std::strcmp(name, gates[index]) == 0) return true;
  }
  return false;
}

inline bool v05_requires_gate(const char *name) {
  return v04_production_gate(name) || v05_exclusive_gate(name);
}

inline bool legacy_symbolic_submit_capacity_profile() {
  return is_v04() || is_v03();
}

inline bool legacy_symbolic_submit_capacity_gate(const char *name) {
  return name != NULL &&
         std::strcmp(name,
                     "VULKAN_SIM_RTCORE_ISSUE_RESOURCE_BACKPRESSURE") == 0;
}

inline bool v05_legacy_admission_override_present() {
  static const char *const names[] = {
      // V0.3/V0.4 symbolic submit-capacity experiments.
      "VULKAN_SIM_RTCORE_ISSUE_RESOURCE_BACKPRESSURE",
      "VULKAN_SIM_RTCORE_TOKEN_BACKPRESSURE",
      "VULKAN_SIM_RTCORE_SHARED_MEMORY_BYTES",
      "VULKAN_SIM_RTCORE_MAX_RESIDENT_WARPS",
      "VULKAN_SIM_RTCORE_RT_TOKENS",
      "VULKAN_SIM_RTCORE_TRAVERSAL_STACK_ENTRIES",
      "VULKAN_SIM_RTCORE_TRAVERSAL_STACK_ENTRIES_TOTAL",
      "VULKAN_SIM_RTCORE_REPLAY_WARP_ADMISSION_BUDGET",
      "VULKAN_SIM_RTCORE_REPLAY_WARP_COMPLETION_ENTRY_CAPACITY",
      // Explicit V0.4 handoff/private placement experiments.  These remain
      // selectable under V0.4, but their synthetic Shared capacity/backend
      // must not become an additional admission resource in stable V0.5.
      "VULKAN_SIM_RTCORE_REPLAY_V04_HANDOFF_STORAGE_PROFILE",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIVATE_PLACEMENT_PROFILE",
      "VULKAN_SIM_RTCORE_REPLAY_V04_HANDOFF_SHARED_BASE_LATENCY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_HANDOFF_SHARED_INGRESS_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_HANDOFF_SHARED_ISSUE_BUDGET",
      "VULKAN_SIM_RTCORE_REPLAY_V04_HANDOFF_SHARED_OUTSTANDING_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_HANDOFF_SHARED_RESPONSE_BUDGET",
      "VULKAN_SIM_RTCORE_REPLAY_V04_HANDOFF_SHARED_RESPONSE_CAPACITY",
  };
  for (const char *name : names) {
    const char *value = std::getenv(name);
    if (value != NULL && value[0] != '\0') return true;
  }
  return false;
}

inline bool v05_non_memory_resource_override_present() {
  static const char *const names[] = {
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_QUEUE_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_QUEUE_RESERVATION_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_UNIT_COUNT",
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_LATENCY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_INITIATION_INTERVAL",
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_ISSUE_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_RESULT_COMMIT_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_NODE_RESULT_COMMIT_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIMITIVE_QUEUE_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIMITIVE_QUEUE_RESERVATION_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIMITIVE_UNIT_COUNT",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIMITIVE_FIRST_BATCH_LATENCY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIMITIVE_BATCH_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIMITIVE_BATCH_INTERVAL",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PRIMITIVE_ISSUE_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_INSTANCE_QUEUE_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_INSTANCE_QUEUE_RESERVATION_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_INSTANCE_UNIT_COUNT",
      "VULKAN_SIM_RTCORE_REPLAY_V04_INSTANCE_LATENCY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_INSTANCE_INITIATION_INTERVAL",
      "VULKAN_SIM_RTCORE_REPLAY_V04_INSTANCE_ISSUE_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_STACK_QUEUE_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_STACK_QUEUE_RESERVATION_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_STACK_UNIT_COUNT",
      "VULKAN_SIM_RTCORE_REPLAY_V04_STACK_LATENCY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_STACK_INITIATION_INTERVAL",
      "VULKAN_SIM_RTCORE_REPLAY_V04_STACK_ISSUE_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_SHORT_STACK_CAPACITY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_SHORT_STACK_RESERVATION_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_SHORT_STACK_UNIT_COUNT",
      "VULKAN_SIM_RTCORE_REPLAY_V04_SHORT_STACK_LATENCY",
      "VULKAN_SIM_RTCORE_REPLAY_V04_SHORT_STACK_INITIATION_INTERVAL",
      "VULKAN_SIM_RTCORE_REPLAY_V04_SHORT_STACK_ISSUE_WIDTH",
      "VULKAN_SIM_RTCORE_REPLAY_V04_PARENT_LOOKUP_LATENCY",
  };
  for (const char *name : names) {
    const char *value = std::getenv(name);
    if (value != NULL && value[0] != '\0') return true;
  }
  return false;
}

inline bool production_gate_default_enabled(const char *name) {
  if (!uses_v04_public_abi() || name == NULL) return false;
  return v04_production_gate(name) || (is_v05() && v05_requires_gate(name));
}

inline bool gate_enabled(const char *name, bool fallback = false) {
  if (!is_v05() && v05_exclusive_gate(name)) return false;
  if (is_v05() && legacy_symbolic_submit_capacity_gate(name)) return false;
  const char *value = name == NULL ? NULL : std::getenv(name);
  if (value != NULL && value[0] != '\0') {
    if (gate_value_is_disabled(value)) return false;
    return gate_value_is_enabled(value);
  }
  return production_gate_default_enabled(name) || fallback;
}

inline bool continuation_stack_enabled() {
  return is_v05() &&
         gate_enabled("VULKAN_SIM_RTCORE_MEGAKERNEL_CONTINUATION_STACK");
}

inline bool v05_required_bundle_configuration_valid() {
  if (!v05_backend_attribution_configuration_valid()) return false;
  if (!v05_disjoint_pipeline_timing_candidate_configuration_valid()) {
    return false;
  }
  if (!is_v05()) return is_valid();
  if (v05_legacy_admission_override_present()) return false;
  if (v05_non_memory_resource_override_present()) return false;
  std::size_t gate_count = 0;
  const char *const *required_gates = v04_production_gates(&gate_count);
  for (std::size_t index = 0; index < gate_count; ++index) {
    const char *value = std::getenv(required_gates[index]);
    if (value != NULL && value[0] != '\0' && !gate_value_is_enabled(value)) {
      return false;
    }
  }
  required_gates = v05_exclusive_gates(&gate_count);
  for (std::size_t index = 0; index < gate_count; ++index) {
    const char *value = std::getenv(required_gates[index]);
    if (value != NULL && std::strlen(value) != 0 &&
        !gate_value_is_enabled(value)) {
      return false;
    }
  }
  const char *stack_bytes =
      std::getenv("VULKAN_SIM_RTCORE_CONTINUATION_STACK_BYTES");
  if (stack_bytes != NULL && stack_bytes[0] != '\0' &&
      std::strcmp(stack_bytes, "4096") != 0) {
    return false;
  }
  const char *staged_reload =
      std::getenv("VULKAN_SIM_RTCORE_CONTINUATION_STAGED_RELOAD");
  if (staged_reload != NULL && staged_reload[0] != '\0' &&
      !gate_value_is_enabled(staged_reload)) {
    return false;
  }
  const char *save_batch =
      std::getenv("VULKAN_SIM_RTCORE_CONTINUATION_SAVE_BATCH_SIZE");
  if (save_batch != NULL && save_batch[0] != '\0' &&
      std::strcmp(save_batch, "8") != 0) {
    return false;
  }
  const char *private_storage =
      std::getenv("VULKAN_SIM_RTCORE_V04_PRIVATE_STORAGE_PROFILE");
  if (private_storage != NULL && private_storage[0] != '\0' &&
      std::strcmp(private_storage, "compressed_shared384") != 0) {
    return false;
  }
  return true;
}

}  // namespace simulator_profile
}  // namespace rtcore

#endif
