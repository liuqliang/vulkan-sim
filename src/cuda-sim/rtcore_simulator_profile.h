#include "rtcore_bvh_parent32.h"
#ifndef RTCORE_SIMULATOR_PROFILE_H
#define RTCORE_SIMULATOR_PROFILE_H

#include <cstddef>
#include <cstdlib>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace rtcore {
namespace simulator_profile {

// The production Simulator has one runtime identity.  This header deliberately
// contains no environment selector, profile parser, or legacy fallback.
static const char kProfileId[] =
    "RTCORE_SIMULATOR_V05_KHR_CONTINUATION_CCS32_DUAL_ADDRESS_GENERATION2";
static const char kProfileVersion[] = "0.5.0";
static const unsigned kSmResidentWarps = 32;
static const unsigned kCcsRowsPerSm = 32;
static const unsigned kSubmittedResidentHeaders = 32;
static const unsigned kRequestControlLaneEntries = 256;
static const unsigned kContinuationStackBytesPerLane = 4096;

static const char kBackendAttributionComputeX2EnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_BACKEND_ATTRIBUTION_COMPUTE_X2";
static const char kBackendAttributionMemoryFrontendX2EnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_BACKEND_ATTRIBUTION_MEMORY_FRONTEND_X2";
static const char kBackendAttributionLogEnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_BACKEND_ATTRIBUTION_LOG";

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

inline bool backend_attribution_configuration_valid() {
  static const bool valid = []() {
    const char *compute =
        std::getenv(kBackendAttributionComputeX2EnvironmentName);
    const char *memory =
        std::getenv(kBackendAttributionMemoryFrontendX2EnvironmentName);
    if (!gate_value_is_boolean(compute) || !gate_value_is_boolean(memory)) {
      return false;
    }
    // Realistic disjoint timing is the production timing model.
    // Counterfactual resource scaling must not silently replace it on the
    // production path.
    return !gate_value_is_enabled(compute) &&
           !gate_value_is_enabled(memory);
  }();
  return valid;
}

inline bool v05_backend_attribution_compute_x2_enabled() { return false; }
inline bool v05_backend_attribution_memory_frontend_x2_enabled() {
  return false;
}

inline bool v05_backend_attribution_log_enabled() {
  static const bool enabled = gate_value_is_enabled(
      std::getenv(kBackendAttributionLogEnvironmentName));
  return enabled;
}

inline unsigned v05_backend_attribution_compute_scale(unsigned value) {
  return value;
}

inline unsigned v05_backend_attribution_memory_frontend_scale(
    unsigned value) {
  return value;
}

// A target queue may accept no more new operations per cycle than its
// effective compute backend can issue, and RequestControl can expose at most
// one candidate per bank.  Queue depth remains an independent latency/burst
// hiding resource; this function derives only the per-cycle reservation width.
inline unsigned v05_target_reservation_width(
    unsigned unit_count, unsigned issue_width, unsigned request_control_banks,
    unsigned queue_capacity) {
  unsigned width = unit_count;
  if (issue_width < width) width = issue_width;
  if (request_control_banks < width) width = request_control_banks;
  if (queue_capacity < width) width = queue_capacity;
  return width;
}

inline bool v05_disjoint_pipeline_timing_enabled() { return true; }

// These names identify implementation seams that are mandatory in the single
// V0.5 production path.  An old environment setting cannot disable one and
// re-enter an obsolete implementation.
inline const char *const *required_production_features(std::size_t *count) {
  static const char *const features[] = {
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
      "VULKAN_SIM_RTCORE_REPLAY_CYCLE_HOOK",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_REQUEST_OFFER",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_L1D_CLIENT",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_RESPONSE_WAIT",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_ISSUE_BANDWIDTH_GATE",
      "VULKAN_SIM_RTCORE_REPLAY_MEMORY_UNIT_SAME_CYCLE_32B_MERGE",
      "VULKAN_SIM_RTCORE_REPLAY_EXPLICIT_SHARED_L1D_REQUEST_ARBITER_GATE",
      "VULKAN_SIM_RTCORE_V02_LSU_HANDOFF_WINDOW_SIDEBAND",
      "VULKAN_SIM_RTCORE_RESIDENT_WARP_CAPACITY_BACKPRESSURE",
      "VULKAN_SIM_RTCORE_MEGAKERNEL_CONTINUATION_STACK",
      "VULKAN_SIM_RTCORE_V05_DUAL_ADDRESS_SM_INIT_ADMISSION",
      "VULKAN_SIM_RTCORE_V04_ELASTIC_SUBMITTED_WARP_RESIDENCY",
      "VULKAN_SIM_RTCORE_ABI_V04_CONTROL_FIRST_ROOT_SCHEDULER",
      "VULKAN_SIM_RTCORE_V04_INTERNAL_RESOURCE_SCALE2",
  };
  if (count != NULL) *count = sizeof(features) / sizeof(features[0]);
  return features;
}

inline bool production_feature(const char *name) {
  if (name == NULL) return false;
  std::size_t count = 0;
  const char *const *features = required_production_features(&count);
  for (std::size_t index = 0; index < count; ++index) {
    if (std::strcmp(name, features[index]) == 0) return true;
  }
  return false;
}

inline bool production_gate_default_enabled(const char *name) {
  return production_feature(name);
}

inline bool gate_enabled(const char *name, bool fallback = false) {
  if (production_feature(name)) return true;
  const char *value = name == NULL ? NULL : std::getenv(name);
  if (value != NULL && value[0] != '\0') {
    if (gate_value_is_disabled(value)) return false;
    return gate_value_is_enabled(value);
  }
  return fallback;
}

inline bool continuation_stack_enabled() { return true; }

inline bool memory_functional_at_cache_accept_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_MEMORY_FUNCTIONAL_AT_CACHE_ACCEPT") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool unified_memory_writes_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_WRITES") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool bounded_memory_reads_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_MEMORY_READS") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool field_lifetimes_enabled() {
  static const bool enabled=gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_FIELD_LIFETIMES") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}
inline bool memory_effect_checks_enabled() {
  static const bool enabled=gate_enabled("VULKAN_SIM_RTCORE_TEST_MEMORY_EFFECTS");
  return enabled;
}
// O only: normal summaries and verbose qualification share the same observer.
// Neither switch selects an RT backend, requests work or changes an arbiter.
inline bool pmu_v2_enabled() {
  static const bool enabled=gate_enabled("VULKAN_SIM_RTCORE_PMU_V2");
  return enabled;
}
inline bool pmu_trace_enabled() {
  static const bool enabled=gate_enabled("VULKAN_SIM_RTCORE_TEST_PMU_V2_FACTS");
  return enabled;
}
inline bool pmu_fact_probe_enabled() {
  return pmu_v2_enabled() || pmu_trace_enabled();
}
inline int pmu_trace_printf(const char *format, ...)
    __attribute__((format(printf,1,2)));
inline int pmu_trace_printf(const char *format, ...) {
  if (!pmu_trace_enabled()) return 0;
  va_list args; va_start(args, format);
  const int count=std::vprintf(format,args);
  va_end(args); return count;
}

inline bool all_memory_reads_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_ALL_READS") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool boundary_work_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_B_WORK") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool common_lsu_response_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_LSU_RESPONSES") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool resident_pause_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_RESIDENT_PAUSE") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool complex_slots_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_COMPLEX_SLOTS") ||
                              gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

// Control fields share the request-binding lifetime; only the complete
// default-off backend enables the migrated physical source contract.
inline bool control_bindings_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool node_schedule_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_NODE_SCHEDULE") ||
                              gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool five_target_scheduler_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_FIVE_TARGET_SCHEDULER") ||
                              gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool leaf_post_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_POST") ||
                              gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool leaf_compute_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE") ||
                              gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

inline bool instance_post_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_POST") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1");
  return enabled;
}

// Publication-only bring-up; not yet an aggregate runtime query selector.
inline bool metadata_publication_enabled() {
  static const bool enabled =
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_METADATA_PUBLICATION");
  return enabled;
}

// Current Mesa producer contract: Internal root at BLAS base + 64B.
// Independent/default-off; the old query selector is a compatibility alias
// for this replacement, never a request to resurrect directory reads.
inline bool fixed_blas_root_enabled() {
  static const bool enabled =
      rt_parent32_enabled() || gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_FIXED_BLAS_ROOT") ||
      gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_INSTANCE_METADATA_MEMORY");
  return enabled;
}

// Independent Node parent sidecar bring-up; shared Complex is a later caller.
inline bool node_parent_memory_enabled() {
  static const bool enabled = rt_parent32_enabled() || gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_NODE_PARENT_MEMORY");
  return enabled;
}

inline bool complex_parent_memory_enabled() {
  static const bool enabled = rt_parent32_enabled() || gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_COMPLEX_PARENT_MEMORY");
  return enabled;
}

// Explicit candidate Shared encoding, independent of aggregate/PMU switches.
inline bool shared_inverse_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_SHARED_INVERSE");
  return enabled;
}

inline bool private_write_capture_enabled() {
  static const bool enabled = []() {
    const char *placement=std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT");
    return gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1_PRIVATE_WRITES") ||
        (gate_enabled("VULKAN_SIM_RTCORE_BACKEND_V1") && placement &&
         !std::strcmp(placement,"rtcore_sram"));
  }();
  return enabled;
}

inline bool memory_write_buffer_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_MEMORY_WRITE_BUFFER") ||
      unified_memory_writes_enabled();
  return enabled;
}

inline bool shared_l1_bank_ingress_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SHARED_L1_BANK_INGRESS") || memory_write_buffer_enabled() ||
      memory_functional_at_cache_accept_enabled() || bounded_memory_reads_enabled();
  return enabled;
}

// Separate SM software-dispatch traffic from RT backend resources. Default-off.
inline bool sm_dispatch_instructions_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_DISPATCH_INSTRUCTIONS");
  return enabled;
}

inline bool sm_dispatch_calls_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_DISPATCH_CALLS");
  return enabled;
}

inline bool sm_anyhit_calls_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_ANYHIT_CALLS");
  return enabled;
}

inline bool sm_attribute_instructions_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_ATTRIBUTE_INSTRUCTIONS");
  return enabled;
}

inline bool sm_object_instructions_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_OBJECT_INSTRUCTIONS");
  return enabled;
}

inline bool sm_context_instructions_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_CONTEXT_INSTRUCTIONS");
  return enabled;
}

inline bool sm_callable_calls_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_CALLABLE_CALLS");
  return enabled;
}

inline bool sm_report_body_instructions_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_REPORT_BODY_INSTRUCTIONS");
  return enabled;
}

inline bool sm_report_instructions_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_REPORT_INSTRUCTIONS");
  return enabled;
}

inline bool sm_intersection_calls_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_INTERSECTION_CALLS");
  return enabled;
}

inline bool sm_continuation_lsu_enabled() {
  static const bool enabled = gate_enabled("VULKAN_SIM_SM_CONTINUATION_LSU");
  return enabled;
}

inline bool production_configuration_valid() {
  static const bool valid = []() {
    if (!backend_attribution_configuration_valid()) return false;
    if (sm_dispatch_calls_enabled() && !sm_dispatch_instructions_enabled()) return false;
    if (sm_anyhit_calls_enabled() && !sm_dispatch_calls_enabled()) return false;
    if (sm_attribute_instructions_enabled() && !sm_anyhit_calls_enabled()) return false;
    if (sm_callable_calls_enabled() && !sm_dispatch_calls_enabled()) return false;
    if (sm_context_instructions_enabled() && !sm_object_instructions_enabled()) return false;
    if (sm_object_instructions_enabled() &&
        (!sm_attribute_instructions_enabled() || !sm_callable_calls_enabled())) return false;
    if (sm_report_body_instructions_enabled() && !sm_report_instructions_enabled()) return false;
    if (sm_report_instructions_enabled() && !sm_intersection_calls_enabled()) return false;
    if (sm_intersection_calls_enabled() && !sm_anyhit_calls_enabled()) return false;
    if (sm_continuation_lsu_enabled() &&
        (!shared_l1_bank_ingress_enabled() || !common_lsu_response_enabled())) return false;
    // Fixed-root binding uses existing RAW bytes; relocation is M only.
    // No metadata publication dependency for Instance entering a BLAS.
    if (fixed_blas_root_enabled() &&
        (!bounded_memory_reads_enabled() || !instance_post_enabled())) return false;
    if (node_parent_memory_enabled() &&
        ((!rt_parent32_enabled() && !metadata_publication_enabled()) || !bounded_memory_reads_enabled() ||
         !node_schedule_enabled())) return false;
    if (complex_parent_memory_enabled() &&
        ((!rt_parent32_enabled() && !metadata_publication_enabled()) || !bounded_memory_reads_enabled() ||
         !complex_slots_enabled())) return false;
    if (shared_inverse_enabled()) {
      const char *placement = std::getenv("VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT");
      if ((placement && !std::strcmp(placement, "rtcore_sram")) ||
          !bounded_memory_reads_enabled() || !node_schedule_enabled() ||
          !instance_post_enabled() || !complex_slots_enabled()) return false;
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
    return true;
  }();
  return valid;
}

// Host-only integration guard. New backend holders are not represented by the
// legacy event-frontier oracle. Preserve every model cycle until qualified.
inline bool backend_requires_cycle_service() {
  return unified_memory_writes_enabled() || bounded_memory_reads_enabled() ||
      field_lifetimes_enabled() || all_memory_reads_enabled() || boundary_work_enabled() ||
      resident_pause_enabled() || complex_slots_enabled() || control_bindings_enabled() ||
      node_schedule_enabled() || five_target_scheduler_enabled() || leaf_post_enabled() ||
      leaf_compute_enabled() || instance_post_enabled() || fixed_blas_root_enabled() ||
      node_parent_memory_enabled() || complex_parent_memory_enabled() ||
      private_write_capture_enabled() || memory_write_buffer_enabled() || shared_l1_bank_ingress_enabled();
}

}  // namespace simulator_profile
}  // namespace rtcore

#endif
