#ifndef RTCORE_V05_PMU_ATTRIBUTION_H
#define RTCORE_V05_PMU_ATTRIBUTION_H

#include <cstdint>
#include <cstdio>

#include "rtcore_v05_request_control.h"

namespace rtcore {
namespace v05 {
namespace pmu_attribution {

static const uint64_t kOneCycleQ16 = uint64_t{1} << 16;

enum issue_source_kind : uint8_t {
  kIssueSourceInvalid = 0,
  kIssueSourceProducerBypass,
  kIssueSourceTableFallback,
  kIssueSourceCount,
};

enum cycle_class_kind : uint8_t {
  kCycleIssueProgress = 0,
  kCycleReadyNotIssued,
  kCycleNoReadyWinner,
  kCycleClassCount,
};

enum lifecycle_bin_kind : uint8_t {
  kLifecycleFree = 0,
  kLifecycleReady,
  kLifecycleOperandWait,
  kLifecycleExecuting,
  kLifecycleCommitWait,
  kLifecyclePaused,
  kLifecycleTerminal,
  kLifecycleFault,
  kLifecycleBinCount,
};

enum root_cause_kind : uint8_t {
  kRootCompute = 0,
  kRootPrivateShared,
  kRootCacheMemory,
  kRootResultAndControl,
  kRootCompletion,
  kRootExternalShader,
  kRootAdmission,
  kRootInactive,
  kRootFaultOrUnknown,
  kRootCauseCount,
};

enum direct_reason_kind : uint8_t {
  kDirectOperationCapacity = 0,
  kDirectReservationWidth,
  kDirectPipelineBusy,
  kDirectUnitInitiationInterval,
  kDirectResultSink,
  kDirectOperandCredit,
  kDirectPrivateShared,
  kDirectMemoryCredit,
  kDirectMemoryResponse,
  kDirectResultCommit,
  kDirectCompletion,
  kDirectSelector,
  kDirectOwnerIdentity,
  kDirectExternalShader,
  kDirectAdmission,
  kDirectUnknown,
  kDirectReasonCount,
};

enum resource_kind : uint8_t {
  kResourceSubmittedHeaders = 0,
  kResourceRequestControl,
  kResourceNodeQueue,
  kResourcePrimitiveQueue,
  kResourceInstanceQueue,
  kResourceFrontierControlQueue,
  kResourceNodeExecution,
  kResourcePrimitiveExecution,
  kResourceInstanceExecution,
  kResourceComplexStackExecution,
  kResourceResultCommit,
  kResourcePrivateSharedIngress,
  kResourcePrivateSharedOutstanding,
  kResourceMemoryFrontend,
  kResourceMemoryOutstanding,
  kResourceCompletion,
  kResourceCount,
};

struct target_cycle_v1 {
  uint16_t bypass_candidates;
  uint16_t table_candidates;
  uint16_t residual_bank_candidates;
  uint8_t bypass_winners;
  uint8_t table_winners;
  uint8_t bypass_issues;
  uint8_t table_issues;
  uint8_t table_suppressed_by_bypass;
  uint8_t issue_width;
  uint32_t direct_reason_mask;
  uint16_t winner_root_mask;
};

struct diagnostic_snapshot_v1 {
  uint16_t total_entries;
  uint16_t lifecycle_population[kLifecycleBinCount];
  uint16_t root_population[kRootCauseCount];
  uint8_t submit_pending;
  uint8_t valid;
};

struct resource_counter_v1 {
  uint64_t occupancy_integral;
  uint64_t capacity_integral;
  uint64_t saturated_cycles;
  uint32_t high_water;
};

// Simulator-only snapshot used when an owner is known to have no ready work
// over a contiguous interval.  The resource values must remain unchanged for
// every cycle in the interval; event counters are intentionally absent because
// events cannot be inferred or multiplied by elapsed time.
struct idle_interval_snapshot_v1 {
  diagnostic_snapshot_v1 diagnostic;
  uint32_t resource_occupancy[kResourceCount];
  uint32_t resource_capacity[kResourceCount];
  uint8_t resource_observed[kResourceCount];
};

struct target_counter_v1 {
  uint64_t bypass_candidates;
  uint64_t bypass_winners;
  uint64_t bypass_issues;
  uint64_t bypass_materialized;
  uint64_t table_candidates;
  uint64_t table_winners;
  uint64_t table_issues;
  uint64_t table_suppressed_cycles;
  uint64_t residual_bank_candidates;
  uint64_t issue_width_saturated_cycles;
  uint64_t ready_not_issued_cycles;
};

struct state_v1 {
  uint8_t initialized;
  uint8_t cycle_open;
  uint8_t reserved_zero[6];
  uint64_t open_cycle;
  uint64_t service_cycles;
  uint64_t cycle_class_cycles[kCycleClassCount];
  uint64_t active_zero_issue_cycles;
  uint64_t issue_count;
  uint64_t issue_count_by_source[kIssueSourceCount];
  uint64_t direct_reason_present_cycles[kDirectReasonCount];
  uint64_t direct_blocked_winners[kDirectReasonCount];
  uint64_t root_cause_weight_q16[kRootCauseCount];
  uint64_t diagnostic_scans;
  uint64_t diagnostic_entries_scanned;
  uint64_t diagnostic_lifecycle_population[kLifecycleBinCount];
  uint64_t diagnostic_invalid_snapshots;
  target_counter_v1 target[request_control::kTargetCount];
  resource_counter_v1 resource[kResourceCount];
  target_cycle_v1 pending_target[request_control::kTargetCount];
  uint32_t pending_resource_occupancy[kResourceCount];
  uint32_t pending_resource_capacity[kResourceCount];
  uint8_t pending_resource_observed[kResourceCount];
};

bool enabled();
void initialize(state_v1 *state);
bool begin_cycle(state_v1 *state, uint64_t service_cycle);
bool observe_target_issue_width(state_v1 *state,
                                request_control::target_kind target,
                                uint8_t issue_width);
bool observe_bypass_candidate(state_v1 *state,
                              request_control::target_kind target,
                              uint16_t count);
bool observe_bypass_winner(state_v1 *state,
                           request_control::target_kind target,
                           uint8_t count);
bool observe_table_selection(
    state_v1 *state, request_control::target_kind target,
    const request_control::target_selection_v1 *selection,
    uint16_t residual_bank_candidates);
bool observe_table_suppressed_by_bypass(
    state_v1 *state, request_control::target_kind target);
bool observe_issue(state_v1 *state,
                   request_control::target_kind target,
                   issue_source_kind source, uint8_t count);
bool observe_reject(state_v1 *state,
                    request_control::target_kind target,
                    uint32_t direct_reason_mask,
                    uint16_t root_cause_mask);
bool observe_resource(state_v1 *state, resource_kind resource,
                      uint32_t occupancy, uint32_t capacity);
bool finalize_cycle(state_v1 *state,
                    const diagnostic_snapshot_v1 *diagnostic);
bool account_idle_interval(state_v1 *state, uint64_t first_service_cycle,
                           uint64_t cycle_count,
                           const idle_interval_snapshot_v1 *snapshot);
bool conservation_valid(const state_v1 &state);
void accumulate(state_v1 *destination, const state_v1 &source);
void emit_summary(FILE *stream, unsigned owner_hw_sid,
                  const state_v1 &state);

const char *cycle_class_name(cycle_class_kind cycle_class);
const char *issue_source_name(issue_source_kind source);
const char *lifecycle_bin_name(lifecycle_bin_kind lifecycle);
const char *root_cause_name(root_cause_kind cause);
const char *direct_reason_name(direct_reason_kind reason);
const char *resource_name(resource_kind resource);

}  // namespace pmu_attribution
}  // namespace v05
}  // namespace rtcore

#endif
