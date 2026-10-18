#ifndef RTCORE_V05_TIMING_DRIVER_H
#define RTCORE_V05_TIMING_DRIVER_H

#include "rtcore_replay_events.h"

#include <cstdint>

#include "rtcore_v05_request_owner_binding.h"

namespace rtcore {
namespace v05 {
namespace timing_driver {

static const uint32_t kOperationSequenceMax = 0xffffffffu;
static const uint32_t kCommitEpochMax = 0xffffffffu;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusStalePlan,
  kStatusOwnerMismatch,
  kStatusInvalidActiveMask,
  kStatusDuplicateWarp,
  kStatusResidentCapacityExceeded,
  kStatusRequestCapacityExceeded,
  kStatusRequestGenerationExhausted,
  kStatusInvalidRequestKey,
  kStatusInvalidMaskShrink,
  kStatusOperationInFlight,
  kStatusOperationSequenceExhausted,
  kStatusCommitEpochExhausted,
  kStatusCommitMismatch,
  kStatusMemoryTransactionOverflow,
  kStatusMemoryTransactionMismatch,
  kStatusRetireNotQuiescent,
};

enum pending_recovery_target_kind : uint8_t {
  kPendingRecoveryTargetInvalid = 0,
  kPendingRecoveryTargetNode = 1,
  kPendingRecoveryTargetPrimitive = 2,
  kPendingRecoveryTargetInstance = 3,
  kPendingRecoveryTargetStack = 4,
};

enum pending_recovery_route_kind : uint8_t {
  kPendingRecoveryRouteInvalid = 0,
  kPendingRecoveryRouteStackSelectedFetch = 1,
  kPendingRecoveryRouteStackPopNext = 2,
  kPendingRecoveryRouteInstanceRestoreParent = 3,
};

enum terminal_boundary_kind : uint8_t {
  kTerminalBoundaryInvalid = 0,
  kTerminalBoundaryFinalHit = 1,
  kTerminalBoundaryFinalMiss = 2,
};

enum target_operation_class : uint8_t {
  kTargetOperationClassInvalid = 0,
  kTargetOperationClassShortStack = 1,
};

struct result_commit_control_state_v0 {
  uint32_t next_commit_epoch;
};

struct lane_control_state_v0 {
  bool live;
  uint8_t private_recovery_target_inflight;
  uint8_t reserved_zero[2];
  request_owner::lane_binding_v0 owner;
  uint32_t next_target_operation_seq;
  uint32_t live_target_operation_seq;
  uint64_t live_target_reservation_id;
  uint8_t live_target_operation_class;
  uint8_t live_target_operation_kind;
  uint8_t reserved_zero1[2];
  uint32_t live_commit_producer_operation_seq;
  uint32_t live_commit_epoch;
  uint32_t pending_recovery_operation_seq;
  uint32_t pending_recovery_producer_operation_seq;
  uint32_t pending_recovery_build_generation;
  uint8_t pending_recovery_target_kind;
  uint8_t pending_recovery_route_kind;
  uint8_t pending_recovery_reservation_retained;
  uint8_t pending_terminal_kind;
  uint16_t reserved_zero2;
  uint32_t pending_terminal_producer_operation_seq;
  uint32_t pending_terminal_commit_epoch;
  uint16_t live_memory_transaction_count;
  uint16_t live_commit_memory_transaction_count;
};

struct pending_recovery_snapshot_v0 {
  request_owner::lane_binding_v0 owner;
  uint32_t target_operation_seq;
  uint32_t producer_operation_seq;
  uint32_t build_generation;
  uint16_t request_control_slot;
  uint8_t target_kind;
  uint8_t route_kind;
  uint8_t valid;
  uint8_t reserved_zero[3];
};

struct terminal_boundary_snapshot_v0 {
  request_owner::lane_binding_v0 owner;
  uint32_t producer_operation_seq;
  uint32_t commit_epoch;
  uint16_t request_control_slot;
  uint8_t terminal_kind;
  uint8_t valid;
};

struct state_v0 {
  // M: producer-maintained terminal membership, no extra hardware state.
  uint8_t replay_events_enabled;
  rtcore::replay_events::slot_set<request_owner::kRequestControlCapacity> replay_terminals;

  bool initialized;
  uint8_t reserved_zero[3];
  result_commit_control_state_v0 result_commit_control;
  uint64_t mutation_epoch;
  request_owner::allocator_state_v0 request_control;
  uint16_t observed_terminal_pending; // O/V population, never a functional gate.
  lane_control_state_v0 lane_controls[
      request_owner::kRequestControlCapacity];
};

struct new_submit_plan_v0 {
  bool valid;
  uint8_t reserved_zero[7];
  uint64_t expected_mutation_epoch;
  request_owner::new_warp_plan_v0 owner_plan;
};

struct resubmit_plan_v0 {
  bool valid;
  uint8_t reserved_zero[7];
  uint64_t expected_mutation_epoch;
  request_owner::mask_shrink_plan_v0 owner_plan;
};

struct continuation_resubmit_expectation_v0 {
  uint32_t resume_mask;
  uint32_t terminal_boundary_mask;
  // A Generation2 transition can advance beyond the expected successor and
  // own that operation after the timing-driver lane becomes quiescent. The
  // caller may supply a nonzero sequence only while matching live-operation
  // and Result Commit records carry that exact operation identity.
  uint32_t externally_held_operation_seq[request_owner::kLaneCapacity];
  uint32_t successor_operation_seq[request_owner::kLaneCapacity];
  uint64_t successor_reservation_id[request_owner::kLaneCapacity];
  uint8_t successor_operation_class[request_owner::kLaneCapacity];
  uint8_t successor_operation_kind[request_owner::kLaneCapacity];
};

struct retire_plan_v0 {
  bool valid;
  uint8_t reserved_zero[7];
  uint64_t expected_mutation_epoch;
  request_owner::release_warp_plan_v0 owner_plan;
};

struct terminal_lane_release_plan_v0 {
  bool valid;
  uint8_t reserved_zero[7];
  uint64_t expected_mutation_epoch;
  request_owner::release_lane_plan_v0 owner_plan;
};

void initialize(state_v0 *state);

request_owner::allocator_state_v0 *request_control(state_v0 *state);
const request_owner::allocator_state_v0 *request_control(
    const state_v0 &state);

status_kind prepare_new_submit(
    const state_v0 &state, const request_owner::warp_identity_v0 &identity,
    new_submit_plan_v0 *plan);
status_kind commit_new_submit(state_v0 *state,
                              const new_submit_plan_v0 &plan);
status_kind prepare_nested_submit(
    const state_v0 &state, const request_owner::warp_identity_v0 &identity,
    new_submit_plan_v0 *plan);
status_kind commit_nested_submit(state_v0 *state,
                                 const new_submit_plan_v0 &plan);

status_kind prepare_terminal_lane_release(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t current_warp_uid, uint32_t warp_id,
    uint8_t lane_id, terminal_lane_release_plan_v0 *plan);
status_kind commit_terminal_lane_release(
    state_v0 *state, const terminal_lane_release_plan_v0 &plan);

status_kind prepare_resubmit(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t previous_warp_uid,
    uint32_t next_warp_uid, uint32_t warp_id, uint32_t next_active_mask,
    resubmit_plan_v0 *plan);
status_kind prepare_continuation_resubmit(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t previous_warp_uid,
    uint32_t next_warp_uid, uint32_t warp_id, uint32_t next_active_mask,
    const continuation_resubmit_expectation_v0 &expectation,
    resubmit_plan_v0 *plan);
status_kind commit_resubmit(state_v0 *state,
                            const resubmit_plan_v0 &plan);

status_kind prepare_retire(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t current_warp_uid, uint32_t warp_id,
    retire_plan_v0 *plan);
status_kind commit_retire(state_v0 *state, const retire_plan_v0 &plan);

// Semantic-fault cleanup is terminal: discard any in-flight lane control and
// release the validated owner slot without pretending that normal retirement
// completed.  Callers must stop the affected execution context immediately.
status_kind fault_release(
    state_v0 *state, uint8_t resident_warp_slot, uint32_t owner_hw_sid,
    uint32_t current_warp_uid, uint32_t warp_id);

status_kind allocate_target_operation(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t *target_operation_seq);
status_kind bind_target_operation(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t target_operation_seq, uint8_t operation_class,
    uint8_t operation_kind, uint64_t reservation_id);
status_kind begin_result_commit(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t *commit_epoch);
status_kind allocate_commit_successor_operation(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t *target_operation_seq);
status_kind mark_commit_successor_pending_recovery(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq, uint8_t target_kind,
    uint8_t route_kind, uint32_t build_generation = 0);
status_kind complete_pending_recovery_request_retention(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t target_operation_seq, uint8_t target_kind,
    uint8_t route_kind);
status_kind mark_pending_recovery_reservation_retained(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t target_operation_seq, uint8_t target_kind,
    uint8_t route_kind);
status_kind find_pending_recovery(
    const state_v0 &state, uint16_t first_request_control_slot,
    pending_recovery_snapshot_v0 *snapshot);
status_kind begin_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t operation_seq);
status_kind complete_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t operation_seq);
status_kind begin_terminal_boundary_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind);
status_kind complete_terminal_boundary_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind);
status_kind commit_private_recovery_target_state(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t recovery_target_inflight);
status_kind complete_result_commit(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch);
status_kind complete_result_commit_to_terminal(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind);
// The legacy Node timing driver completes its local result-commit state before
// invoking the route sink.  A downstream candidate ResultCommit therefore
// needs an explicit bridge to expose a terminal only after that second commit
// completes.  This does not bypass an in-flight commit and is valid only from
// an otherwise idle lane-control state.
status_kind arm_terminal_after_completed_result_commit(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind);
status_kind find_pending_terminal_boundary(
    const state_v0 &state, uint16_t first_request_control_slot,
    terminal_boundary_snapshot_v0 *snapshot);
status_kind consume_terminal_boundary(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind);

const lane_control_state_v0 *find_live_lane_control(
    const state_v0 &state, const request_owner::lane_binding_v0 &owner);
uint32_t active_resident_count(const state_v0 &state);
uint32_t active_lane_count(const state_v0 &state);

const char *status_name(status_kind status);

}  // namespace timing_driver
}  // namespace v05
}  // namespace rtcore

#endif
