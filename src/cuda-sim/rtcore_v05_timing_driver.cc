#include "rtcore_backend_v1_events.h"
#include "rtcore_simulator_profile.h"
#include "rtcore_v05_storage_path_gate.h"
#include "rtcore_v05_timing_driver.h"

#include <cstring>
#include <map>
#include <type_traits>
#include <memory>

namespace rtcore {
namespace v05 {
namespace timing_driver {
namespace {

uint32_t lane_bit(uint32_t lane) {
  return lane < request_owner::kLaneCapacity ? uint32_t{1} << lane : 0;
}

bool bindings_equal(const request_owner::lane_binding_v0 &lhs,
                    const request_owner::lane_binding_v0 &rhs) {
  return lhs.packed_request_key == rhs.packed_request_key &&
         lhs.owner_hw_sid == rhs.owner_hw_sid &&
         lhs.request_control_slot == rhs.request_control_slot &&
         lhs.request_generation == rhs.request_generation &&
         lhs.private_slot_id == rhs.private_slot_id &&
         lhs.resident_warp_slot == rhs.resident_warp_slot &&
         lhs.lane_id == rhs.lane_id;
}

bool validate_owner_binding(const state_v0 &state,
                            const request_owner::lane_binding_v0 &owner) {
  if (!state.initialized ||
      owner.request_control_slot >= request_owner::kRequestControlCapacity ||
      owner.resident_warp_slot >= request_owner::kResidentWarpCapacity) {
    return false;
  }
  const request_owner::resident_slot_state_v0 &resident =
      state.request_control.resident_slots[owner.resident_warp_slot];
  return resident.live &&
         request_owner::validate_live_binding(
             state.request_control, owner, resident.identity.warp_uid,
             resident.identity.active_mask);
}

lane_control_state_v0 *find_lane_control(
    state_v0 *state, const request_owner::lane_binding_v0 &owner) {
  if (state == NULL ||
      owner.request_control_slot >= request_owner::kRequestControlCapacity) {
    return NULL;
  }
  lane_control_state_v0 &lane =
      state->lane_controls[owner.request_control_slot];
  return lane.live && bindings_equal(lane.owner, owner) ? &lane : NULL;
}

bool lane_is_quiescent(const lane_control_state_v0 &lane) {
  return lane.live && lane.live_target_operation_seq == 0 &&
         lane.live_target_reservation_id == 0 &&
         lane.live_target_operation_class ==
             kTargetOperationClassInvalid &&
         lane.live_target_operation_kind == 0 &&
         lane.live_commit_producer_operation_seq == 0 &&
         lane.live_commit_epoch == 0 &&
         lane.pending_recovery_operation_seq == 0 &&
         lane.pending_recovery_producer_operation_seq == 0 &&
         lane.pending_recovery_build_generation == 0 &&
         lane.pending_recovery_target_kind ==
             kPendingRecoveryTargetInvalid &&
         lane.pending_recovery_route_kind ==
             kPendingRecoveryRouteInvalid &&
         lane.pending_recovery_reservation_retained == 0 &&
         lane.pending_terminal_kind ==
             kTerminalBoundaryInvalid &&
         lane.pending_terminal_producer_operation_seq == 0 &&
         lane.pending_terminal_commit_epoch == 0 &&
         lane.live_memory_transaction_count == 0 &&
         lane.live_commit_memory_transaction_count == 0;
}

bool valid_pending_recovery_metadata(uint8_t target_kind,
                                     uint8_t route_kind) {
  return (target_kind >= kPendingRecoveryTargetNode &&
          target_kind <= kPendingRecoveryTargetInstance &&
          route_kind == kPendingRecoveryRouteStackSelectedFetch) ||
         (target_kind == kPendingRecoveryTargetStack &&
          route_kind == kPendingRecoveryRouteStackPopNext) ||
         (target_kind == kPendingRecoveryTargetInstance &&
          route_kind ==
              kPendingRecoveryRouteInstanceRestoreParent);
}

bool valid_terminal_kind(uint8_t terminal_kind) {
  return terminal_kind == kTerminalBoundaryFinalHit ||
         terminal_kind == kTerminalBoundaryFinalMiss;
}

status_kind validate_plan_epoch(const state_v0 &state, bool plan_valid,
                                uint64_t expected_mutation_epoch) {
  if (!state.initialized || !plan_valid) return kStatusInvalidArgument;
  return state.mutation_epoch == expected_mutation_epoch
             ? kStatusOk
             : kStatusStalePlan;
}

status_kind map_request_owner_status(request_owner::status_kind status) {
  switch (status) {
    case request_owner::kStatusOk: return kStatusOk;
    case request_owner::kStatusInvalidArgument:
      return kStatusInvalidArgument;
    case request_owner::kStatusInvalidActiveMask:
      return kStatusInvalidActiveMask;
    case request_owner::kStatusDuplicateWarp:
      return kStatusDuplicateWarp;
    case request_owner::kStatusResidentCapacityExceeded:
      return kStatusResidentCapacityExceeded;
    case request_owner::kStatusRequestCapacityExceeded:
      return kStatusRequestCapacityExceeded;
    case request_owner::kStatusGenerationExhausted:
      return kStatusRequestGenerationExhausted;
    case request_owner::kStatusStalePlan:
      return kStatusStalePlan;
    case request_owner::kStatusOwnerMismatch:
      return kStatusOwnerMismatch;
    case request_owner::kStatusInvalidKey:
      return kStatusInvalidRequestKey;
    case request_owner::kStatusInvalidMaskShrink:
      return kStatusInvalidMaskShrink;
  }
  return kStatusOwnerMismatch;
}

}  // namespace

void initialize(state_v0 *state) {
  if (state == NULL) return;
  std::memset(state, 0, sizeof(*state));
  request_owner::initialize_allocator(&state->request_control);
  state->result_commit_control.next_commit_epoch = 1;
  state->mutation_epoch = 1;
  state->initialized = true;
  state->replay_events_enabled = rtcore::backend_v1::events::effective_mode(rtcore::simulator_profile::backend_requires_cycle_service()) != rtcore::replay_events::off &&
      storage_path_gate::context480_private139_bringup_active();
}

request_owner::allocator_state_v0 *request_control(state_v0 *state) {
  return state != NULL && state->initialized ? &state->request_control : NULL;
}

const request_owner::allocator_state_v0 *request_control(
    const state_v0 &state) {
  return state.initialized ? &state.request_control : NULL;
}

static status_kind prepare_new_submit_internal(
    const state_v0 &state, const request_owner::warp_identity_v0 &identity,
    bool nested_physical_warp, new_submit_plan_v0 *plan) {
  if (!state.initialized || plan == NULL) return kStatusInvalidArgument;
  std::memset(plan, 0, sizeof(*plan));
  const request_owner::status_kind owner_status =
      nested_physical_warp
          ? request_owner::prepare_nested_warp(
                state.request_control, identity, &plan->owner_plan)
          : request_owner::prepare_new_warp(
                state.request_control, identity, &plan->owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  plan->valid = true;
  plan->expected_mutation_epoch = state.mutation_epoch;
  return kStatusOk;
}

static status_kind commit_new_submit_internal(
    state_v0 *state, const new_submit_plan_v0 &plan,
    bool nested_physical_warp) {
  if (state == NULL) return kStatusInvalidArgument;
  const status_kind epoch_status =
      validate_plan_epoch(*state, plan.valid, plan.expected_mutation_epoch);
  if (epoch_status != kStatusOk) return epoch_status;

  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((plan.owner_plan.identity.active_mask & lane_bit(lane)) == 0) continue;
    const request_owner::lane_binding_v0 &owner =
        plan.owner_plan.lane_bindings[lane];
    if (owner.request_control_slot >=
            request_owner::kRequestControlCapacity ||
        state->lane_controls[owner.request_control_slot].live) {
      return kStatusOwnerMismatch;
    }
  }
  const request_owner::status_kind owner_status =
      nested_physical_warp
          ? request_owner::commit_nested_warp(
                &state->request_control, plan.owner_plan)
          : request_owner::commit_new_warp(
                &state->request_control, plan.owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((plan.owner_plan.identity.active_mask & lane_bit(lane)) == 0) continue;
    const request_owner::lane_binding_v0 &owner =
        plan.owner_plan.lane_bindings[lane];
    lane_control_state_v0 &control =
        state->lane_controls[owner.request_control_slot];
    std::memset(&control, 0, sizeof(control));
    control.live = true;
    control.owner = owner;
    control.next_target_operation_seq = 1;
  }
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind prepare_new_submit(
    const state_v0 &state, const request_owner::warp_identity_v0 &identity,
    new_submit_plan_v0 *plan) {
  return prepare_new_submit_internal(state, identity, false, plan);
}

status_kind commit_new_submit(state_v0 *state,
                              const new_submit_plan_v0 &plan) {
  return commit_new_submit_internal(state, plan, false);
}

status_kind prepare_nested_submit(
    const state_v0 &state, const request_owner::warp_identity_v0 &identity,
    new_submit_plan_v0 *plan) {
  return prepare_new_submit_internal(state, identity, true, plan);
}

status_kind commit_nested_submit(state_v0 *state,
                                 const new_submit_plan_v0 &plan) {
  return commit_new_submit_internal(state, plan, true);
}

status_kind prepare_terminal_lane_release(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t current_warp_uid, uint32_t warp_id,
    uint8_t lane_id, terminal_lane_release_plan_v0 *plan) {
  if (!state.initialized || plan == NULL) return kStatusInvalidArgument;
  std::memset(plan, 0, sizeof(*plan));
  request_owner::release_lane_plan_v0 owner_plan = {};
  const request_owner::status_kind owner_status =
      request_owner::prepare_release_lane(
          state.request_control, resident_warp_slot, owner_hw_sid,
          current_warp_uid, warp_id, lane_id, &owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  const lane_control_state_v0 *control =
      find_live_lane_control(state, owner_plan.lane_binding);
  if (control == NULL) return kStatusOwnerMismatch;
  if (!lane_is_quiescent(*control)) return kStatusRetireNotQuiescent;
  plan->valid = true;
  plan->expected_mutation_epoch = state.mutation_epoch;
  plan->owner_plan = owner_plan;
  return kStatusOk;
}

status_kind commit_terminal_lane_release(
    state_v0 *state, const terminal_lane_release_plan_v0 &plan) {
  if (state == NULL) return kStatusInvalidArgument;
  const status_kind epoch_status =
      validate_plan_epoch(*state, plan.valid, plan.expected_mutation_epoch);
  if (epoch_status != kStatusOk) return epoch_status;
  lane_control_state_v0 *control =
      find_lane_control(state, plan.owner_plan.lane_binding);
  if (control == NULL || !lane_is_quiescent(*control)) {
    return kStatusOwnerMismatch;
  }
  const request_owner::status_kind owner_status =
      request_owner::commit_release_lane(&state->request_control,
                                         plan.owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  if (state->replay_events_enabled) state->replay_terminals.clear(control->owner.request_control_slot);
    std::memset(control, 0, sizeof(*control));
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind prepare_resubmit(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t previous_warp_uid,
    uint32_t next_warp_uid, uint32_t warp_id, uint32_t next_active_mask,
    resubmit_plan_v0 *plan) {
  if (!state.initialized || plan == NULL) return kStatusInvalidArgument;
  std::memset(plan, 0, sizeof(*plan));
  request_owner::mask_shrink_plan_v0 owner_plan = {};
  const request_owner::status_kind owner_status =
      request_owner::prepare_mask_shrink(
          state.request_control, resident_warp_slot, owner_hw_sid,
          previous_warp_uid, next_warp_uid, warp_id, next_active_mask,
          &owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((owner_plan.previous_active_mask & lane_bit(lane)) == 0) continue;
    if ((owner_plan.owned_lane_mask & lane_bit(lane)) == 0) continue;
    const lane_control_state_v0 *control =
        find_live_lane_control(state, owner_plan.lane_bindings[lane]);
    if (control == NULL) return kStatusOwnerMismatch;
    if (!lane_is_quiescent(*control)) return kStatusOperationInFlight;
  }
  plan->valid = true;
  plan->expected_mutation_epoch = state.mutation_epoch;
  plan->owner_plan = owner_plan;
  return kStatusOk;
}

status_kind prepare_continuation_resubmit(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t previous_warp_uid,
    uint32_t next_warp_uid, uint32_t warp_id, uint32_t next_active_mask,
    const continuation_resubmit_expectation_v0 &expectation,
    resubmit_plan_v0 *plan) {
  if (!state.initialized || plan == NULL ||
      (expectation.resume_mask &
       expectation.terminal_boundary_mask) != 0 ||
      (expectation.resume_mask |
       expectation.terminal_boundary_mask) != next_active_mask) {
    return kStatusInvalidArgument;
  }
  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if (expectation.externally_held_operation_seq[lane] != 0 &&
        (expectation.resume_mask & lane_bit(lane)) == 0) {
      return kStatusInvalidArgument;
    }
  }
  std::memset(plan, 0, sizeof(*plan));
  request_owner::mask_shrink_plan_v0 owner_plan = {};
  const request_owner::status_kind owner_status =
      request_owner::prepare_mask_shrink(
          state.request_control, resident_warp_slot, owner_hw_sid,
          previous_warp_uid, next_warp_uid, warp_id, next_active_mask,
          &owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((owner_plan.previous_active_mask & lane_bit(lane)) == 0) continue;
    if ((owner_plan.owned_lane_mask & lane_bit(lane)) == 0) continue;
    const lane_control_state_v0 *control =
        find_live_lane_control(state, owner_plan.lane_bindings[lane]);
    if (control == NULL) return kStatusOwnerMismatch;
    if ((next_active_mask & lane_bit(lane)) == 0) {
      if (!lane_is_quiescent(*control)) return kStatusOperationInFlight;
      continue;
    }
    const bool resume_lane =
        (expectation.resume_mask & lane_bit(lane)) != 0;
    const uint32_t expected_successor =
        expectation.successor_operation_seq[lane];
    const uint64_t expected_reservation =
        expectation.successor_reservation_id[lane];
    const uint8_t expected_operation_class =
        expectation.successor_operation_class[lane];
    const uint8_t expected_operation_kind =
        expectation.successor_operation_kind[lane];
    const uint32_t externally_held_operation =
        expectation.externally_held_operation_seq[lane];
    const bool terminal_boundary_ready =
        (expectation.terminal_boundary_mask & lane_bit(lane)) != 0 &&
        expected_successor == 0 && expected_reservation == 0 &&
        expected_operation_class == kTargetOperationClassInvalid &&
        expected_operation_kind == 0 && lane_is_quiescent(*control);
    const bool stack_pop_ready =
        resume_lane && expected_successor != 0 &&
        expected_reservation == 0 &&
        expected_operation_class == kTargetOperationClassInvalid &&
        expected_operation_kind == 0 &&
        control->live_target_operation_seq != 0 &&
        control->live_target_operation_seq == expected_successor &&
        control->pending_recovery_operation_seq ==
            control->live_target_operation_seq &&
        control->pending_recovery_producer_operation_seq != 0 &&
        control->pending_recovery_target_kind ==
            kPendingRecoveryTargetStack &&
        control->pending_recovery_route_kind ==
            kPendingRecoveryRouteStackPopNext &&
        control->pending_recovery_reservation_retained == 0 &&
        control->live_commit_producer_operation_seq == 0 &&
        control->live_commit_epoch == 0 &&
        control->pending_terminal_kind == kTerminalBoundaryInvalid &&
        control->live_memory_transaction_count == 0 &&
        control->live_commit_memory_transaction_count == 0;
    const bool started_short_stack_successor =
        resume_lane && expected_successor != 0 &&
        expected_reservation != 0 &&
        expected_operation_class == kTargetOperationClassShortStack &&
        expected_operation_kind != 0 &&
        control->live_target_operation_seq == expected_successor &&
        control->live_target_reservation_id == expected_reservation &&
        control->live_target_operation_class ==
            expected_operation_class &&
        control->live_target_operation_kind ==
            expected_operation_kind &&
        control->live_commit_producer_operation_seq == 0 &&
        control->live_commit_epoch == 0 &&
        control->pending_recovery_operation_seq == 0 &&
        control->pending_recovery_producer_operation_seq == 0 &&
        control->pending_recovery_target_kind ==
            kPendingRecoveryTargetInvalid &&
        control->pending_recovery_route_kind ==
            kPendingRecoveryRouteInvalid &&
        control->pending_recovery_reservation_retained == 0 &&
        control->pending_terminal_kind == kTerminalBoundaryInvalid &&
        control->pending_terminal_producer_operation_seq == 0 &&
        control->pending_terminal_commit_epoch == 0 &&
        control->live_commit_memory_transaction_count == 0;
    const bool started_direct_successor =
        resume_lane && expected_successor != 0 &&
        expected_reservation == 0 &&
        expected_operation_class == kTargetOperationClassInvalid &&
        expected_operation_kind == 0 &&
        control->live_target_operation_seq == expected_successor &&
        control->live_target_reservation_id == 0 &&
        control->live_target_operation_class ==
            kTargetOperationClassInvalid &&
        control->live_target_operation_kind == 0 &&
        control->live_commit_producer_operation_seq == 0 &&
        control->live_commit_epoch == 0 &&
        control->pending_recovery_operation_seq == 0 &&
        control->pending_recovery_producer_operation_seq == 0 &&
        control->pending_recovery_target_kind ==
            kPendingRecoveryTargetInvalid &&
        control->pending_recovery_route_kind ==
            kPendingRecoveryRouteInvalid &&
        control->pending_recovery_reservation_retained == 0 &&
        control->pending_terminal_kind == kTerminalBoundaryInvalid &&
        control->pending_terminal_producer_operation_seq == 0 &&
        control->pending_terminal_commit_epoch == 0 &&
        control->live_commit_memory_transaction_count == 0;
    // The successor may start before the predecessor's Result Commit clears.
    // Resubmit only changes the warp generation; the request binding and both
    // in-flight operation identities remain owned by this lane.  Require the
    // exact successor target and a strictly older commit producer.
    const bool started_successor_with_previous_commit =
        resume_lane && expected_successor != 0 &&
        control->live_target_operation_seq == expected_successor &&
        ((expected_reservation == 0 &&
          expected_operation_class == kTargetOperationClassInvalid &&
          expected_operation_kind == 0 &&
          control->live_target_reservation_id == 0 &&
          control->live_target_operation_class ==
              kTargetOperationClassInvalid &&
          control->live_target_operation_kind == 0) ||
         (expected_reservation != 0 &&
          expected_operation_class == kTargetOperationClassShortStack &&
          expected_operation_kind != 0 &&
          control->live_target_reservation_id == expected_reservation &&
          control->live_target_operation_class ==
              expected_operation_class &&
          control->live_target_operation_kind ==
              expected_operation_kind)) &&
        control->live_commit_producer_operation_seq != 0 &&
        control->live_commit_producer_operation_seq < expected_successor &&
        control->live_commit_epoch != 0 &&
        control->live_commit_memory_transaction_count == 0 &&
        control->pending_recovery_operation_seq == 0 &&
        control->pending_recovery_producer_operation_seq == 0 &&
        control->pending_recovery_target_kind ==
            kPendingRecoveryTargetInvalid &&
        control->pending_recovery_route_kind ==
            kPendingRecoveryRouteInvalid &&
        control->pending_recovery_reservation_retained == 0 &&
        control->pending_terminal_kind == kTerminalBoundaryInvalid &&
        control->pending_terminal_producer_operation_seq == 0 &&
        control->pending_terminal_commit_epoch == 0;
    // Result commit can start before the warp-wide resubmit catches up.  The
    // lane no longer has a live target at this point, but its commit producer
    // still proves that the expected successor was reached.
    const bool successor_commit_in_flight =
        resume_lane && expected_successor != 0 &&
        control->live_target_operation_seq == 0 &&
        control->live_target_reservation_id == 0 &&
        control->live_target_operation_class ==
            kTargetOperationClassInvalid &&
        control->live_target_operation_kind == 0 &&
        control->live_commit_producer_operation_seq >= expected_successor &&
        control->live_commit_epoch != 0 &&
        control->pending_recovery_operation_seq == 0 &&
        control->pending_recovery_producer_operation_seq == 0 &&
        control->pending_recovery_target_kind ==
            kPendingRecoveryTargetInvalid &&
        control->pending_recovery_route_kind ==
            kPendingRecoveryRouteInvalid &&
        control->pending_recovery_reservation_retained == 0 &&
        control->pending_terminal_kind == kTerminalBoundaryInvalid &&
        control->pending_terminal_producer_operation_seq == 0 &&
        control->pending_terminal_commit_epoch == 0 &&
        control->live_memory_transaction_count == 0;
    // A resumed lane can advance again while the warp-wide resubmit waits for
    // the other lanes' return publications.  Accept a successor that has
    // already reached a coherent terminal boundary, including its terminal
    // operand reads; its request owner remains live and commit_resubmit only
    // changes the enclosing warp generation.
    const bool successor_reached_terminal =
        resume_lane && expected_successor != 0 &&
        control->live_target_operation_seq == 0 &&
        control->live_target_reservation_id == 0 &&
        control->live_target_operation_class ==
            kTargetOperationClassInvalid &&
        control->live_target_operation_kind == 0 &&
        control->live_commit_producer_operation_seq == 0 &&
        control->live_commit_epoch == 0 &&
        control->pending_recovery_operation_seq == 0 &&
        control->pending_recovery_producer_operation_seq == 0 &&
        control->pending_recovery_target_kind ==
            kPendingRecoveryTargetInvalid &&
        control->pending_recovery_route_kind ==
            kPendingRecoveryRouteInvalid &&
        control->pending_recovery_reservation_retained == 0 &&
        valid_terminal_kind(control->pending_terminal_kind) &&
        control->pending_terminal_producer_operation_seq >=
            expected_successor &&
        control->pending_terminal_commit_epoch != 0 &&
        control->live_commit_memory_transaction_count == 0;
    // Generation2 owns transition/Result Commit state outside the timing
    // driver. Once a zero-write transition is accepted, lane control can be
    // fully quiescent until the shared Result Commit service materializes its
    // next state. Accept that narrow window only with exact-identity proof
    // from the caller; a merely quiescent lane remains an error.
    const bool successor_held_by_external_transition =
        resume_lane && expected_successor != 0 &&
        externally_held_operation >= expected_successor &&
        expected_reservation == 0 &&
        expected_operation_class == kTargetOperationClassInvalid &&
        expected_operation_kind == 0 && lane_is_quiescent(*control);
    if (!terminal_boundary_ready && !stack_pop_ready &&
        !started_short_stack_successor && !started_direct_successor &&
        !started_successor_with_previous_commit &&
        !successor_commit_in_flight && !successor_reached_terminal &&
        !successor_held_by_external_transition) {
      return kStatusOperationInFlight;
    }
  }
  plan->valid = true;
  plan->expected_mutation_epoch = state.mutation_epoch;
  plan->owner_plan = owner_plan;
  return kStatusOk;
}

status_kind commit_resubmit(state_v0 *state,
                            const resubmit_plan_v0 &plan) {
  if (state == NULL) return kStatusInvalidArgument;
  const status_kind epoch_status =
      validate_plan_epoch(*state, plan.valid, plan.expected_mutation_epoch);
  if (epoch_status != kStatusOk) return epoch_status;

  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((plan.owner_plan.release_mask &
         plan.owner_plan.owned_lane_mask & lane_bit(lane)) == 0)
      continue;
    const lane_control_state_v0 *control =
        find_live_lane_control(*state, plan.owner_plan.lane_bindings[lane]);
    if (control == NULL || !lane_is_quiescent(*control)) {
      return kStatusOwnerMismatch;
    }
  }
  const request_owner::status_kind owner_status =
      request_owner::commit_mask_shrink(&state->request_control,
                                        plan.owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((plan.owner_plan.release_mask &
         plan.owner_plan.owned_lane_mask & lane_bit(lane)) == 0)
      continue;
    const request_owner::lane_binding_v0 &owner =
        plan.owner_plan.lane_bindings[lane];
    lane_control_state_v0 *control = find_lane_control(state, owner);
    if (control->pending_terminal_kind != kTerminalBoundaryInvalid) --state->observed_terminal_pending;
    if (state->replay_events_enabled) state->replay_terminals.clear(control->owner.request_control_slot);
    std::memset(control, 0, sizeof(*control));
  }
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind prepare_retire(
    const state_v0 &state, uint8_t resident_warp_slot,
    uint32_t owner_hw_sid, uint32_t current_warp_uid, uint32_t warp_id,
    retire_plan_v0 *plan) {
  if (!state.initialized || plan == NULL) return kStatusInvalidArgument;
  std::memset(plan, 0, sizeof(*plan));
  request_owner::release_warp_plan_v0 owner_plan = {};
  const request_owner::status_kind owner_status =
      request_owner::prepare_release_warp(
          state.request_control, resident_warp_slot, owner_hw_sid,
          current_warp_uid, warp_id, &owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((owner_plan.owned_lane_mask & lane_bit(lane)) == 0) continue;
    const lane_control_state_v0 *control =
        find_live_lane_control(state, owner_plan.lane_bindings[lane]);
    if (control == NULL) return kStatusOwnerMismatch;
    if (!lane_is_quiescent(*control)) return kStatusRetireNotQuiescent;
  }
  plan->valid = true;
  plan->expected_mutation_epoch = state.mutation_epoch;
  plan->owner_plan = owner_plan;
  return kStatusOk;
}

status_kind commit_retire(state_v0 *state, const retire_plan_v0 &plan) {
  if (state == NULL) return kStatusInvalidArgument;
  const status_kind epoch_status =
      validate_plan_epoch(*state, plan.valid, plan.expected_mutation_epoch);
  if (epoch_status != kStatusOk) return epoch_status;

  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((plan.owner_plan.owned_lane_mask & lane_bit(lane)) == 0) continue;
    const lane_control_state_v0 *control =
        find_live_lane_control(*state, plan.owner_plan.lane_bindings[lane]);
    if (control == NULL || !lane_is_quiescent(*control)) {
      return kStatusOwnerMismatch;
    }
  }
  const request_owner::status_kind owner_status =
      request_owner::commit_release_warp(&state->request_control,
                                         plan.owner_plan);
  if (owner_status != request_owner::kStatusOk)
    return map_request_owner_status(owner_status);
  for (uint32_t lane = 0; lane < request_owner::kLaneCapacity; ++lane) {
    if ((plan.owner_plan.owned_lane_mask & lane_bit(lane)) == 0) continue;
    lane_control_state_v0 *control =
        find_lane_control(state, plan.owner_plan.lane_bindings[lane]);
    if (control->pending_terminal_kind != kTerminalBoundaryInvalid) --state->observed_terminal_pending;
    if (state->replay_events_enabled) state->replay_terminals.clear(control->owner.request_control_slot);
    std::memset(control, 0, sizeof(*control));
  }
  ++state->mutation_epoch;
  return kStatusOk;
}



status_kind allocate_target_operation(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t *target_operation_seq) {
  if (state == NULL || target_operation_seq == NULL ||
      !state->initialized) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_target_operation_seq != 0 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->live_commit_epoch != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->pending_terminal_kind !=
          kTerminalBoundaryInvalid ||
      control->live_memory_transaction_count != 0 ||
      control->live_commit_memory_transaction_count != 0) {
    return kStatusOperationInFlight;
  }
  if (control->next_target_operation_seq == 0) {
    return kStatusOperationSequenceExhausted;
  }
  *target_operation_seq = control->next_target_operation_seq;
  control->live_target_operation_seq = *target_operation_seq;
  ++control->next_target_operation_seq;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind bind_target_operation(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t target_operation_seq, uint8_t operation_class,
    uint8_t operation_kind, uint64_t reservation_id) {
  if (state == NULL || target_operation_seq == 0 ||
      operation_class != kTargetOperationClassShortStack ||
      operation_kind == 0 || reservation_id == 0 ||
      !state->initialized) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_target_operation_seq != target_operation_seq ||
      control->live_target_reservation_id != 0 ||
      control->live_target_operation_class !=
          kTargetOperationClassInvalid ||
      control->live_target_operation_kind != 0 ||
      control->live_memory_transaction_count != 0) {
    return kStatusOperationInFlight;
  }
  control->live_target_reservation_id = reservation_id;
  control->live_target_operation_class = operation_class;
  control->live_target_operation_kind = operation_kind;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind begin_result_commit(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t *commit_epoch) {
  if (state == NULL || commit_epoch == NULL || producer_operation_seq == 0 ||
      !state->initialized) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_target_operation_seq != producer_operation_seq ||
      control->live_commit_epoch != 0 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->pending_terminal_kind !=
          kTerminalBoundaryInvalid) {
    return kStatusCommitMismatch;
  }
  if (control->live_memory_transaction_count != 0) {
    return kStatusOperationInFlight;
  }
  if (control->live_commit_memory_transaction_count != 0) {
    return kStatusCommitMismatch;
  }
  if (state->result_commit_control.next_commit_epoch == 0)
    return kStatusCommitEpochExhausted;
  *commit_epoch = state->result_commit_control.next_commit_epoch;
  ++state->result_commit_control.next_commit_epoch;
  control->live_target_operation_seq = 0;
  control->live_target_reservation_id = 0;
  control->live_target_operation_class =
      kTargetOperationClassInvalid;
  control->live_target_operation_kind = 0;
  control->live_commit_producer_operation_seq = producer_operation_seq;
  control->live_commit_epoch = *commit_epoch;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind allocate_commit_successor_operation(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t *target_operation_seq) {
  if (state == NULL || target_operation_seq == NULL ||
      producer_operation_seq == 0 || commit_epoch == 0 ||
      !state->initialized) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_commit_producer_operation_seq !=
          producer_operation_seq ||
      control->live_commit_epoch != commit_epoch) {
    return kStatusCommitMismatch;
  }
  if (control->live_target_operation_seq != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->live_memory_transaction_count != 0) {
    return kStatusOperationInFlight;
  }
  if (control->next_target_operation_seq == 0) {
    return kStatusOperationSequenceExhausted;
  }
  if (control->next_target_operation_seq == producer_operation_seq) {
    return kStatusCommitMismatch;
  }
  *target_operation_seq = control->next_target_operation_seq;
  control->live_target_operation_seq = *target_operation_seq;
  ++control->next_target_operation_seq;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind mark_commit_successor_pending_recovery(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq, uint8_t target_kind,
    uint8_t route_kind, uint32_t build_generation) {
  if (state == NULL || producer_operation_seq == 0 || commit_epoch == 0 ||
      target_operation_seq == 0 || !state->initialized ||
      !valid_pending_recovery_metadata(target_kind, route_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_commit_producer_operation_seq !=
          producer_operation_seq ||
      control->live_commit_epoch != commit_epoch ||
      control->live_target_operation_seq != target_operation_seq ||
      control->pending_recovery_operation_seq != 0 ||
      control->pending_recovery_producer_operation_seq != 0 ||
      control->pending_recovery_build_generation != 0 ||
      control->pending_recovery_target_kind !=
          kPendingRecoveryTargetInvalid ||
      control->pending_recovery_route_kind !=
          kPendingRecoveryRouteInvalid ||
      control->pending_recovery_reservation_retained != 0 ||
      control->live_memory_transaction_count != 0) {
    return kStatusCommitMismatch;
  }
  control->pending_recovery_operation_seq = target_operation_seq;
  control->pending_recovery_producer_operation_seq =
      producer_operation_seq;
  control->pending_recovery_build_generation = build_generation;
  control->pending_recovery_target_kind = target_kind;
  control->pending_recovery_route_kind = route_kind;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind mark_pending_recovery_reservation_retained(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t target_operation_seq, uint8_t target_kind,
    uint8_t route_kind) {
  if (state == NULL || target_operation_seq == 0 || !state->initialized ||
      !valid_pending_recovery_metadata(target_kind, route_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_target_operation_seq != target_operation_seq ||
      control->pending_recovery_operation_seq != target_operation_seq ||
      control->pending_recovery_producer_operation_seq == 0 ||
      control->pending_recovery_target_kind != target_kind ||
      control->pending_recovery_route_kind != route_kind ||
      control->pending_recovery_reservation_retained != 0 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->live_commit_epoch != 0 ||
      control->live_memory_transaction_count == 0) {
    return kStatusCommitMismatch;
  }
  control->pending_recovery_reservation_retained = 1;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind complete_pending_recovery_request_retention(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t target_operation_seq, uint8_t target_kind,
    uint8_t route_kind) {
  if (state == NULL || target_operation_seq == 0 || !state->initialized ||
      !valid_pending_recovery_metadata(target_kind, route_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_target_operation_seq != target_operation_seq ||
      control->pending_recovery_operation_seq != target_operation_seq ||
      control->pending_recovery_producer_operation_seq == 0 ||
      control->pending_recovery_target_kind != target_kind ||
      control->pending_recovery_route_kind != route_kind ||
      control->pending_recovery_reservation_retained != 1 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->live_commit_epoch != 0 ||
      control->live_memory_transaction_count == 0) {
    return kStatusCommitMismatch;
  }
  control->pending_recovery_operation_seq = 0;
  control->pending_recovery_producer_operation_seq = 0;
  control->pending_recovery_build_generation = 0;
  control->pending_recovery_target_kind =
      kPendingRecoveryTargetInvalid;
  control->pending_recovery_route_kind =
      kPendingRecoveryRouteInvalid;
  control->pending_recovery_reservation_retained = 0;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind find_pending_recovery(
    const state_v0 &state, uint16_t first_request_control_slot,
    pending_recovery_snapshot_v0 *snapshot) {
  if (!state.initialized || snapshot == NULL ||
      first_request_control_slot >=
          request_owner::kRequestControlCapacity) {
    return kStatusInvalidArgument;
  }
  std::memset(snapshot, 0, sizeof(*snapshot));
  for (uint32_t offset = 0;
       offset < request_owner::kRequestControlCapacity; ++offset) {
    const uint16_t slot = static_cast<uint16_t>(
        (first_request_control_slot + offset) %
        request_owner::kRequestControlCapacity);
    const lane_control_state_v0 &control = state.lane_controls[slot];
    if (!control.live || control.pending_recovery_operation_seq == 0 ||
        control.pending_recovery_reservation_retained != 0) {
      continue;
    }
    const bool producer_commit_active =
        control.live_commit_producer_operation_seq != 0 &&
        control.live_commit_epoch != 0;
    if (producer_commit_active) {
      continue;
    }
    if (!valid_pending_recovery_metadata(
            control.pending_recovery_target_kind,
            control.pending_recovery_route_kind) ||
        control.live_target_operation_seq !=
            control.pending_recovery_operation_seq ||
        control.pending_recovery_producer_operation_seq == 0 ||
        control.live_commit_producer_operation_seq != 0 ||
        control.live_commit_epoch != 0 ||
        control.live_commit_memory_transaction_count != 0) {
      return kStatusCommitMismatch;
    }
    snapshot->owner = control.owner;
    snapshot->target_operation_seq =
        control.pending_recovery_operation_seq;
    snapshot->producer_operation_seq =
        control.pending_recovery_producer_operation_seq;
    snapshot->build_generation =
        control.pending_recovery_build_generation;
    snapshot->request_control_slot = slot;
    snapshot->target_kind =
        control.pending_recovery_target_kind;
    snapshot->route_kind =
        control.pending_recovery_route_kind;
    snapshot->valid = 1;
    return kStatusOk;
  }
  return kStatusInvalidRequestKey;
}

status_kind begin_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t operation_seq) {
  if (state == NULL || operation_seq == 0 || !state->initialized) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  const bool target_transaction =
      control->live_target_operation_seq == operation_seq;
  const bool commit_transaction =
      control->live_commit_producer_operation_seq == operation_seq;
  if (target_transaction == commit_transaction) {
    return kStatusMemoryTransactionMismatch;
  }
  uint16_t &transaction_count =
      target_transaction ? control->live_memory_transaction_count
                         : control->live_commit_memory_transaction_count;
  if (transaction_count == 0xffffu) {
    return kStatusMemoryTransactionOverflow;
  }
  ++transaction_count;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind complete_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t operation_seq) {
  if (state == NULL || operation_seq == 0 || !state->initialized) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  const bool target_transaction =
      control->live_target_operation_seq == operation_seq;
  const bool commit_transaction =
      control->live_commit_producer_operation_seq == operation_seq;
  if (target_transaction == commit_transaction) {
    return kStatusMemoryTransactionMismatch;
  }
  uint16_t &transaction_count =
      target_transaction ? control->live_memory_transaction_count
                         : control->live_commit_memory_transaction_count;
  if (transaction_count == 0) {
    return kStatusMemoryTransactionMismatch;
  }
  // V-only receiver replay of an actually completed old owner after row reuse.
  // No wire fields, allocator policy, counters or hardware timing are added.
  static const bool probe = []() {
    const char *v = std::getenv("VULKAN_SIM_TEST_CONTINUATION_STALE_RESPONSE");
    if (!v || !*v || !std::strcmp(v,"0")) return false;
    if (std::strcmp(v,"1")) std::abort();
    return true;
  }();
  if (probe) {
    if (owner.owner_hw_sid != 0) std::abort(); // bounded single-SM test only
    struct old_response {request_owner::lane_binding_v0 owner; uint32_t seq;};
    static std::map<unsigned, old_response> completed;
    auto old = completed.find(owner.request_control_slot);
    if (old != completed.end() &&
        old->second.owner.request_generation != owner.request_generation) {
      static_assert(std::is_trivially_copyable<state_v0>::value, "snapshot safety");
      std::unique_ptr<state_v0> before(new state_v0);
      std::memcpy(before.get(),state,sizeof(*state));
      const status_kind stale = complete_memory_transaction(
          state, old->second.owner, old->second.seq);
      if (stale != kStatusOwnerMismatch || std::memcmp(before.get(),state,sizeof(*state)))
        std::abort();
      std::printf("CONTINUATION_TEST_OLD_RESPONSE slot=%u old_generation=%u new_generation=%u old_private=%u new_private=%u live_count=%u status=owner_mismatch state_unchanged=1\n",
          owner.request_control_slot,old->second.owner.request_generation,owner.request_generation,
          old->second.owner.private_slot_id,owner.private_slot_id,transaction_count);
    }
    completed[owner.request_control_slot] = {owner,operation_seq};
  }
  --transaction_count;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind begin_terminal_boundary_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind) {
  if (state == NULL || producer_operation_seq == 0 ||
      commit_epoch == 0 || !state->initialized ||
      !valid_terminal_kind(terminal_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->pending_terminal_kind != terminal_kind ||
      control->pending_terminal_producer_operation_seq !=
          producer_operation_seq ||
      control->pending_terminal_commit_epoch != commit_epoch ||
      control->live_target_operation_seq != 0 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->live_commit_epoch != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->live_commit_memory_transaction_count != 0) {
    return kStatusMemoryTransactionMismatch;
  }
  if (control->live_memory_transaction_count == 0xffffu) {
    return kStatusMemoryTransactionOverflow;
  }
  ++control->live_memory_transaction_count;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind complete_terminal_boundary_memory_transaction(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind) {
  if (state == NULL || producer_operation_seq == 0 ||
      commit_epoch == 0 || !state->initialized ||
      !valid_terminal_kind(terminal_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->pending_terminal_kind != terminal_kind ||
      control->pending_terminal_producer_operation_seq !=
          producer_operation_seq ||
      control->pending_terminal_commit_epoch != commit_epoch ||
      control->live_target_operation_seq != 0 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->live_commit_epoch != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->live_commit_memory_transaction_count != 0 ||
      control->live_memory_transaction_count == 0) {
    return kStatusMemoryTransactionMismatch;
  }
  --control->live_memory_transaction_count;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind commit_private_recovery_target_state(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t recovery_target_inflight) {
  if (state == NULL || !state->initialized ||
      producer_operation_seq == 0 || commit_epoch == 0 ||
      recovery_target_inflight > 1) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_commit_producer_operation_seq !=
          producer_operation_seq ||
      control->live_commit_epoch != commit_epoch ||
      control->live_target_operation_seq != 0 ||
      control->live_memory_transaction_count != 0 ||
      control->live_commit_memory_transaction_count != 0) {
    return kStatusCommitMismatch;
  }
  control->private_recovery_target_inflight =
      recovery_target_inflight;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind complete_result_commit(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch) {
  if (state == NULL || producer_operation_seq == 0 || commit_epoch == 0 ||
      !state->initialized) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_commit_producer_operation_seq != producer_operation_seq ||
      control->live_commit_epoch != commit_epoch ||
      control->live_commit_memory_transaction_count != 0) {
    return kStatusCommitMismatch;
  }
  control->live_commit_producer_operation_seq = 0;
  control->live_commit_epoch = 0;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind complete_result_commit_to_terminal(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind) {
  if (state == NULL || producer_operation_seq == 0 ||
      commit_epoch == 0 || !state->initialized ||
      !valid_terminal_kind(terminal_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_commit_producer_operation_seq !=
          producer_operation_seq ||
      control->live_commit_epoch != commit_epoch ||
      control->live_target_operation_seq != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->pending_terminal_kind !=
          kTerminalBoundaryInvalid ||
      control->pending_terminal_producer_operation_seq != 0 ||
      control->pending_terminal_commit_epoch != 0 ||
      control->live_memory_transaction_count != 0 ||
      control->live_commit_memory_transaction_count != 0) {
    return kStatusCommitMismatch;
  }
  control->live_commit_producer_operation_seq = 0;
  control->live_commit_epoch = 0;
  ++state->observed_terminal_pending;
  control->pending_terminal_kind = terminal_kind;
  if (state->replay_events_enabled) state->replay_terminals.set(owner.request_control_slot);
  control->pending_terminal_producer_operation_seq =
      producer_operation_seq;
  control->pending_terminal_commit_epoch = commit_epoch;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind arm_terminal_after_completed_result_commit(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind) {
  if (state == NULL || producer_operation_seq == 0 || commit_epoch == 0 ||
      !state->initialized || !valid_terminal_kind(terminal_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->live_target_operation_seq != 0 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->live_commit_epoch != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->pending_terminal_kind != kTerminalBoundaryInvalid ||
      control->pending_terminal_producer_operation_seq != 0 ||
      control->pending_terminal_commit_epoch != 0 ||
      control->live_memory_transaction_count != 0 ||
      control->live_commit_memory_transaction_count != 0) {
    return kStatusCommitMismatch;
  }
  ++state->observed_terminal_pending;
  control->pending_terminal_kind = terminal_kind;
  if (state->replay_events_enabled) state->replay_terminals.set(owner.request_control_slot);
  control->pending_terminal_producer_operation_seq = producer_operation_seq;
  control->pending_terminal_commit_epoch = commit_epoch;
  ++state->mutation_epoch;
  return kStatusOk;
}

status_kind find_pending_terminal_boundary(
    const state_v0 &state, uint16_t first_request_control_slot,
    terminal_boundary_snapshot_v0 *snapshot) {
  if (!state.initialized || snapshot == NULL ||
      first_request_control_slot >=
          request_owner::kRequestControlCapacity) {
    return kStatusInvalidArgument;
  }
  std::memset(snapshot, 0, sizeof(*snapshot));
  unsigned nominated = request_owner::kRequestControlCapacity;
  if (state.replay_events_enabled) {
    nominated = state.replay_terminals.next(first_request_control_slot);
    if (nominated == request_owner::kRequestControlCapacity)
      nominated = state.replay_terminals.next(0);
    if (rtcore::backend_v1::events::effective_mode(rtcore::simulator_profile::backend_requires_cycle_service()) == rtcore::replay_events::shadow) {
      unsigned reference = request_owner::kRequestControlCapacity;
      for (unsigned offset=0; offset<request_owner::kRequestControlCapacity; ++offset) {
        unsigned i=(first_request_control_slot+offset)%request_owner::kRequestControlCapacity;
        const auto &c=state.lane_controls[i];
        if ((c.live && c.pending_terminal_kind != kTerminalBoundaryInvalid) != state.replay_terminals.contains(i))
          rtcore::replay_events::fail("terminal_membership_shadow");
        if (reference == request_owner::kRequestControlCapacity && c.live &&
            c.pending_terminal_kind != kTerminalBoundaryInvalid) reference=i;
      }
      if (reference != nominated) rtcore::replay_events::fail("terminal_order_shadow");
    } else if (nominated == request_owner::kRequestControlCapacity) {
      return kStatusInvalidRequestKey;
    }
  }

  for (uint32_t offset = 0;
       offset < request_owner::kRequestControlCapacity; ++offset) {
    const uint16_t slot = state.replay_events_enabled && rtcore::backend_v1::events::effective_mode(rtcore::simulator_profile::backend_requires_cycle_service()) == rtcore::replay_events::on
        ? nominated : static_cast<uint16_t>(
        (first_request_control_slot + offset) %
        request_owner::kRequestControlCapacity);
    const lane_control_state_v0 &control = state.lane_controls[slot];
    if (!control.live ||
        control.pending_terminal_kind ==
            kTerminalBoundaryInvalid) {
      continue;
    }
    if (!valid_terminal_kind(control.pending_terminal_kind) ||
        control.pending_terminal_producer_operation_seq == 0 ||
        control.pending_terminal_commit_epoch == 0 ||
        control.live_target_operation_seq != 0 ||
        control.live_commit_producer_operation_seq != 0 ||
        control.live_commit_epoch != 0 ||
        control.pending_recovery_operation_seq != 0 ||
        control.live_commit_memory_transaction_count != 0) {
      return kStatusCommitMismatch;
    }
    snapshot->owner = control.owner;
    snapshot->producer_operation_seq =
        control.pending_terminal_producer_operation_seq;
    snapshot->commit_epoch =
        control.pending_terminal_commit_epoch;
    snapshot->request_control_slot = slot;
    snapshot->terminal_kind = control.pending_terminal_kind;
    snapshot->valid = 1;
    return kStatusOk;
  }
  return kStatusInvalidRequestKey;
}

status_kind consume_terminal_boundary(
    state_v0 *state, const request_owner::lane_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint8_t terminal_kind) {
  if (state == NULL || producer_operation_seq == 0 ||
      commit_epoch == 0 || !state->initialized ||
      !valid_terminal_kind(terminal_kind)) {
    return kStatusInvalidArgument;
  }
  lane_control_state_v0 *control = find_lane_control(state, owner);
  if (control == NULL || !validate_owner_binding(*state, owner)) {
    return kStatusOwnerMismatch;
  }
  if (control->pending_terminal_kind != terminal_kind ||
      control->pending_terminal_producer_operation_seq !=
          producer_operation_seq ||
      control->pending_terminal_commit_epoch != commit_epoch ||
      control->live_target_operation_seq != 0 ||
      control->live_commit_producer_operation_seq != 0 ||
      control->live_commit_epoch != 0 ||
      control->pending_recovery_operation_seq != 0 ||
      control->live_memory_transaction_count != 0 ||
      control->live_commit_memory_transaction_count != 0) {
    return kStatusCommitMismatch;
  }
  --state->observed_terminal_pending;
  control->pending_terminal_kind = kTerminalBoundaryInvalid;
  if (state->replay_events_enabled) state->replay_terminals.clear(owner.request_control_slot);
  control->pending_terminal_producer_operation_seq = 0;
  control->pending_terminal_commit_epoch = 0;
  ++state->mutation_epoch;
  return kStatusOk;
}

const lane_control_state_v0 *find_live_lane_control(
    const state_v0 &state, const request_owner::lane_binding_v0 &owner) {
  if (!validate_owner_binding(state, owner)) return NULL;
  const lane_control_state_v0 &control =
      state.lane_controls[owner.request_control_slot];
  return control.live && bindings_equal(control.owner, owner) ? &control
                                                              : NULL;
}

uint32_t active_resident_count(const state_v0 &state) {
  if (!state.initialized) return 0;
  uint32_t count = 0;
  for (uint32_t slot = 0; slot < request_owner::kResidentWarpCapacity;
       ++slot) {
    count += state.request_control.resident_slots[slot].live ? 1u : 0u;
  }
  return count;
}

uint32_t active_lane_count(const state_v0 &state) {
  if (!state.initialized) return 0;
  uint32_t count = 0;
  for (uint32_t slot = 0; slot < request_owner::kRequestControlCapacity;
       ++slot) {
    count += state.lane_controls[slot].live ? 1u : 0u;
  }
  return count;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusStalePlan: return "stale_plan";
    case kStatusOwnerMismatch: return "owner_mismatch";
    case kStatusInvalidActiveMask: return "invalid_active_mask";
    case kStatusDuplicateWarp: return "duplicate_warp";
    case kStatusResidentCapacityExceeded:
      return "resident_capacity_exceeded";
    case kStatusRequestCapacityExceeded:
      return "request_capacity_exceeded";
    case kStatusRequestGenerationExhausted:
      return "request_generation_exhausted";
    case kStatusInvalidRequestKey: return "invalid_request_key";
    case kStatusInvalidMaskShrink: return "invalid_mask_shrink";
    case kStatusOperationInFlight: return "operation_in_flight";
    case kStatusOperationSequenceExhausted:
      return "operation_sequence_exhausted";
    case kStatusCommitEpochExhausted: return "commit_epoch_exhausted";
    case kStatusCommitMismatch: return "commit_mismatch";
    case kStatusMemoryTransactionOverflow:
      return "memory_transaction_overflow";
    case kStatusMemoryTransactionMismatch:
      return "memory_transaction_mismatch";
    case kStatusRetireNotQuiescent: return "retire_not_quiescent";
  }
  return "unknown";
}

}  // namespace timing_driver
}  // namespace v05
}  // namespace rtcore
