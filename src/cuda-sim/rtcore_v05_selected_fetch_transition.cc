#include "rtcore_v05_selected_fetch_transition.h"

#include <cstddef>
#include <cstring>
#include <limits>

#include "rtcore_v05_generation2.h"

namespace rtcore {
namespace v05 {
namespace selected_fetch_transition {
namespace {

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  if (bytes == NULL) return false;
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool make_request_owner(
    const private_frontier::owner_binding_v0 &private_owner,
    request_owner::lane_binding_v0 *request_binding) {
  if (request_binding == NULL || private_owner.request_identity == 0 ||
      private_owner.generation == 0 ||
      private_owner.generation > request_owner::kRequestGenerationMax ||
      private_owner.resident_warp_id >=
          request_owner::kResidentWarpCapacity ||
      private_owner.private_slot_id >
          std::numeric_limits<uint16_t>::max() ||
      private_owner.lane_id >= request_owner::kLaneCapacity ||
      !bytes_are_zero(private_owner.reserved_zero,
                      sizeof(private_owner.reserved_zero))) {
    return false;
  }
  request_owner::internal_request_key_fields_v0 fields = {};
  if (request_owner::unpack_internal_request_key(
          private_owner.request_identity, &fields) !=
          request_owner::kStatusOk ||
      fields.resident_warp_slot != private_owner.resident_warp_id ||
      (request_owner::internal_request_key_encodes_lane_id() &&
       fields.lane_id != private_owner.lane_id) ||
      fields.request_generation != private_owner.generation) {
    return false;
  }
  *request_binding = request_owner::lane_binding_v0();
  request_binding->packed_request_key =
      private_owner.request_identity;
  request_binding->owner_hw_sid = private_owner.owner_hw_sid;
  request_binding->request_control_slot =
      fields.request_control_slot;
  request_binding->request_generation =
      fields.request_generation;
  request_binding->private_slot_id =
      static_cast<uint16_t>(private_owner.private_slot_id);
  request_binding->resident_warp_slot =
      fields.resident_warp_slot;
  request_binding->lane_id = private_owner.lane_id;
  return private_frontier::owners_equal(
      request_owner::make_private_frontier_owner(*request_binding),
      private_owner);
}

bool target_backpressure(fetch_target::status_kind status) {
  return status == fetch_target::kStatusCapacityBackpressure ||
         status ==
             fetch_target::kStatusReservationBudgetBackpressure;
}

uint8_t target_consumer(fetch_target::target_kind target) {
  switch (target) {
    case fetch_target::kTargetNode:
      return private_state_384::operand_plan::kConsumerNode;
    case fetch_target::kTargetPrimitive:
      return private_state_384::operand_plan::kConsumerPrimitive;
    case fetch_target::kTargetInstance:
      return private_state_384::operand_plan::kConsumerInstance;
    case fetch_target::kTargetInvalid:
      return private_state_384::operand_plan::kConsumerInvalid;
  }
  return private_state_384::operand_plan::kConsumerInvalid;
}

}  // namespace

static status_kind try_accept_direct_in_place_impl(
    timing_driver::state_v0 *timing_state,
    fetch_target::engine_state_v0 *target_state,
    const direct_transition_input_v0 &input,
    accepted_transition_v0 *accepted) {
  const bool preallocated_successor =
      input.target_operation_seq != 0;
  if (timing_state == NULL || target_state == NULL || accepted == NULL ||
      !timing_state->initialized || target_state->initialized != 1 ||
      input.producer_operation_seq == 0 ||
      input.producer_commit_required > 1 ||
      (preallocated_successor
           ? input.producer_commit_required != 1 ||
                 input.producer_commit_epoch == 0
           : input.producer_commit_required != 0 ||
                 input.producer_commit_epoch != 0) ||
      (input.candidate_frontier_sector_mask & ~0x7u) != 0 ||
      input.candidate_private139_direct > 1 ||
      input.private139_prefetched_valid > 1 ||
      (input.private139_prefetched_valid != 0 &&
       input.candidate_private139_direct == 0) ||
      !bytes_are_zero(input.reserved_zero,
                      sizeof(input.reserved_zero)) ||
      input.private_slot_base_address == 0 ||
      !rtcore::v05::generation2::enabled()) {
    return kStatusInvalidArgument;
  }
  *accepted = accepted_transition_v0();

  request_owner::lane_binding_v0 request_binding = {};
  if (!make_request_owner(input.owner, &request_binding) ||
      timing_driver::find_live_lane_control(
          *timing_state, request_binding) == NULL) {
    return kStatusOwnerMismatch;
  }
  uint32_t target_operation_seq = input.target_operation_seq;
  if (preallocated_successor) {
    const timing_driver::lane_control_state_v0 *control =
        timing_driver::find_live_lane_control(
            *timing_state, request_binding);
    if (control == NULL ||
        control->live_target_operation_seq != target_operation_seq ||
        control->live_commit_producer_operation_seq !=
            input.producer_operation_seq ||
        control->live_commit_epoch != input.producer_commit_epoch ||
        control->live_target_reservation_id != 0 ||
        control->live_memory_transaction_count != 0) {
      return kStatusTimingControlRejected;
    }
  } else if (timing_driver::allocate_target_operation(
                 timing_state, request_binding,
                 &target_operation_seq) != timing_driver::kStatusOk) {
    return kStatusTimingControlRejected;
  }
  if (target_operation_seq == input.producer_operation_seq) {
    return kStatusTimingControlRejected;
  }

  fetch_target::selected_fetch_reservation_input_v0
      reservation_input = {};
  reservation_input.owner = input.owner;
  reservation_input.selected_fetch = input.selected_fetch;
  reservation_input.forwarded_ray_policy = input.ray_policy;
  reservation_input.target_operation_seq = target_operation_seq;
  reservation_input.producer_operation_seq =
      preallocated_successor ? input.producer_operation_seq : 0;
  reservation_input.producer_commit_epoch =
      preallocated_successor ? input.producer_commit_epoch : 0;
  reservation_input.build_generation = input.build_generation;
  if (!fetch_target::encode_replay_cursor(
          input.replay_cursor,
          &reservation_input.replay_control)) {
    return kStatusInvalidArgument;
  }
  reservation_input.pending_parent_resume =
      input.pending_parent_resume;
  reservation_input.pending_parent_resume_valid =
      input.pending_parent_resume_valid;
  reservation_input.producer_commit_required =
      input.producer_commit_required;
  reservation_input.required_operand_mask = static_cast<uint8_t>(
      fetch_target::kOperandTargetReferenceValid |
      fetch_target::kOperandRawPayloadValid |
      fetch_target::kOperandMutableRayValid |
      fetch_target::kOperandRayPolicyValid |
      fetch_target::kOperandDecodeContextValid |
      fetch_target::kOperandCommittedHitValid);
  reservation_input.forwarded_operand_mask =
      fetch_target::kOperandRayPolicyValid;

  fetch_target::reservation_input_v0 lowered_reservation = {};
  const fetch_target::status_kind lower_status =
      fetch_target::lower_selected_fetch(
          reservation_input, &lowered_reservation);
  if (lower_status != fetch_target::kStatusOk)
    return kStatusTargetReservationRejected;
  if (input.private139_prefetched_valid != 0) {
    if (input.private139_prefetched_address == 0 ||
        (input.private139_prefetched_address & uint64_t{0x3f}) != 0 ||
        input.private139_prefetched_transaction_bytes !=
            lowered_reservation.raw_payload_bytes ||
        input.private139_prefetched_payload_kind !=
            lowered_reservation.target_reference.payload_kind) {
      return kStatusMemoryPlanRejected;
    }
    // The transaction consumes the address produced from timed Private A/F.
    // The old selected_fetch sum is checked as a differential oracle only.
    if (lowered_reservation.raw_payload_base_address !=
        input.private139_prefetched_address) {
      return kStatusMemoryPlanRejected;
    }
    lowered_reservation.raw_payload_base_address =
        input.private139_prefetched_address;
  }
  fetch_target::reservation_receipt_v0 reservation = {};
  const fetch_target::status_kind reserve_status =
      fetch_target::try_reserve(
          target_state, lowered_reservation,
          input.reservation_cycle, &reservation);
  if (target_backpressure(reserve_status)) {
    return kStatusTargetBackpressure;
  }
  if (reserve_status != fetch_target::kStatusOk) {
    return kStatusTargetReservationRejected;
  }

  target_memory::raw_read_plan_v0 raw_read_plan = {};
  rtcore::v05::private_state_352::live_bridge::read_request_plan_v1
      private_state_352_request_plan = {};
  if (input.candidate_private139_direct != 0) {
    fetch_target::reservation_receipt_v0 updated_reservation = {};
    if (fetch_target::configure_private139_target_slot_in_place(
            target_state, reservation,
            input.selected_fetch.decode_context,
            &updated_reservation) !=
        fetch_target::kStatusOk)
      return kStatusMemoryPlanRejected;
    reservation = updated_reservation;
  } else {
    namespace production = rtcore::v05::private_state_352;
    namespace production_bridge =
        rtcore::v05::private_state_352::live_bridge;
    const fetch_target::target_kind target =
        static_cast<fetch_target::target_kind>(
            reservation.target_kind);
    const uint8_t consumer = target_consumer(target);
    production_bridge::read_input_v1 read_input = {};
    read_input.private_layout_profile_id = production::runtime_layout_profile_id();
    read_input.owner = input.owner;
    read_input.private_slot_base_address =
        input.private_slot_base_address;
    read_input.issue_cycle = input.reservation_cycle;
    read_input.operation_sequence = reservation.target_operation_seq;
    read_input.bvh_format_profile_id =
        reservation.bvh_format_profile_id;
    read_input.reservation_generation = reservation.slot_generation;
    read_input.storage_profile =
        private_storage::kProfileGeneration2Shared352;
    read_input.consumer = consumer;
    read_input.operation =
        private_state_384::operand_plan::kOperationDefault;
    read_input.completion_reason =
        private_state_384::operand_plan::kCompletionReasonNone;
    read_input.destination =
        RTCORE_MEMORY_DESTINATION_TARGET_QUEUE_FILL;
    read_input.memory_op_seq_base = static_cast<uint8_t>(
        reservation.raw_chunk_count + 1u);
    read_input.frontier_sector_mask =
        input.candidate_frontier_sector_mask;
    fetch_target::reservation_receipt_v0 updated_reservation = {};
    if (consumer ==
            private_state_384::operand_plan::kConsumerInvalid ||
        input.private_slot_base_address == 0 ||
        production_bridge::prepare_read_requests(
            read_input, &private_state_352_request_plan) !=
            production_bridge::kStatusOk ||
        fetch_target::configure_private_state_352_slot_in_place(
            target_state, reservation,
            private_state_352_request_plan,
            &updated_reservation) != fetch_target::kStatusOk) {
      return kStatusMemoryPlanRejected;
    }
    reservation = updated_reservation;
  }
  if (target_memory::prepare_raw_read_plan(
          reservation, &raw_read_plan) != target_memory::kStatusOk) {
    return kStatusMemoryPlanRejected;
  }

  const unsigned transaction_count =
      static_cast<unsigned>(raw_read_plan.chunk_count) +
      private_state_352_request_plan.request_count;
  for (unsigned index = 0; index < transaction_count; ++index) {
    if (timing_driver::begin_memory_transaction(
            timing_state, request_binding,
            target_operation_seq) != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }
  }

  accepted->reservation = reservation;
  accepted->raw_read_plan = raw_read_plan;
  accepted->private_state_352_request_plan =
      private_state_352_request_plan;
  accepted->producer_operation_seq =
      input.producer_operation_seq;
  accepted->target_operation_seq = target_operation_seq;
  accepted->target_kind = reservation.target_kind;
  accepted->candidate_private139_direct =
      input.candidate_private139_direct;
  accepted->valid = 1;
  return kStatusOk;
}

status_kind try_accept_direct_in_place(
    timing_driver::state_v0 *staged_timing_state,
    fetch_target::engine_state_v0 *staged_target_state,
    const direct_transition_input_v0 &input,
    accepted_transition_v0 *accepted) {
  return try_accept_direct_in_place_impl(
      staged_timing_state, staged_target_state, input, accepted);
}

status_kind try_accept_direct(
    timing_driver::state_v0 *timing_state,
    fetch_target::engine_state_v0 *target_state,
    const direct_transition_input_v0 &input,
    accepted_transition_v0 *accepted) {
  if (timing_state == NULL || target_state == NULL) {
    return kStatusInvalidArgument;
  }
  timing_driver::state_v0 staged_timing = *timing_state;
  fetch_target::engine_state_v0 staged_target = *target_state;
  const status_kind status = try_accept_direct_in_place_impl(
      &staged_timing, &staged_target, input, accepted);
  if (status == kStatusOk) {
    *timing_state = staged_timing;
    *target_state = staged_target;
  }
  return status;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk:
      return "ok";
    case kStatusInvalidArgument:
      return "invalid_argument";
    case kStatusOwnerMismatch:
      return "owner_mismatch";
    case kStatusTimingControlRejected:
      return "timing_control_rejected";
    case kStatusTargetBackpressure:
      return "target_backpressure";
    case kStatusTargetReservationRejected:
      return "target_reservation_rejected";
    case kStatusMemoryPlanRejected:
      return "memory_plan_rejected";
  }
  return "unknown";
}

}  // namespace selected_fetch_transition
}  // namespace v05
}  // namespace rtcore
