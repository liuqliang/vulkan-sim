#ifndef RTCORE_V05_SELECTED_FETCH_TRANSITION_H
#define RTCORE_V05_SELECTED_FETCH_TRANSITION_H

#include <cstdint>

#include "rtcore_v05_private_state_352_live_bridge.h"
#include "rtcore_v05_target_memory_bridge.h"
#include "rtcore_v05_timing_driver.h"

namespace rtcore {
namespace v05 {
namespace selected_fetch_transition {

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusOwnerMismatch,
  kStatusTimingControlRejected,
  kStatusTargetBackpressure,
  kStatusTargetReservationRejected,
  kStatusMemoryPlanRejected,
};

struct direct_transition_input_v0 {
  private_frontier::owner_binding_v0 owner;
  uint64_t private_slot_base_address;
  typed_node::selected_child_fetch_work_item_v0 selected_fetch;
  typed_node::ray_policy_v0 ray_policy;
  typed_node::replay_cursor_v0 replay_cursor;
  short_stack::entry_v0 pending_parent_resume;
  uint32_t producer_operation_seq;
  uint32_t target_operation_seq;
  uint32_t producer_commit_epoch;
  uint32_t build_generation;
  uint64_t reservation_cycle;
  // Under the default-off Private139 bank-prefetch path, this descriptor is
  // the authority for the Global BVH request address. selected_fetch remains
  // a semantic/reference oracle while the producer migration is completed.
  uint64_t private139_prefetched_address;
  uint16_t private139_prefetched_transaction_bytes;
  uint8_t pending_parent_resume_valid;
  uint8_t producer_commit_required;
  uint8_t candidate_frontier_sector_mask;
  // continuation-megakernel owns the persistent operands in the finite
  // private-139 SRAM.  The caller pays the local bank read before invoking
  // this transition and supplies the resulting semantic projection here.
  // resident-megakernel leaves this bit clear and retains Shared-352 reads.
  uint8_t private139_projection_valid;
  private_frontier::root_private_operands_v0 private139_root_projection;
  private_frontier::instance_shader_projection_v0
      private139_current_instance_projection;
  uint8_t candidate_private139_direct;
  uint8_t private139_prefetched_payload_kind;
  uint8_t private139_prefetched_valid;
  uint8_t reserved_zero[2];
};

struct accepted_transition_v0 {
  fetch_target::reservation_receipt_v0 reservation;
  target_memory::raw_read_plan_v0 raw_read_plan;
  rtcore::v05::private_state_352::live_bridge::read_request_plan_v1
      private_state_352_request_plan;
  uint32_t producer_operation_seq;
  uint32_t target_operation_seq;
  uint8_t target_kind;
  uint8_t valid;
  uint8_t candidate_private139_direct;
  uint8_t reserved_zero[1];
};

status_kind try_accept_direct(
    timing_driver::state_v0 *timing_state,
    fetch_target::engine_state_v0 *target_state,
    const direct_transition_input_v0 &input,
    accepted_transition_v0 *accepted);

const char *status_name(status_kind status);

}  // namespace selected_fetch_transition
}  // namespace v05
}  // namespace rtcore

#endif
