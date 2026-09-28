#include "rtcore_v05_conservation_recorder.h"
#include "rtcore_v05_request_owner_binding.h"

#include <cassert>
#include <cstdint>

namespace audit = rtcore::v05::conservation;
namespace owner = rtcore::v05::request_owner;

#if RTCORE_SEMANTIC_AUDIT
static audit::lane_event_v0 lane_event(
    const rtcore::v05::private_frontier::owner_binding_v0 &binding,
    audit::event_kind event) {
  audit::lane_event_v0 value = {};
  value.owner = binding;
  value.cycle = 10;
  value.operation_seq = 7;
  value.commit_epoch = 3;
  value.transport_id = 11;
  value.item_id = 0;
  value.item_count = 1;
  value.event = event;
  value.detail_kind = 2;
  return value;
}

static audit::warp_event_v0 warp_event(audit::event_kind event,
                                       uint32_t lane_mask) {
  audit::warp_event_v0 value = {};
  value.cycle = 20;
  value.owner_hw_sid = 2;
  value.warp_uid = 100;
  value.warp_id = 4;
  value.resident_warp_slot = 0;
  value.resident_generation = 1;
  value.completion_transaction_generation = 1;
  value.active_mask = 3;
  value.lane_mask = lane_mask;
  value.event = event;
  return value;
}
#endif

int main() {
#if !RTCORE_SEMANTIC_AUDIT
  assert(!audit::compiled());
  assert(!audit::enabled());
  audit::lane_event_v0 unused = {};
  assert(audit::emit_lane_event(unused));
  return 0;
#else
  assert(audit::compiled());
  assert(audit::enabled());
  assert(audit::mode() == audit::kAuditBoundary);

  owner::allocator_state_v0 state;
  owner::initialize_allocator(&state);
  owner::warp_identity_v0 identity = {};
  identity.owner_hw_sid = 2;
  identity.warp_uid = 100;
  identity.warp_id = 4;
  identity.active_mask = 3;
  owner::new_warp_plan_v0 plan = {};
  assert(owner::prepare_new_warp(state, identity, &plan) == owner::kStatusOk);
  assert(owner::commit_new_warp(&state, plan) == owner::kStatusOk);
  const rtcore::v05::private_frontier::owner_binding_v0 binding =
      owner::make_private_frontier_owner(plan.lane_bindings[0]);

  assert(audit::emit_warp_event(warp_event(audit::kEventWarpAdmit, 3)));

  audit::lane_event_v0 reserved = lane_event(binding, audit::kEventTargetReserved);
  reserved.item_count = 0;
  assert(audit::emit_lane_event(reserved));
  audit::lane_event_v0 ready = reserved;
  ready.event = audit::kEventTargetReady;
  assert(audit::emit_lane_event(ready));
  audit::lane_event_v0 operation = reserved;
  operation.event = audit::kEventTypedOperation;
  assert(audit::emit_lane_event(operation));

  assert(audit::emit_lane_event(lane_event(binding, audit::kEventMemoryRequest)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventMemoryResponse)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventResultCommitBegin)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventResultCommitAck)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventPublicationArm)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventPublicationAck)));

  audit::lane_event_v0 completion = lane_event(binding, audit::kEventLaneCompletion);
  completion.item_count = 0;
  assert(audit::emit_lane_event(completion));
  assert(audit::emit_warp_event(warp_event(audit::kEventWarpCompletion, 3)));
  assert(audit::emit_warp_event(warp_event(audit::kEventResubmit, 2)));
  assert(audit::emit_warp_event(warp_event(audit::kEventWarpCompletion, 2)));
  assert(audit::emit_warp_event(warp_event(audit::kEventTerminalRelease, 2)));
  assert(audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  return 0;
#endif
}
