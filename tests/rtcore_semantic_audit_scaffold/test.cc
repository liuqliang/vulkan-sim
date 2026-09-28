#include "rtcore_v05_conservation_recorder.h"
#include "rtcore_v05_request_owner_binding.h"
#include "rtcore_v05_shadow_trace_input.h"

#include <cassert>
#include <cstdint>
#include <cstring>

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
                                       uint32_t lane_mask,
                                       uint32_t warp_uid = 100,
                                       uint32_t resident_generation = 1,
                                       uint32_t active_mask = 3) {
  audit::warp_event_v0 value = {};
  value.cycle = 20;
  value.owner_hw_sid = 2;
  value.warp_uid = warp_uid;
  value.warp_id = 4;
  value.resident_warp_slot = 0;
  value.resident_generation = resident_generation;
  value.completion_transaction_generation = 1;
  value.active_mask = active_mask;
  value.lane_mask = lane_mask;
  value.event = event;
  return value;
}

static uint64_t fingerprint(
    const std::array<uint32_t, rtcore::abi_v04::kWordCount> &words) {
  uint64_t value = UINT64_C(1469598103934665603);
  for (size_t index = 0; index < words.size(); ++index) {
    value ^= words[index];
    value *= UINT64_C(1099511628211);
  }
  return value;
}

static void observe_restore_edges() {
  rtcore::abi_v04::shadow::trace_input_values input = {};
  input.context_address = UINT64_C(0x100002000);
  input.traversable_reference = UINT64_C(0x400008000);
  input.world_ray_origin_fp32[0] = 0x3f800000u;
  input.world_ray_origin_fp32[1] = 0x40000000u;
  input.world_ray_origin_fp32[2] = 0x40400000u;
  input.ray_tmin_fp32 = 0x3dcccccd;
  input.world_ray_direction_fp32[0] = 0;
  input.world_ray_direction_fp32[1] = 0;
  input.world_ray_direction_fp32[2] = 0x3f800000u;
  input.launch_ray_tmax_fp32 = 0x42c80000u;
  input.ray_flags = 5;
  input.cull_mask = 0x7f;
  input.sbt_record_offset = 3;
  input.sbt_record_stride = 4;
  input.miss_index = 2;
  std::array<uint32_t, rtcore::abi_v04::kWordCount> public_words = {};
  assert(rtcore::abi_v04::shadow::pack_trace_input_words(input, &public_words));
  rtcore::abi_v04::shadow::trace_input_values reconstructed = {};
  assert(rtcore::abi_v04::shadow::unpack_trace_input_words(
      public_words, &reconstructed));
  std::array<uint32_t, rtcore::abi_v04::kWordCount> rebuilt_words = {};
  assert(rtcore::abi_v04::shadow::pack_trace_input_words(
      reconstructed, &rebuilt_words));
  const uint64_t expected = fingerprint(public_words);
  const uint64_t actual = fingerprint(rebuilt_words);
  assert(expected == actual);
  assert(audit::observe_foundation_restore(
      audit::kRestoreAdmissionMaterialize, expected, actual));
  assert(audit::observe_foundation_restore(
      audit::kRestoreInstanceEnterDerive, expected, actual));
  assert(audit::observe_foundation_restore(
      audit::kRestoreInstanceReturnRebuild, expected, actual));
  assert(audit::observe_foundation_restore(
      audit::kRestoreShaderReturnResume, expected, actual));
  assert(audit::observe_foundation_restore(
      audit::kRestoreMultiInstanceReenter, expected, actual));
}

static void observe_admission_backpressure() {
  owner::allocator_state_v0 state;
  owner::initialize_allocator(&state);
  const uint32_t capacity = owner::configured_resident_warp_capacity();
  for (uint32_t index = 0; index < capacity; ++index) {
    owner::warp_identity_v0 id = {};
    id.owner_hw_sid = 7;
    id.warp_uid = 1000 + index;
    id.warp_id = index;
    id.active_mask = 1;
    owner::new_warp_plan_v0 plan = {};
    assert(owner::prepare_new_warp(state, id, &plan) == owner::kStatusOk);
    assert(owner::commit_new_warp(&state, plan) == owner::kStatusOk);
  }
  const owner::allocator_state_v0 full = state;
  owner::warp_identity_v0 overflow_id = {};
  overflow_id.owner_hw_sid = 7;
  overflow_id.warp_uid = 9000;
  overflow_id.warp_id = capacity + 1;
  overflow_id.active_mask = 1;
  owner::new_warp_plan_v0 overflow = {};
  const bool rejected = owner::prepare_new_warp(state, overflow_id, &overflow) ==
                        owner::kStatusResidentCapacityExceeded;
  const bool stable = std::memcmp(&state, &full, sizeof(state)) == 0;
  assert(rejected && stable);
  assert(audit::observe_foundation_backpressure(rejected, stable, true));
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
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));

  audit::lane_event_v0 reserved = lane_event(binding, audit::kEventTargetReserved);
  reserved.item_count = 0;
  assert(audit::emit_lane_event(reserved));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  audit::lane_event_v0 ready = reserved;
  ready.event = audit::kEventTargetReady;
  assert(audit::emit_lane_event(ready));
  audit::lane_event_v0 operation = reserved;
  operation.event = audit::kEventTypedOperation;
  assert(audit::emit_lane_event(operation));

  assert(audit::emit_lane_event(lane_event(binding, audit::kEventMemoryRequest)));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventMemoryResponse)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventResultCommitBegin)));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventResultCommitAck)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventPublicationArm)));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  assert(audit::observe_foundation_backpressure(true, true, true));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventPublicationAck)));

  audit::lane_event_v0 completion = lane_event(binding, audit::kEventLaneCompletion);
  completion.item_count = 0;
  assert(audit::emit_lane_event(completion));
  assert(audit::emit_warp_event(warp_event(audit::kEventWarpCompletion, 3)));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  assert(audit::emit_warp_event(warp_event(audit::kEventResubmit, 2)));
  assert(audit::emit_warp_event(warp_event(audit::kEventWarpCompletion, 2)));
  assert(audit::emit_warp_event(warp_event(audit::kEventTerminalRelease, 2)));
  assert(audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));

  owner::release_warp_plan_v0 release = {};
  assert(owner::prepare_release_warp(
             state, plan.resident_warp_slot, identity.owner_hw_sid,
             identity.warp_uid, identity.warp_id, &release) ==
         owner::kStatusOk);
  assert(owner::commit_release_warp(&state, release) == owner::kStatusOk);
  owner::warp_identity_v0 reused_identity = identity;
  owner::new_warp_plan_v0 reused_plan = {};
  bool physical_slot_reused = false;
  for (uint32_t attempt = 1;
       attempt <= owner::configured_resident_warp_capacity(); ++attempt) {
    reused_identity.warp_uid = 100 + attempt;
    reused_identity.warp_id = 4 + attempt;
    reused_identity.active_mask = 1;
    owner::new_warp_plan_v0 candidate = {};
    assert(owner::prepare_new_warp(state, reused_identity, &candidate) ==
           owner::kStatusOk);
    assert(owner::commit_new_warp(&state, candidate) == owner::kStatusOk);
    if (candidate.resident_warp_slot == plan.resident_warp_slot) {
      reused_plan = candidate;
      physical_slot_reused = true;
      break;
    }
    owner::release_warp_plan_v0 intermediate_release = {};
    assert(owner::prepare_release_warp(
               state, candidate.resident_warp_slot,
               reused_identity.owner_hw_sid, reused_identity.warp_uid,
               reused_identity.warp_id, &intermediate_release) ==
           owner::kStatusOk);
    assert(owner::commit_release_warp(&state, intermediate_release) ==
           owner::kStatusOk);
  }
  assert(physical_slot_reused);
  assert(reused_plan.resident_warp_slot == plan.resident_warp_slot);
  assert(audit::observe_foundation_legal_reuse());
  const uint32_t reused_generation =
      reused_plan.lane_bindings[0].request_generation;
  assert(audit::emit_warp_event(warp_event(
      audit::kEventWarpAdmit, 1, reused_identity.warp_uid,
      reused_generation, 1)));
  assert(audit::emit_warp_event(warp_event(
      audit::kEventWarpCompletion, 1, reused_identity.warp_uid,
      reused_generation, 1)));
  assert(audit::emit_warp_event(warp_event(
      audit::kEventTerminalRelease, 1, reused_identity.warp_uid,
      reused_generation, 1)));
  assert(audit::emit_warp_event(warp_event(
      audit::kEventRetire, 1, reused_identity.warp_uid,
      reused_generation, 1)));

  observe_restore_edges();
  observe_admission_backpressure();
  assert(audit::emit_foundation_closure());
  return 0;
#endif
}
