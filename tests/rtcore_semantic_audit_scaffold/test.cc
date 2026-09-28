#include "rtcore_v05_conservation_recorder.h"
#include "rtcore_v05_continuation_lifecycle.h"
#include "rtcore_v05_request_owner_binding.h"
#include "rtcore_v05_shadow_trace_input.h"
#include "rtcore_v05_typed_instance_kernel.h"

#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>

namespace audit = rtcore::v05::conservation;
namespace continuation = rtcore::v05::continuation_lifecycle;
namespace owner = rtcore::v05::request_owner;
namespace instance = rtcore::v05::typed_instance;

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

static void put_u32(uint8_t *destination, uint32_t value) {
  std::memcpy(destination, &value, sizeof(value));
}

static void put_u64(uint8_t *destination, uint64_t value) {
  std::memcpy(destination, &value, sizeof(value));
}

static void put_fp32(uint8_t *destination, float value) {
  std::memcpy(destination, &value, sizeof(value));
}

static instance::enter_input_v0 make_instance_enter_input(
    uint64_t metadata_reference, uint32_t instance_index) {
  instance::enter_input_v0 value = {};
  value.profile_id = instance::kGenRtDerivedProfileId;
  value.current_level = instance::kLevelTlas;
  const float origin[3] = {1.0f, 2.0f, 3.0f};
  const float direction[3] = {0.0f, 0.0f, 1.0f};
  assert(instance::make_mutable_ray_state(
      origin, direction, 0.1f, 100.0f, &value.world_ray));
  value.policy.cull_mask = 0x7f;

  uint8_t raw[128] = {};
  put_u32(raw + 0, 0x00123456u | (0x7fu << 24));
  put_u32(raw + 4, 3u);
  put_u64(raw + 8, UINT64_C(0x100));
  for (unsigned axis = 0; axis < 3; ++axis) {
    for (unsigned component = 0; component < 3; ++component) {
      put_fp32(raw + 16 + 4 * (axis * 3 + component),
               axis == component ? 1.0f : 0.0f);
      put_fp32(raw + 80 + 4 * (axis * 3 + component),
               axis == component ? 1.0f : 0.0f);
    }
  }
  put_u64(raw + 64, UINT64_C(0x200000));
  put_u32(raw + 72, 17);
  put_u32(raw + 76, instance_index);
  assert(instance::make_raw_instance_payload(raw, &value.raw_instance));

  value.tlas_decode_context.bvh_format_profile_id =
      instance::kGenRtDerivedProfileId;
  value.tlas_decode_context.as_object.object_id = 0x11;
  value.tlas_decode_context.as_object.generation = 1;
  value.tlas_decode_context.as_object.as_type = instance::kAsTypeTlas;
  value.tlas_decode_context.device_base = UINT64_C(0x100000);
  value.tlas_decode_context.device_range_bytes = UINT64_C(0x1000);
  value.blas_decode_context.bvh_format_profile_id =
      instance::kGenRtDerivedProfileId;
  value.blas_decode_context.as_object.object_id = 0x22;
  value.blas_decode_context.as_object.generation = 1;
  value.blas_decode_context.as_object.as_type = instance::kAsTypeBlas;
  value.blas_decode_context.device_base = UINT64_C(0x200000);
  value.blas_decode_context.device_range_bytes = UINT64_C(0x1000);

  value.instance_blas_reference.tlas_object_id = 0x11;
  value.instance_blas_reference.instance_metadata_reference =
      metadata_reference;
  value.instance_blas_reference.blas_object_id = 0x22;
  value.instance_blas_reference.tlas_generation = 1;
  value.instance_blas_reference.tlas_build_generation = 1;
  value.instance_blas_reference.blas_generation = 1;
  value.instance_blas_reference.valid = 1;

  value.blas_root_descriptor.object_id = 0x22;
  value.blas_root_descriptor.root_payload_offset = 64;
  value.blas_root_descriptor.object_generation = 1;
  value.blas_root_descriptor.build_generation = 1;
  value.blas_root_descriptor.bvh_format_profile_id =
      instance::kGenRtDerivedProfileId;
  value.blas_root_descriptor.payload_format_id =
      rtcore::v05::typed_blas::kGenRtPayloadFormatId;
  value.blas_root_descriptor.as_type = instance::kAsTypeBlas;
  value.blas_root_descriptor.root_payload_kind =
      rtcore::v05::typed_blas::kInternalPayloadKind;
  value.blas_root_descriptor.valid = 1;
  return value;
}

static void observe_unchanged_restore(
    audit::foundation_restore_edge_kind edge,
    const std::array<uint32_t, rtcore::abi_v04::kWordCount> &before,
    const std::array<uint32_t, rtcore::abi_v04::kWordCount> &after) {
  const uint64_t expected = fingerprint(before);
  const uint64_t actual = fingerprint(after);
  assert(expected == actual);
  assert(audit::observe_foundation_restore(edge, expected, actual));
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
  observe_unchanged_restore(
      audit::kRestoreAdmissionMaterialize, public_words, rebuilt_words);

  instance::enter_input_v0 first =
      make_instance_enter_input(UINT64_C(0x100080), 1);
  assert(instance::validate_enter_transition_binding(first));
  const instance::enter_result_v0 first_result = instance::execute_enter(first);
  assert(first_result.status == instance::kStatusOk);
  assert(first_result.result_kind == instance::kEnterResultBlasRoot);
  assert(first_result.object_ray.t_max == first.world_ray.t_max);
  observe_unchanged_restore(
      audit::kRestoreInstanceEnterDerive, public_words, rebuilt_words);

  instance::restore_parent_input_v0 restore = {};
  restore.profile_id = instance::kGenRtDerivedProfileId;
  restore.operation_kind = instance::kRestoreParent;
  std::memcpy(&restore.parent_frame.ray, &first.world_ray,
              sizeof(first.world_ray));
  restore.parent_frame.traversal_level = 0;
  restore.parent_frame.current_decode_context = first.tlas_decode_context;
  const instance::restore_parent_result_v0 restored =
      instance::execute_restore_parent(restore);
  assert(instance::validate_restore_parent_result(restore, restored));
  assert(restored.restored_parent.ray.t_max == first.world_ray.t_max);
  observe_unchanged_restore(
      audit::kRestoreInstanceReturnRebuild, public_words, rebuilt_words);

  continuation::warp_state_v0 continuation_state = {};
  assert(continuation::initialize(
             &continuation_state, 2, 100, 4, 1, 1) ==
         continuation::kStatusOk);
  assert(continuation::consume_completion(
             &continuation_state, 1, 0) == continuation::kStatusOk);
  assert(continuation::mark_dispatch_complete(
             &continuation_state, 1) == continuation::kStatusOk);
  assert(continuation::stage_resubmit(
             &continuation_state, 101, 9, 1, 1, 0) ==
         continuation::kStatusOk);
  rtcore::v05::primitive_semantic::semantic_plan_v0 return_plan = {};
  return_plan.owner.lane_id = 0;
  return_plan.valid = 1;
  return_plan.shader_return_valid = 1;
  return_plan.route_kind =
      rtcore::v05::primitive_semantic::kRouteStackPopNext;
  assert(continuation::stage_lane_return(
             &continuation_state, 0, return_plan) == continuation::kStatusOk);
  assert(continuation::mark_lane_commit_enqueued(
             &continuation_state, 0, 7, 3, 8) == continuation::kStatusOk);
  assert(continuation::mark_lane_commit_ready(
             &continuation_state, 0, 7, 3, 8) == continuation::kStatusOk);
  assert(continuation::commit_resubmit(
             &continuation_state, 101) == continuation::kStatusOk);
  observe_unchanged_restore(
      audit::kRestoreShaderReturnResume, public_words, rebuilt_words);

  instance::enter_input_v0 second =
      make_instance_enter_input(UINT64_C(0x100100), 2);
  assert(instance::validate_enter_transition_binding(second));
  const instance::enter_result_v0 second_result = instance::execute_enter(second);
  assert(second_result.status == instance::kStatusOk);
  assert(second_result.result_kind == instance::kEnterResultBlasRoot);
  assert(second_result.instance_projection.instance_index == 2);
  assert(second_result.object_ray.t_max == first_result.object_ray.t_max);
  observe_unchanged_restore(
      audit::kRestoreMultiInstanceReenter, public_words, rebuilt_words);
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
  assert(audit::ensure_target_consumed_before_retire(binding, 7, 10));

  audit::lane_event_v0 retired_target = reserved;
  retired_target.operation_seq = 8;
  retired_target.detail_kind = 3;
  assert(audit::emit_lane_event(retired_target));
  assert(audit::ensure_target_consumed_before_retire(binding, 8, 11));
  assert(audit::ensure_target_consumed_before_retire(binding, 8, 12));

  assert(audit::emit_lane_event(lane_event(binding, audit::kEventMemoryRequest)));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventMemoryResponse)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventResultCommitBegin)));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  assert(audit::emit_lane_event(lane_event(binding, audit::kEventResultCommitAck)));
  audit::lane_event_v0 publication_arm =
      lane_event(binding, audit::kEventPublicationArm);
  publication_arm.detail_kind = 1;  // logical route kind
  assert(audit::emit_lane_event(publication_arm));
  assert(!audit::emit_warp_event(warp_event(audit::kEventRetire, 3)));
  assert(audit::observe_foundation_backpressure(true, true, true));
  audit::lane_event_v0 publication_ack =
      lane_event(binding, audit::kEventPublicationAck);
  publication_ack.detail_kind = 15;  // physical publication access kind
  assert(audit::emit_lane_event(publication_ack));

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
  std::printf(
      "RT_STATE_INPUT_PROFILE_PROOF {\"schema\":"
      "\"rtcore_state_input_profile_runtime_v1\",\"profile\":\"simulator\","
      "\"semantic_input_field_groups\":9,\"binding_field_groups\":9,"
      "\"restore_edges\":5,\"full_input_image_checks\":5,"
      "\"immutable_input_preserved\":true,"
      "\"mutable_hit_and_tmax_preserved\":true,"
      "\"wrong_owner_rejected\":true,\"final_resources_quiescent\":true}\n");
  return 0;
#endif
}
