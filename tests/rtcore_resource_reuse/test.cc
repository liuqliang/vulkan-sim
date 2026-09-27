#include "rtcore_v05_request_owner_binding.h"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace owner = rtcore::v05::request_owner;

static owner::warp_identity_v0 identity(uint32_t warp_uid) {
  owner::warp_identity_v0 value = {};
  value.owner_hw_sid = 0;
  value.warp_uid = warp_uid;
  value.warp_id = 0;
  value.active_mask = 1;
  return value;
}

int main() {
  owner::allocator_state_v0 state;
  owner::initialize_allocator(&state);

  owner::lane_binding_v0 first = {};
  owner::release_warp_plan_v0 first_release = {};
  owner::lane_binding_v0 reused = {};
  const uint32_t iterations = owner::kRequestControlCapacity + 1;

  for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
    const owner::warp_identity_v0 current = identity(1000 + iteration);
    owner::new_warp_plan_v0 admission = {};
    assert(owner::prepare_new_warp(state, current, &admission) ==
           owner::kStatusOk);
    assert(owner::commit_new_warp(&state, admission) == owner::kStatusOk);
    const owner::lane_binding_v0 binding = admission.lane_bindings[0];
    assert(owner::validate_live_binding(state, binding, current.warp_uid,
                                        current.active_mask));

    if (iteration == 0) {
      first = binding;
      owner::new_warp_plan_v0 overlapping = {};
      assert(owner::prepare_new_warp(state, identity(5000), &overlapping) ==
             owner::kStatusDuplicateWarp);
    }
    if (iteration + 1 == iterations) {
      reused = binding;
      assert(reused.resident_warp_slot == first.resident_warp_slot);
      assert(reused.request_control_slot == first.request_control_slot);
      assert(reused.private_slot_id == first.private_slot_id);
      assert(reused.request_generation > first.request_generation);
      assert(reused.packed_request_key != first.packed_request_key);
      assert(!owner::validate_live_binding(state, first, current.warp_uid,
                                           current.active_mask));
      assert(owner::commit_release_warp(&state, first_release) ==
             owner::kStatusStalePlan);
      owner::release_warp_plan_v0 old_owner_release = {};
      assert(owner::prepare_release_warp(
                 state, reused.resident_warp_slot, first.owner_hw_sid,
                 1000, 0, &old_owner_release) == owner::kStatusOwnerMismatch);
      assert(owner::validate_live_binding(state, reused, current.warp_uid,
                                          current.active_mask));
    }

    owner::release_warp_plan_v0 release = {};
    assert(owner::prepare_release_warp(
               state, binding.resident_warp_slot, current.owner_hw_sid,
               current.warp_uid, current.warp_id, &release) ==
           owner::kStatusOk);
    if (iteration == 0) first_release = release;
    assert(owner::commit_release_warp(&state, release) == owner::kStatusOk);
    assert(!owner::validate_live_binding(state, binding, current.warp_uid,
                                         current.active_mask));
  }

  uint32_t live_residents = 0;
  uint32_t live_requests = 0;
  for (uint32_t index = 0; index < owner::configured_resident_warp_capacity();
       ++index) {
    live_residents += state.resident_slots[index].live ? 1 : 0;
  }
  for (uint32_t index = 0; index < owner::kRequestControlCapacity; ++index) {
    live_requests += state.request_slots[index].live ? 1 : 0;
  }
  assert(live_residents == 0);
  assert(live_requests == 0);

  std::printf(
      "RT_SEMANTIC_REUSE {\"schema\":\"simulator_native_reuse_v1\","
      "\"case\":\"request_private_generation_reuse\","
      "\"iterations\":%u,\"resident_slot\":%u,\"request_slot\":%u,"
      "\"private_slot\":%u,\"old_generation\":%u,\"new_generation\":%u,"
      "\"old_binding_rejected\":true,\"stale_release_rejected\":true,"
      "\"live_residents_final\":%u,\"live_requests_final\":%u}\n",
      iterations, reused.resident_warp_slot, reused.request_control_slot,
      reused.private_slot_id, first.request_generation,
      reused.request_generation, live_residents, live_requests);
  return 0;
}
