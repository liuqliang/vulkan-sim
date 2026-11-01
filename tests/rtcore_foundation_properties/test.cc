#include "rtcore_v05_request_owner_binding.h"
#include "rtcore_v05_result_commit.h"
#include "rtcore_v05_timing_driver.h"
#include "rtcore_v05_boundary_publication.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace owner = rtcore::v05::request_owner;
namespace commit = rtcore::v05::result_commit;
namespace timing = rtcore::v05::timing_driver;
namespace transition = rtcore::v05::transition_router;
namespace private_state = rtcore::v05::private_state_352;
namespace publication = rtcore::v05::boundary_publication;

static uint32_t popcount(uint32_t value) {
  uint32_t count = 0;
  while (value != 0) {
    count += value & 1u;
    value >>= 1;
  }
  return count;
}

static owner::warp_identity_v0 identity(uint32_t uid, uint32_t warp_id,
                                        uint32_t mask) {
  owner::warp_identity_v0 value = {};
  value.owner_hw_sid = 3;
  value.warp_uid = uid;
  value.warp_id = warp_id;
  value.active_mask = mask;
  return value;
}

static uint32_t live_requests(const owner::allocator_state_v0 &state) {
  uint32_t count = 0;
  for (uint32_t index = 0; index < owner::kRequestControlCapacity; ++index)
    count += state.request_slots[index].live ? 1u : 0u;
  return count;
}

static void test_admission_masks_and_atomic_rejection(uint64_t *cases) {
  for (uint32_t mask = 1; mask < 16; ++mask) {
    owner::allocator_state_v0 state;
    owner::initialize_allocator(&state);
    const owner::allocator_state_v0 before_prepare = state;
    owner::new_warp_plan_v0 plan = {};
    const owner::warp_identity_v0 id = identity(1000 + mask, mask, mask);
    assert(owner::prepare_new_warp(state, id, &plan) == owner::kStatusOk);
    assert(std::memcmp(&state, &before_prepare, sizeof(state)) == 0);
    assert(owner::commit_new_warp(&state, plan) == owner::kStatusOk);
    assert(live_requests(state) == popcount(mask));

    bool slots[owner::kRequestControlCapacity] = {};
    for (uint32_t lane = 0; lane < owner::kLaneCapacity; ++lane) {
      if ((mask & (uint32_t{1} << lane)) == 0) continue;
      const owner::lane_binding_v0 &binding = plan.lane_bindings[lane];
      assert(!slots[binding.request_control_slot]);
      slots[binding.request_control_slot] = true;
      assert(owner::validate_live_binding(state, binding, id.warp_uid,
                                          id.active_mask));
    }

    const owner::allocator_state_v0 before_duplicate = state;
    owner::new_warp_plan_v0 duplicate = {};
    assert(owner::prepare_new_warp(state, identity(9000, mask, 1),
                                   &duplicate) == owner::kStatusDuplicateWarp);
    assert(std::memcmp(&state, &before_duplicate, sizeof(state)) == 0);

    owner::release_warp_plan_v0 release = {};
    const owner::allocator_state_v0 before_release_prepare = state;
    assert(owner::prepare_release_warp(
               state, plan.resident_warp_slot, id.owner_hw_sid, id.warp_uid,
               id.warp_id, &release) == owner::kStatusOk);
    assert(std::memcmp(&state, &before_release_prepare, sizeof(state)) == 0);
    assert(owner::commit_release_warp(&state, release) == owner::kStatusOk);
    assert(live_requests(state) == 0);
    ++*cases;
  }

  owner::allocator_state_v0 state;
  owner::initialize_allocator(&state);
  owner::new_warp_plan_v0 invalid = {};
  const owner::allocator_state_v0 before_invalid = state;
  assert(owner::prepare_new_warp(state, identity(1, 1, 0), &invalid) ==
         owner::kStatusInvalidActiveMask);
  assert(std::memcmp(&state, &before_invalid, sizeof(state)) == 0);

  owner::new_warp_plan_v0 stale = {};
  assert(owner::prepare_new_warp(state, identity(2, 2, 1), &stale) ==
         owner::kStatusOk);
  ++state.mutation_epoch;
  const owner::allocator_state_v0 before_stale_commit = state;
  assert(owner::commit_new_warp(&state, stale) == owner::kStatusStalePlan);
  assert(std::memcmp(&state, &before_stale_commit, sizeof(state)) == 0);

  owner::initialize_allocator(&state);
  std::vector<owner::new_warp_plan_v0> residents;
  const uint32_t capacity = owner::configured_resident_warp_capacity();
  for (uint32_t index = 0; index < capacity; ++index) {
    owner::new_warp_plan_v0 plan = {};
    assert(owner::prepare_new_warp(
               state, identity(100 + index, index, 1), &plan) ==
           owner::kStatusOk);
    assert(owner::commit_new_warp(&state, plan) == owner::kStatusOk);
    residents.push_back(plan);
  }
  const owner::allocator_state_v0 full = state;
  owner::new_warp_plan_v0 overflow = {};
  assert(owner::prepare_new_warp(
             state, identity(999, capacity + 1, 1), &overflow) ==
         owner::kStatusResidentCapacityExceeded);
  assert(std::memcmp(&state, &full, sizeof(state)) == 0);
  *cases += 3;
}

static void test_all_mask_shrinks(uint64_t *cases) {
  for (uint32_t original = 1; original < 16; ++original) {
    for (uint32_t next = original; next != 0; next = (next - 1) & original) {
      owner::allocator_state_v0 state;
      owner::initialize_allocator(&state);
      owner::new_warp_plan_v0 admission = {};
      const owner::warp_identity_v0 id = identity(1000 + original, original,
                                                   original);
      assert(owner::prepare_new_warp(state, id, &admission) == owner::kStatusOk);
      assert(owner::commit_new_warp(&state, admission) == owner::kStatusOk);

      owner::mask_shrink_plan_v0 shrink = {};
      const uint32_t next_uid = id.warp_uid + 10000 + next;
      const owner::allocator_state_v0 before_prepare = state;
      assert(owner::prepare_mask_shrink(
                 state, admission.resident_warp_slot, id.owner_hw_sid,
                 id.warp_uid, next_uid, id.warp_id, next, &shrink) ==
             owner::kStatusOk);
      assert(std::memcmp(&state, &before_prepare, sizeof(state)) == 0);
      assert(shrink.release_mask == (original & ~next));
      assert(owner::commit_mask_shrink(&state, shrink) == owner::kStatusOk);
      assert(live_requests(state) == popcount(next));
      for (uint32_t lane = 0; lane < 4; ++lane) {
        const bool retained = (next & (uint32_t{1} << lane)) != 0;
        const owner::lane_binding_v0 &binding = admission.lane_bindings[lane];
        assert(owner::validate_live_binding(state, binding, next_uid, next) ==
               retained);
      }

      owner::release_warp_plan_v0 release = {};
      assert(owner::prepare_release_warp(
                 state, admission.resident_warp_slot, id.owner_hw_sid,
                 next_uid, id.warp_id, &release) == owner::kStatusOk);
      assert(owner::commit_release_warp(&state, release) == owner::kStatusOk);
      ++*cases;
    }

    owner::allocator_state_v0 state;
    owner::initialize_allocator(&state);
    owner::new_warp_plan_v0 admission = {};
    const owner::warp_identity_v0 id = identity(2000 + original, original,
                                                 original);
    assert(owner::prepare_new_warp(state, id, &admission) == owner::kStatusOk);
    assert(owner::commit_new_warp(&state, admission) == owner::kStatusOk);
    const owner::allocator_state_v0 before_invalid = state;
    owner::mask_shrink_plan_v0 invalid = {};
    assert(owner::prepare_mask_shrink(
               state, admission.resident_warp_slot, id.owner_hw_sid,
               id.warp_uid, id.warp_uid + 1, id.warp_id, 0, &invalid) ==
           owner::kStatusInvalidMaskShrink);
    assert(std::memcmp(&state, &before_invalid, sizeof(state)) == 0);
    ++*cases;
  }
}

static transition::transition_offer_v1 offer_for(
    const rtcore::v05::request_control::owner_key_v1 &owner_key,
    uint8_t private_count, uint8_t context_count, uint8_t pds_count) {
  transition::transition_offer_v1 offer = {};
  offer.valid = 1;
  offer.route = transition::kRouteSimple;
  offer.exposure = transition::kExposurePaused;
  offer.required_domain_mask =
      (private_count ? transition::kWritePrivate : 0) |
      (context_count ? transition::kWriteContext : 0) |
      (pds_count ? transition::kWritePds : 0);
  offer.private_write_count = private_count;
  offer.context_write_count = context_count;
  offer.pds_write_count = pds_count;
  offer.no_second_private_read = 1;
  offer.next_target_class = private_state::kSlotClassInvalid;
  offer.owner = owner_key;
  offer.producer_operation_seq = 77;
  offer.next_control.request_identity = owner_key.request_identity;
  offer.next_control.request_generation = owner_key.request_generation;
  offer.next_control.producer_operation_seq = offer.producer_operation_seq;
  offer.next_control.lifecycle_state = private_state::kLifecycleOperandWait;
  return offer;
}

static std::vector<commit::ack_v1> ack_set(
    const commit::commit_identity_v1 &identity, uint8_t private_count,
    uint8_t context_count, uint8_t pds_count) {
  std::vector<commit::ack_v1> acks;
  const uint8_t domains[] = {transition::kWritePrivate,
                             transition::kWriteContext,
                             transition::kWritePds};
  const uint8_t counts[] = {private_count, context_count, pds_count};
  for (uint32_t domain = 0; domain < 3; ++domain) {
    for (uint8_t ordinal = 0; ordinal < counts[domain]; ++ordinal) {
      commit::ack_v1 ack = {};
      ack.identity = identity;
      ack.domain = domains[domain];
      ack.write_ordinal = ordinal;
      acks.push_back(ack);
    }
  }
  return acks;
}

static void run_ack_order(uint8_t private_count, uint8_t context_count,
                          uint8_t pds_count,
                          const std::vector<commit::ack_v1> &order) {
  rtcore::v05::request_control::owner_key_v1 owner_key = {};
  owner_key.owner_hw_sid = 3;
  owner_key.request_identity = 0x1234;
  owner_key.request_generation = 9;
  owner_key.request_control_index = 5;
  owner_key.resident_warp_slot = 2;
  owner_key.lane_id = 1;
  commit::engine_state_v1 state;
  commit::initialize(&state);
  assert(commit::bind(&state, owner_key) == commit::kStatusOk);
  commit::resource_availability_v1 resources = {};
  resources.private_write_slots = private_count;
  resources.context_write_slots = context_count;
  resources.pds_write_slots = pds_count;
  commit::accept_receipt_v1 receipt = {};
  assert(commit::try_accept(&state,
                            offer_for(owner_key, private_count, context_count,
                                      pds_count),
                            resources, &receipt) == commit::kStatusOk);
  assert(receipt.valid == 1);
  if (order.empty()) {
    assert(receipt.completion_ready == 1);
  } else {
    assert(receipt.completion_ready == 0);
    commit::ack_v1 wrong = order.front();
    ++wrong.identity.owner.request_identity;
    bool ready = false;
    assert(commit::accept_ack(&state, wrong, &ready) ==
           commit::kStatusOwnerMismatch);
    assert(!ready);
    for (size_t index = 0; index < order.size(); ++index) {
      ready = false;
      assert(commit::accept_ack(&state, order[index], &ready) ==
             commit::kStatusOk);
      assert(ready == (index + 1 == order.size()));
      if (index == 0 && order.size() > 1) {
        assert(commit::accept_ack(&state, order[index], &ready) ==
               commit::kStatusDuplicateAck);
      }
    }
  }
  commit::completion_receipt_v1 completion = {};
  assert(commit::take_completion(&state, owner_key, &completion) ==
         commit::kStatusOk);
  assert(completion.valid == 1);
  assert(completion.acknowledged_mask == receipt.required_ack_mask);
  assert(commit::take_completion(&state, owner_key, &completion) ==
         commit::kStatusNoCompletion);
  assert(commit::retire(&state, owner_key) == commit::kStatusOk);
}

static void test_all_ack_permutations(uint64_t *cases) {
  for (uint8_t private_count = 0; private_count <= 2; ++private_count) {
    for (uint8_t context_count = 0; context_count <= 2; ++context_count) {
      for (uint8_t pds_count = 0; pds_count <= 2; ++pds_count) {
        rtcore::v05::request_control::owner_key_v1 owner_key = {};
        owner_key.owner_hw_sid = 3;
        owner_key.request_identity = 0x1234;
        owner_key.request_generation = 9;
        owner_key.request_control_index = 5;
        owner_key.resident_warp_slot = 2;
        owner_key.lane_id = 1;
        commit::commit_identity_v1 identity = {};
        identity.owner = owner_key;
        identity.producer_operation_seq = 77;
        identity.commit_epoch = 1;
        std::vector<commit::ack_v1> order = ack_set(
            identity, private_count, context_count, pds_count);
        if (order.empty()) {
          run_ack_order(private_count, context_count, pds_count, order);
          ++*cases;
          continue;
        }
        do {
          run_ack_order(private_count, context_count, pds_count, order);
          ++*cases;
        } while (std::next_permutation(
            order.begin(), order.end(), [](const commit::ack_v1 &left,
                                           const commit::ack_v1 &right) {
              if (left.domain != right.domain) return left.domain < right.domain;
              return left.write_ordinal < right.write_ordinal;
            }));
      }
    }
  }
}

static void test_release_quiescence(uint64_t *cases) {
  timing::state_v0 state;
  timing::initialize(&state);
  const owner::warp_identity_v0 id = identity(7000, 7, 1);
  timing::new_submit_plan_v0 admission = {};
  assert(timing::prepare_new_submit(state, id, &admission) == timing::kStatusOk);
  assert(timing::commit_new_submit(&state, admission) == timing::kStatusOk);
  const owner::lane_binding_v0 binding = admission.owner_plan.lane_bindings[0];

  uint32_t operation = 0;
  assert(timing::allocate_target_operation(&state, binding, &operation) ==
         timing::kStatusOk);
  timing::retire_plan_v0 retire = {};
  assert(timing::prepare_retire(
             state, admission.owner_plan.resident_warp_slot, id.owner_hw_sid,
             id.warp_uid, id.warp_id, &retire) ==
         timing::kStatusRetireNotQuiescent);
  uint32_t epoch = 0;
  assert(timing::begin_result_commit(&state, binding, operation, &epoch) ==
         timing::kStatusOk);
  assert(timing::prepare_retire(
             state, admission.owner_plan.resident_warp_slot, id.owner_hw_sid,
             id.warp_uid, id.warp_id, &retire) ==
         timing::kStatusRetireNotQuiescent);
  assert(timing::complete_result_commit(&state, binding, operation, epoch) ==
         timing::kStatusOk);
  assert(timing::prepare_retire(
             state, admission.owner_plan.resident_warp_slot, id.owner_hw_sid,
             id.warp_uid, id.warp_id, &retire) == timing::kStatusOk);
  assert(timing::commit_retire(&state, retire) == timing::kStatusOk);
  assert(timing::active_resident_count(state) == 0);
  assert(timing::active_lane_count(state) == 0);
  ++*cases;
}

static void run_completion_order(uint32_t mask,
                                 const std::vector<uint8_t> &order) {
  owner::allocator_state_v0 owners;
  owner::initialize_allocator(&owners);
  const owner::warp_identity_v0 id = identity(8000 + mask, mask, mask);
  owner::new_warp_plan_v0 admission = {};
  assert(owner::prepare_new_warp(owners, id, &admission) == owner::kStatusOk);
  assert(owner::commit_new_warp(&owners, admission) == owner::kStatusOk);

  publication::warp_state_v0 state;
  assert(publication::initialize(&state, id.owner_hw_sid, id.warp_uid,
                                 id.warp_id, mask,
                                 admission.resident_warp_slot) ==
         publication::kStatusOk);
  const std::array<uint32_t, rtcore::abi_v04::kWordCount> preimage = {};
  const rtcore::v05::typed_stack::committed_hit_projection_v0 no_hit = {};
  for (uint8_t lane = 0; lane < 4; ++lane) {
    if ((mask & (uint32_t{1} << lane)) == 0) continue;
    publication::arm_receipt_v0 arm = {};
    const rtcore::v05::private_frontier::owner_binding_v0 binding =
        owner::make_private_frontier_owner(admission.lane_bindings[lane]);
    assert(publication::arm_terminal_boundary(
               &state, binding, 100 + lane,
               publication::kTerminalFinalMiss, no_hit, preimage,
               1, 10 + lane, &arm) == publication::kStatusOk);
    assert(arm.valid == 1 && arm.pending_chunk_mask == 0);
  }

  uint32_t observed = 0;
  for (size_t index = 0; index < order.size(); ++index) {
    publication::completion_receipt_v0 receipt = {};
    const uint8_t lane = order[index];
    assert(publication::publish_lane_completion(&state, lane, &receipt) ==
           publication::kStatusOk);
    observed |= uint32_t{1} << lane;
    assert(receipt.completed_lane_mask == observed);
    assert(receipt.result_valid_mask == observed);
    assert(receipt.terminal_lane_mask == observed);
    assert(receipt.continuation_lane_mask == 0);
    assert(receipt.warp_completion_ready ==
           static_cast<uint8_t>(index + 1 == order.size()));
    publication::completion_receipt_v0 duplicate = {};
    assert(publication::publish_lane_completion(&state, lane, &duplicate) ==
           publication::kStatusCompletionAlreadyPublished);
  }
  assert(publication::all_active_lanes_complete(state));
  assert(publication::transaction_quiescent(state));
  assert(publication::mark_scoreboard_handoff_delivered(&state, 100) ==
         publication::kStatusOk);
  assert(publication::consume_completion_transaction(&state) ==
         publication::kStatusOk);
  assert(publication::consume_completion_transaction(&state) ==
         publication::kStatusCompletionAlreadyConsumed);
}

static void test_all_completion_orders(uint64_t *cases) {
  for (uint32_t mask = 1; mask < 16; ++mask) {
    std::vector<uint8_t> order;
    for (uint8_t lane = 0; lane < 4; ++lane) {
      if ((mask & (uint32_t{1} << lane)) != 0) order.push_back(lane);
    }
    do {
      run_completion_order(mask, order);
      ++*cases;
    } while (std::next_permutation(order.begin(), order.end()));
  }
}

static void test_context_notifications() {
  owner::allocator_state_v0 owners;
  owner::initialize_allocator(&owners);
  const auto id = identity(19000, 1, 15);
  owner::new_warp_plan_v0 admission{};
  assert(owner::prepare_new_warp(owners, id, &admission) == owner::kStatusOk);
  publication::warp_state_v0 state{};
  assert(publication::initialize(&state, id.owner_hw_sid, id.warp_uid,
      id.warp_id, 15, admission.resident_warp_slot) == publication::kStatusOk);
  const uint32_t reasons[] = {3, 4, 2, 1}; // any, intersection, closest, miss
  const uint8_t routes[] = {2, 3, 4, 5};
  for (unsigned lane = 0; lane < 4; ++lane) {
    const auto binding = owner::make_private_frontier_owner(admission.lane_bindings[lane]);
    publication::arm_receipt_v0 arm{};
    assert(publication::arm_context_notification(&state, binding, 10 + lane,
        reasons[lane], routes[lane], 1, 30, &arm) == publication::kStatusOk);
    assert(arm.pending_chunk_mask == 0 && arm.written_word_mask == 0);
    assert(state.lanes[lane].ack_complete && state.lanes[lane].final_ack_cycle == 30);
    assert(publication::arm_context_notification(&state, binding, 10 + lane,
        reasons[lane], routes[lane], 1, 31, &arm) == publication::kStatusLaneBusy);
  }
  for (unsigned lane : {2u, 0u, 3u, 1u}) {
    publication::completion_receipt_v0 receipt{};
    assert(publication::publish_lane_completion(&state, lane, &receipt) == publication::kStatusOk);
  }
  assert(state.terminal_lane_mask == 12 && state.continuation_lane_mask == 3);
  assert(publication::all_active_lanes_complete(state));
}

int main() {
  test_context_notifications();
  uint64_t admission_cases = 0;
  uint64_t mask_shrink_cases = 0;
  uint64_t ack_permutations = 0;
  uint64_t release_cases = 0;
  uint64_t completion_orders = 0;
  test_admission_masks_and_atomic_rejection(&admission_cases);
  test_all_mask_shrinks(&mask_shrink_cases);
  test_all_ack_permutations(&ack_permutations);
  test_release_quiescence(&release_cases);
  test_all_completion_orders(&completion_orders);
  std::printf(
      "RT_FOUNDATION_PROPERTY {\"schema\":\"simulator_foundation_property_v1\"," 
      "\"lane_domain\":4,\"admission_cases\":%llu,\"mask_shrink_cases\":%llu,"
      "\"ack_permutations\":%llu,\"release_cases\":%llu,"
      "\"completion_orders\":%llu,"
      "\"atomic_rejection\":true,\"strict_subset_closed\":true,"
      "\"ack_exactly_once\":true,\"release_requires_quiescence\":true}\n",
      static_cast<unsigned long long>(admission_cases),
      static_cast<unsigned long long>(mask_shrink_cases),
      static_cast<unsigned long long>(ack_permutations),
      static_cast<unsigned long long>(release_cases),
      static_cast<unsigned long long>(completion_orders));
  return 0;
}
