#include "rtcore_v05_context_480_model_projection.h"
#include "rtcore_v05_pre_submit_publication_bridge.h"
#include "rtcore_v05_root_node_packet.h"
#include <cassert>
#include <iostream>
namespace c = rtcore::v05::context_480;
namespace p = rtcore::v05::pre_submit_publication;
int main() {
  for (unsigned warp = 0; warp < 3; ++warp) for (unsigned lane = 0; lane < 32; ++lane) {
    uint64_t base = 0;
    const uint64_t expected = 0x10000000ull + warp * c::task_stride();
    const uint64_t address = expected + c::warp_prefix() + lane * c::lane_stride();
    assert(c::context_warp_base(address, lane, &base) && base == expected);
    rtcore::v05::root_node_packet::warp_input_v0 packet = {};
    packet.valid = true; packet.active_mask = 1u << lane;
    auto &in = packet.lanes[lane]; in.valid = true; in.lane_id = lane;
    in.context_ptr = in.pds_address = address; in.handoff_window_base = expected;
    assert(rtcore::v05::root_node_packet::validate_shared_handoff_window(packet, &base) ==
           rtcore::v05::root_node_packet::kSharedHandoffWindowOk);
    for (auto region : {c::kB, c::kC, c::kE}) {
      c::transaction_plan_v1 plan = {};
      assert(c::make_read_transactions(expected, lane, region, region==c::kB?0:region==c::kE?31:7, 0, 0, &plan) == c::kStatusOk);
      assert(plan.count > 0);
      for(unsigned part=0;part<plan.count;part++) {
        const auto a=plan.transactions[part].aligned_32b_address;
        assert(a>=address && a+32<=address+c::kLaneBytes);
        if(c::aligned_layout())assert((a>>7)==(plan.transactions[0].aligned_32b_address>>7));
      }
    }
    in.context_ptr = in.pds_address = address + 32;
    assert(rtcore::v05::root_node_packet::validate_shared_handoff_window(packet, &base) !=
           rtcore::v05::root_node_packet::kSharedHandoffWindowOk);
  }
  c::input_b_v1 b = {}; b.tlas_base=0x8000; b.t_min=1; b.t_max=100;
  b.sbt_record_offset=15; b.sbt_record_stride=15; b.miss_index=65535;
  c::committed_c_v1 hit = {}; hit.hit_t=3; hit.valid_fields=0x79;
  c::event_e_v1 e = {}; e.candidate_t=7; e.geometry_index=4;
  c::checkpoint_t_v1 t = {}; t.current_t_max=11;
  std::array<uint32_t,rtcore::abi_v04::kWordCount> words = {};
  assert(c::project_trace_input_model(0x10000040,b,&words));
  assert(words[0]==0x10000040 && words[2]==0x8000);
  b.sbt_record_offset=16; assert(!c::project_trace_input_model(0x10000040,b,&words));
  b.sbt_record_offset=15;
  assert(c::project_boundary_model(rtcore::abi_v04::kReasonIntersectionRequired,
                                  0x10000040,b,hit,e,t,&words));
  assert(words[18]==0x41300000 && words[24]==7 && words[25]==0x40400000);
  assert(c::project_boundary_model(rtcore::abi_v04::kReasonAnyHitRequired,
                                  0x10000040,b,hit,e,t,&words));
  assert(words[18]==0x40e00000 && words[23]==0x010102);

  p::bridge_v0 bridge;
  p::lane_publication_request_v0 req = {};
  req.slot.allocation_domain_id=1; req.slot.allocation_slot_id=0;
  req.owner.owner_hw_sid=0; req.owner.dynamic_warp_id=5; req.owner.warp_id=1;
  req.allocation_ranges.context_base=0x10000000+c::warp_prefix();
  req.allocation_ranges.context_byte_count=32*c::lane_stride();
  req.publication_warp_uid=7; req.active_mask=3; req.capacity_lane_slots=32;
  req.context_lane_stride_bytes=c::lane_stride();
  p::lane_publication_result_v0 pub = {};
  for (unsigned lane=0;lane<2;++lane) {
    req.lane_id=lane;
    auto status = bridge.observe_initial_publication(req,&pub);
    if (status != p::kStatusOk) std::cerr << "publication " << p::status_name(status)
      << " authority=" << pub.authority_status << " registry=" << pub.registry_status << "\n";
    assert(status==p::kStatusOk);
  }
  assert(pub.publication_complete && pub.provisional_group_registered);
  assert(bridge.snapshot().registry.provisional_count==2);
  // Initial B/C bytes are real ordinary LSU stores, not handoff tickets.
  // The shader must keep the initial publication fence until stores_done().
  p::ordinary_store_request_v0 initial = {};
  initial.owner_hw_sid=0;initial.dynamic_warp_id=5;initial.warp_id=1;
  initial.active_lane_mask=1;initial.data_size_bytes=32;initial.sector_count=1;
  initial.byte_mask_single_chunk=1;initial.sector_mask_matches_address=1;
  initial.is_global_write=1;initial.is_context480_instruction_publish=1;
  initial.is_context480_shader_access=1;initial.is_context480_payload_extent_access=1;
  initial.aligned_32b_address=req.allocation_ranges.context_base+96;
  initial.byte_mask=0x0000f000u; // B.inverse.x at Context byte108.
  p::ordinary_store_preflight_v0 initial_preflight = {};
  assert(bridge.preflight_ordinary_publication_store(initial,&initial_preflight)==p::kStatusOk);
  assert(!initial_preflight.candidate);
  auto wrong_initial_owner = initial;
  wrong_initial_owner.dynamic_warp_id++;
  assert(bridge.preflight_ordinary_publication_store(wrong_initial_owner,&initial_preflight)==p::kStatusRegistryRejected);
  initial.byte_mask=0x00000f00u; // B.payload_bytes at Context byte104.
  assert(bridge.preflight_ordinary_publication_store(initial,&initial_preflight)==p::kStatusOk);
  p::provisional_group_drain_v0 initial_drain = {};
  assert(bridge.service_provisional_publication_fence(0,5,1,0,&initial_drain)==p::kStatusOk);
  assert(initial_drain.registered && initial_drain.fence_armed && !initial_drain.fence_consumed);
  p::first_submit_bind_request_v0 bind = {};
  bind.slot=req.slot;bind.owner=req.owner;bind.allocation_ranges=req.allocation_ranges;
  bind.active_mask=req.active_mask;bind.capacity_lane_slots=32;bind.context_lane_stride_bytes=c::lane_stride();
  p::first_submit_bind_result_v0 result = {};
  assert(bridge.begin_or_poll_first_submit_live_bind(bind,&result)==p::kStatusOk);
  assert(result.wait_required && !result.bind_started && !result.live_bound);
  const auto waiting_ticket = result.ticket;
  assert(bridge.commit_first_submit_live_bind(waiting_ticket,1,&result)==p::kStatusOk);
  assert(result.wait_required && !result.live_bound);
  assert(bridge.validate_first_submit_live_bind(bind,1,&result)==p::kStatusGroupConflict);
  // release_ready models the existing SM stores_done + scoreboard guard.
  assert(bridge.service_provisional_publication_fence(0,5,1,1,&initial_drain)==p::kStatusOk);
  assert(!initial_drain.wait_required && initial_drain.fence_consumed);
  assert(bridge.begin_or_poll_first_submit_live_bind(bind,&result)==p::kStatusOk);
  assert(!result.wait_required && result.publication_coverage_complete);
  const auto ticket = result.ticket;
  assert(bridge.commit_first_submit_live_bind(ticket,1,&result)==p::kStatusOk);
  assert(result.live_bound && bridge.snapshot().registry.live_count==2);
  // Live B writes remain forbidden: admitting late initial stores here would
  // conceal a missing SM publication fence and allow RT to read stale B.
  assert(bridge.preflight_ordinary_publication_store(initial,&initial_preflight)==p::kStatusRegistryRejected);
  initial.byte_mask=0x0000f000u;
  assert(bridge.preflight_ordinary_publication_store(initial,&initial_preflight)==p::kStatusRegistryRejected);

  // Actual RT_TRAVERSE repeats validation after bind; zero handoff masks
  // mean Context-only ownership, not an absent publication contract.
  p::first_submit_bind_result_v0 validation = {};
  assert(bridge.validate_first_submit_live_bind(bind,1,&validation)==p::kStatusOk);
  assert(validation.live_bound && !validation.wait_required);
  assert(bridge.validate_first_submit_live_bind(bind,2,&validation)==p::kStatusGroupConflict);
  auto malformed = bind;
  malformed.handoff_lane_stride_bytes = 128;
  assert(bridge.validate_first_submit_live_bind(malformed,1,&validation)==p::kStatusInvalidArgument);
  p::resubmit_live_validation_result_v0 resubmit = {};
  assert(bridge.validate_resubmit_live_subset(bind,3,1,0,&resubmit)==p::kStatusOk);
  assert(resubmit.live_bound && resubmit.selected_active_mask==3);
  rtcore::v05::address_range_registry::live_access_v0 access = {};
  uint8_t chunk = 0xff;
  assert(bridge.preflight_live_context_access(0,1,0,
      rtcore::v05::address_range_registry::kAccessContextShaderRead,
      req.allocation_ranges.context_base + c::kBOffset, 0xffffffffu,
      &access, &chunk) == p::kStatusOk);
  assert(chunk == 1 && access.owner.window_generation != 0);
  assert(bridge.snapshot().registry.live_count == 2);
  assert(bridge.preflight_live_context_access(0,1,1,
      rtcore::v05::address_range_registry::kAccessContextShaderRead,
      req.allocation_ranges.context_base + c::kBOffset, 0xffffffffu,
      &access, &chunk) == p::kStatusRegistryRejected);
  // The real 4-byte C0 control store is the per-lane return publication.
  // A prior vector hit-payload store must not satisfy that completion.
  namespace ar = rtcore::v05::address_range_registry;
  p::live_publication_round_request_v0 round = {};
  round.owner_hw_sid=0;round.dynamic_warp_id=5;round.warp_id=1;
  round.resident_warp_generation=1;round.window_generation=ticket.window_generation;
  round.completion_transaction_generation=2;round.cohort_index=3;
  round.expected_lane_mask=3;round.expected_return_byte_mask=0xf;
  assert(bridge.arm_live_publication_round(round)==p::kStatusOk);
  p::ordinary_store_request_v0 store = {};
  store.owner_hw_sid=0;store.dynamic_warp_id=5;store.warp_id=1;
  store.active_lane_mask=1;store.data_size_bytes=32;store.sector_count=1;
  store.byte_mask_single_chunk=1;store.sector_mask_matches_address=1;
  store.is_global_write=1;store.is_context480_shader_access=1;
  store.aligned_32b_address=req.allocation_ranges.context_base+c::kCOffset;
  store.byte_mask=0xffff;
  p::ordinary_store_preflight_v0 preflight = {};
  assert(bridge.preflight_ordinary_publication_store(store,&preflight)==p::kStatusOk);
  assert(!preflight.candidate);
  p::live_publication_round_drain_v0 drain = {};
  assert(bridge.service_live_publication_fence(round,1,&drain)==p::kStatusOk);
  assert(drain.wait_required && !drain.completed_lane_mask);
  assert(bridge.validate_resubmit_live_subset(bind,3,1,2,&resubmit)==p::kStatusGroupConflict);
  for (unsigned lane=0; lane<2; ++lane) {
    store.active_lane_mask=1u<<lane;store.byte_mask=0xf;
    store.aligned_32b_address=req.allocation_ranges.context_base+lane*c::lane_stride()+c::kCOffset;
    assert(bridge.preflight_ordinary_publication_store(store,&preflight)==p::kStatusOk);
    assert(preflight.candidate && preflight.live_candidate);
    assert(preflight.live_access.object==ar::kObjectContext &&
           preflight.live_access.access==ar::kAccessContextShaderWrite &&
           preflight.live_access.completion_transaction_generation==2 &&
           preflight.live_access.cohort_index==3);
    auto wrong_offset = preflight.live_access;
    wrong_offset.aligned_32b_address += 32;
    ar::transaction_token_v0 rejected = {};
    assert(bridge.accept_live_access(wrong_offset,&rejected)==ar::kStatusByteMaskMismatch);
    assert(rejected.transaction_id==0);
    assert(bridge.begin_live_access_preaccept(preflight.live_access)==p::kStatusOk);
    assert(bridge.service_live_publication_fence(round,1,&drain)==p::kStatusOk);
    assert(drain.wait_required && drain.preaccept_pending==1);
    ar::transaction_token_v0 token = {};
    assert(bridge.accept_preaccepted_live_access(preflight.live_access,&token)==p::kStatusOk);
    assert(bridge.service_live_publication_fence(round,1,&drain)==p::kStatusOk);
    assert(drain.wait_required && drain.outstanding_transactions==1);
    assert(bridge.complete_publication_store(token)==ar::kStatusOk);
    assert(bridge.complete_publication_store(token)==ar::kStatusTransactionNotFound);
    assert(bridge.service_live_publication_fence(round,lane==1,&drain)==p::kStatusOk);
    assert(drain.completed_lane_mask==((1u<<(lane+1))-1));
    if (lane==0) assert(drain.wait_required);
    else assert(!drain.wait_required && drain.fence_consumed);
  }
  assert(bridge.validate_resubmit_live_subset(bind,3,1,2,&resubmit)==p::kStatusOk);
  assert(resubmit.live_bound && resubmit.selected_active_mask==3);
  p::retire_live_release_result_v0 release = {};
  assert(bridge.begin_or_poll_retire_live_release(bind,1,&release)==p::kStatusOk);
  assert(release.released && bridge.snapshot().registry.live_count==0);
  std::cout << "Context-only ownership and model projection passed\n";
}
