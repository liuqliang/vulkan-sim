#include "rtcore_v05_request_control.h"
#include "rtcore_v05_private139_address_prefetch.h"
#include "rtcore_v05_timing_driver.h"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <random>
namespace rc=rtcore::v05::request_control;
namespace ps=rtcore::v05::private_state_352;
namespace ss=rtcore::v05::short_stack;
namespace tn=rtcore::v05::typed_node;
static void publish(rc::engine_state_v1 &state, unsigned index, bool procedural) {
  rc::publish_input_v1 in{};
  in.owner.owner_hw_sid=0;in.owner.request_identity=100+index;in.owner.request_generation=1;
  in.owner.request_control_index=index;in.owner.lane_id=index%32;
  in.control.request_identity=in.owner.request_identity;in.control.request_generation=1;
  in.control.lifecycle_state=ps::kLifecycleReady;in.control.active_domain=ss::kDomainBlas;in.control.cross_as=1;
  in.control.selected_slot_class=ps::kSlotClassPrimitive;
  in.control.current_target_from_bootstrap=0;in.control.current_target_valid=1;
  in.control.stack_count=1;in.control.entry_valid_mask=1;
  in.ready_entry.payload_offset=0x1000+index*64;in.ready_entry.payload_byte_count=64;
  in.ready_entry.payload_kind=procedural?tn::kProceduralPayloadKind:tn::kQuadPayloadKind;
  in.ready_entry.near_t_bits=0x3f800000;
  in.ready_entry.control=ss::make_control(ss::kEntryDirectTarget,ss::kDomainBlas,0,true,false);
  in.ready_entry_valid=1;
  assert(rc::publish(&state,in)==rc::kStatusOk);
}
static void populations() {
  std::mt19937 random(0x64271);
  rc::engine_state_v1 state{};rc::initialize(&state,true);
  for(unsigned i=0;i<256;++i) publish(state,i,i%3==0);
  auto check=[&]() {
    unsigned phases[7]={},ready[5]={},live=0;
    for(const auto &entry:state.entries) if(entry.live) {
      ++live;++phases[entry.control.lifecycle_state];
      if(entry.control.lifecycle_state==ps::kLifecycleReady && entry.control.current_target_valid &&
         (entry.ready_entry_valid || entry.control.selected_slot_class==ps::kSlotClassFrontierControl))
        ++ready[rc::physical_target(entry,state.split_leaf_targets)-1];
    }
    assert(live==state.live_count);
    const unsigned owned=live-phases[ps::kLifecycleTerminal];
    assert(!state.observed_flow_overflow && state.observed_nonterminal_entries>=state.observed_nonterminal_exits);
    assert(state.observed_nonterminal_entries-state.observed_nonterminal_exits==owned);
    unsigned flagged=0;
    for(unsigned index=0;index<256;++index) {
      const auto &entry=state.entries[index];
      const bool owns=entry.live && entry.control.lifecycle_state!=ps::kLifecycleTerminal;
      assert(bool(state.observed_nonterminal[index])==owns);flagged+=owns;
    }
    assert(flagged==owned);
    for(unsigned p=0;p<7;++p) assert(phases[p]==state.observed_phase_count[p]);
    for(unsigned t=0;t<5;++t) assert(ready[t]==state.observed_ready_count[t]);
  };
  check();
  const auto initial_entries=state;
  rc::resource_acceptance_v1 yes{};yes.operation_slot_accepted=yes.operand_credit_accepted=yes.memory_credit_accepted=1;
  for(unsigned i=0;i<256;++i) {
    auto owner=state.entries[i].owner;rc::reservation_receipt_v1 receipt{};
    assert(rc::accept_producer_bypass(&state,owner,rc::physical_target(state.entries[i],true),yes,i+1,&receipt)==rc::kStatusOk);
    check();
  }
  auto reserve=[&](unsigned i,unsigned seq) {
    rc::reservation_receipt_v1 receipt{};
    auto &e=state.entries[i];
    if(e.control.lifecycle_state==ps::kLifecycleTerminal) {
      assert(rc::retire(&state,e.owner)==rc::kStatusOk);
      publish(state,i,i%3==0);
    }
    if(e.control.lifecycle_state==ps::kLifecycleReady) {
      const auto before=state;
      assert(rc::replace_after_commit(&state,e.owner,e.control,&e.ready_entry)==rc::kStatusNotQuiescent);
      assert(!std::memcmp(&state,&before,sizeof(state)));
      assert(rc::accept_producer_bypass(&state,e.owner,rc::physical_target(e,true),yes,seq,&receipt)==rc::kStatusOk);
    } else if(e.control.lifecycle_state==ps::kLifecyclePaused) {
      rc::resource_acceptance_v1 no{};
      const auto before=state;
      assert(rc::accept_dedicated_resume(&state,e.owner,no,seq,&receipt)==rc::kStatusResourceBackpressure);
      assert(!std::memcmp(&state,&before,sizeof(state)));
      assert(rc::accept_dedicated_resume(&state,e.owner,yes,seq,&receipt)==rc::kStatusOk);
    }
    check();
  };
  for(unsigned step=0;step<5000;++step) {
    const unsigned i=random()%256;reserve(i,step+257);
    const auto owner=state.entries[i].owner;
    const unsigned outcome=random()%3;
    auto control=outcome==0?initial_entries.entries[i].control:state.entries[i].control;
    control.lifecycle_state=outcome==0?ps::kLifecycleReady:
        outcome==1?ps::kLifecyclePaused:ps::kLifecycleTerminal;
    control.commit_epoch=1;
    if(control.lifecycle_state==ps::kLifecyclePaused) {
      control.union_arm=ps::shared_layout::kUnionArmBoundary;
      control.boundary_reason=ps::shared_layout::kBoundaryReasonAnyHit;
    }
    const auto* reference=outcome==0?&initial_entries.entries[i].ready_entry:nullptr;
    assert(rc::replace_after_commit(&state,owner,control,reference)==rc::kStatusOk);check();
  }
  for(unsigned i=0;i<256;++i) {
    reserve(i,5257+i);
    auto control=state.entries[i].control;const auto owner=state.entries[i].owner;
    control.lifecycle_state=ps::kLifecycleTerminal;
    assert(rc::replace_after_commit(&state,owner,control,nullptr)==rc::kStatusOk);
    assert(rc::retire(&state,owner)==rc::kStatusOk);check();
  }
  assert(state.live_count==0);
}
static void binding_flows() {
  namespace owner=rtcore::v05::request_owner;
  owner::allocator_state_v0 allocator{};owner::initialize_allocator(&allocator);
  auto census=[&]() {
    unsigned live=0;for(const auto &slot:allocator.request_slots) live+=slot.live;
    assert(!allocator.observed_bind_flow_invalid && live==allocator.observed_bindings);
    assert(allocator.observed_bind_acquires-allocator.observed_bind_releases==live);
  };
  owner::new_warp_plan_v0 plans[8]{};
  for(unsigned warp=0;warp<8;++warp) {
    owner::warp_identity_v0 identity{};identity.warp_uid=warp+1;identity.warp_id=warp;identity.active_mask=0xffffffffu;
    assert(owner::prepare_new_warp(allocator,identity,&plans[warp])==owner::kStatusOk);
    assert(owner::commit_new_warp(&allocator,plans[warp])==owner::kStatusOk);census();
  }
  assert(allocator.observed_bindings==256);
  for(unsigned lane:{0u,3u}) {
    owner::release_lane_plan_v0 release{};
    assert(owner::prepare_release_lane(allocator,plans[0].resident_warp_slot,0,1,0,lane,&release)==owner::kStatusOk);
    assert(owner::commit_release_lane(&allocator,release)==owner::kStatusOk);census();
    const auto before=allocator;
    assert(owner::commit_release_lane(&allocator,release)==owner::kStatusStalePlan);
    assert(!std::memcmp(&before,&allocator,sizeof(allocator)));census();
  }
  owner::mask_shrink_plan_v0 shrink{};
  assert(owner::prepare_mask_shrink(allocator,plans[0].resident_warp_slot,0,1,9,0,0xffff0000u,&shrink)==owner::kStatusOk);
  assert(owner::commit_mask_shrink(&allocator,shrink)==owner::kStatusOk);census();
  assert(allocator.observed_bindings==240);
  for(unsigned warp=0;warp<8;++warp) {
    owner::release_warp_plan_v0 release{};
    assert(owner::prepare_release_warp(allocator,plans[warp].resident_warp_slot,0,warp ? warp+1 : 9,warp,&release)==owner::kStatusOk);
    assert(owner::commit_release_warp(&allocator,release)==owner::kStatusOk);census();
  }
  assert(allocator.observed_bind_acquires==256 && allocator.observed_bind_releases==256);
  // Saturating O failure does not reject functional admission.
  allocator.observed_bind_acquires=UINT64_MAX;
  owner::new_warp_plan_v0 next{};owner::warp_identity_v0 identity{};
  identity.warp_uid=100;identity.active_mask=1;
  assert(owner::prepare_new_warp(allocator,identity,&next)==owner::kStatusOk);
  assert(owner::commit_new_warp(&allocator,next)==owner::kStatusOk);
  assert(allocator.observed_bind_flow_invalid && allocator.observed_bindings==1);
  puts("PMU binding PASS:256 actual slots; lane/shrink/warp release, stale no-op, observer saturation does not block functional admission");
}
static void terminal_population() {
  namespace timing=rtcore::v05::timing_driver;
  timing::state_v0 state{};timing::initialize(&state);
  rtcore::v05::request_owner::warp_identity_v0 identity{};
  identity.owner_hw_sid=0;identity.warp_id=0;identity.warp_uid=1;identity.active_mask=0xffffffffu;
  timing::new_submit_plan_v0 plan{};
  assert(timing::prepare_new_submit(state,identity,&plan)==timing::kStatusOk);
  assert(timing::commit_new_submit(&state,plan)==timing::kStatusOk);
  for(unsigned lane=0;lane<32;++lane) {
    assert(timing::arm_terminal_after_completed_result_commit(&state,plan.owner_plan.lane_bindings[lane],1,1,
      timing::kTerminalBoundaryFinalMiss)==timing::kStatusOk);
    assert(state.observed_terminal_pending==lane+1);
  }
  assert(state.request_control.observed_bindings==32);
  const auto before=state;
  assert(timing::arm_terminal_after_completed_result_commit(&state,plan.owner_plan.lane_bindings[0],1,1,
    timing::kTerminalBoundaryFinalMiss)==timing::kStatusCommitMismatch);
  assert(!std::memcmp(&state,&before,sizeof(state)));
  for(unsigned lane=0;lane<32;++lane) {
    assert(timing::consume_terminal_boundary(&state,plan.owner_plan.lane_bindings[lane],1,1,
      timing::kTerminalBoundaryFinalMiss)==timing::kStatusOk);
    assert(state.observed_terminal_pending==31-lane);
    assert(state.request_control.observed_bindings==32);
  }
  timing::retire_plan_v0 retire{};
  assert(timing::prepare_retire(state,plan.owner_plan.resident_warp_slot,0,1,0,&retire)==timing::kStatusOk);
  assert(timing::commit_retire(&state,retire)==timing::kStatusOk);
  assert(state.observed_terminal_pending==0 && state.request_control.observed_bindings==0);
  puts("PMU population PASS: all256 real RC mutations / 5000 phase and dedicated-resume steps;32 terminal arms / consume and normal retirement");
}
int main() {
  binding_flows();
  terminal_population();
  populations();
  rc::engine_state_v1 state{};rc::initialize(&state,true);
  publish(state,0,false);publish(state,8,true);publish(state,16,false);publish(state,24,true);
  assert(rc::target_count(state)==5);
  assert(rc::classify_entry(state.entries[8].ready_entry)==rc::kTargetPrimitive);
  assert(rc::physical_target(state.entries[8],true)==rc::kTargetProcedural);
  rc::target_selection_v1 t{},p{};
  assert(rc::select_target(state,rc::kTargetTriangle,&t)==rc::kStatusOk);
  assert(rc::select_target(state,rc::kTargetProcedural,&p)==rc::kStatusOk);
  assert(t.winner.entry_index==0 && p.winner.entry_index==8 && t.selected_bank==p.selected_bank);
  rc::bank_ready_latches_v1 latches{};
  assert(rc::step_bank_ready_latches(state,nullptr,100,&latches)==rc::kStatusOk && latches.fills==2);
  rc::candidate_v1 candidate{};
  assert(rc::peek_bank_ready_latch(state,latches,0,rc::kTargetProcedural,100,&candidate)==rc::kStatusNoReadyCandidate);
  assert(rc::peek_bank_ready_latch(state,latches,0,rc::kTargetProcedural,101,&candidate)==rc::kStatusOk);
  rtcore::v05::private139_address_prefetch::address_ready_v1 address{};
  address.owner=(uint64_t{1}<<32)|108;address.request_index=8;address.private_epoch=1;
  address.request_mutation_epoch=candidate.expected_entry_mutation_epoch;
  address.bvh_address=0x2000;address.target=rc::kTargetProcedural;address.transaction_bytes=64;
  address.payload_kind=tn::kProceduralPayloadKind;
  namespace pa=rtcore::v05::private139_address_prefetch;
  namespace pr=rtcore::v05::private_state_139;
  pr::array_v1 array{};pr::row_v1 row{};row.active_as.device_base=0x100000;
  row.frontier[0].block_index=4;row.frontier[0].near_t_bits=0x3f800000;
  row.frontier[0].payload_kind=tn::kProceduralPayloadKind;
  row.frontier[0].control=ss::make_control(ss::kEntryDirectTarget,ss::kDomainBlas,0,true,false);
  pr::image_v1 image{};assert(pr::encode_row(row,1,&image)==pr::kStatusOk);
  assert(pr::install(&array,8,address.owner,1,image,1)==pr::kStatusOk);
  pa::model_v1 model{};assert(pa::initialize(&model,2,1)==pa::kStatusOk);
  pa::nomination_v1 nom{};nom.owner=address.owner;nom.private_epoch=1;
  nom.request_mutation_epoch=address.request_mutation_epoch;nom.age=1;nom.request_index=8;
  nom.target=rc::kTargetProcedural;
  assert(pa::issue_nonroot(&model,array,nom,100)==pa::kStatusOk);
  assert(pa::step(&model,array,101)==pa::kStatusOk);
  assert(pa::peek_ready(model,0,&address)==pa::kStatusOk);
  assert(address.target==rc::kTargetProcedural && address.payload_kind==tn::kProceduralPayloadKind && address.bvh_address==0x100100);
  assert(rc::attach_bank_ready_address(state,&latches,address,101)==rc::kStatusOk);
  decltype(address) read{};
  assert(rc::peek_bank_ready_address(state,latches,0,rc::kTargetProcedural,101,&candidate,&read)==rc::kStatusNoReadyCandidate);
  assert(rc::peek_bank_ready_address(state,latches,0,rc::kTargetProcedural,102,&candidate,&read)==rc::kStatusOk);
  rc::resource_acceptance_v1 no{},yes{};yes.operation_slot_accepted=yes.operand_credit_accepted=yes.memory_credit_accepted=1;
  rc::reservation_receipt_v1 receipt{};
  const auto before=state;
  assert(rc::accept_target_winner(&state,t,no,1,&receipt)==rc::kStatusResourceBackpressure);
  assert(std::memcmp(&state,&before,sizeof(state))==0);
  assert(rc::accept_target_winner(&state,p,yes,1,&receipt)==rc::kStatusOk);
  assert(rc::release_bank_ready_latch(&latches,p.winner)==rc::kStatusOk);
  assert(receipt.selected_slot_class==ps::kSlotClassPrimitive);
  assert(receipt.post_pop_control.selected_slot_class==ps::kSlotClassInvalid);
  assert(rc::select_target(state,rc::kTargetProcedural,&p)==rc::kStatusOk && p.winner.entry_index==24);
  assert(rc::select_target(state,rc::kTargetTriangle,&t)==rc::kStatusOk && t.winner.entry_index==0);
  assert(state.row_rr[0][rc::kTargetTriangle-1]==0 && state.row_rr[0][rc::kTargetProcedural-1]==2);
  assert(rc::accept_target_winner(&state,t,yes,2,&receipt)==rc::kStatusOk);
  assert(rc::release_bank_ready_latch(&latches,t.winner)==rc::kStatusOk);
  assert(rc::step_bank_ready_latches(state,nullptr,103,&latches)==rc::kStatusOk);
  assert(latches.stale_drops==0 && latches.address_stale_drops==0);
  assert(rc::peek_bank_ready_latch(state,latches,0,rc::kTargetProcedural,104,&candidate)==rc::kStatusOk && candidate.entry_index==24);
  const auto saved_latches=latches;
  ++state.entries[24].mutation_epoch;
  assert(rc::step_bank_ready_latches(state,nullptr,105,&latches)==rc::kStatusCandidateChanged);
  assert(!std::memcmp(&latches,&saved_latches,sizeof(latches)));
  assert(rc::select_target_from_latches(state,latches,rc::kTargetProcedural,nullptr,105,&p)==rc::kStatusCandidateChanged);
  assert(rc::peek_bank_ready_address(state,latches,0,rc::kTargetProcedural,105,&candidate,&read)==rc::kStatusCandidateChanged);
  rc::initialize(&state);publish(state,0,false);publish(state,8,true);
  assert(rc::target_count(state)==4);
  assert(rc::select_target(state,rc::kTargetProcedural,&p)==rc::kStatusNoReadyCandidate);
  assert(rc::select_target(state,rc::kTargetPrimitive,&t)==rc::kStatusOk && t.winner.entry_index==0);
  assert(rc::accept_target_winner(&state,t,yes,3,&receipt)==rc::kStatusOk);
  assert(rc::select_target(state,rc::kTargetPrimitive,&t)==rc::kStatusOk && t.winner.entry_index==8);
  puts("physical scheduler PASS: same-bank independent leaf nominees/RR/latches, blocked Triangle does not mask Procedural, real acceptance preserves logical ABI, old mode unchanged");
}
