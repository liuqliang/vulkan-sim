#include "rtcore_v05_complex_stack_timing.h"
#include <cassert>
#include <iostream>
#include <random>
namespace s = rtcore::v05::complex_stack_timing;
static void reserve(s::state_v1 &state, uint64_t id, bool ready, uint64_t cycle) {
  assert(s::reserve_operation(&state,id,s::kOperationFrontierControl,ready,cycle)==s::kStatusOk);
}
static void external_parent_wait() {
  auto cfg=s::split_config();cfg.input_width=4;
  s::state_v1 state{};s::cycle_result_v1 event{};
  assert(s::initialize(&state,cfg)==s::kStatusOk);
  reserve(state,11,false,0);reserve(state,12,true,0);
  uint8_t landing=255;
  assert(s::reserve_private139_input(&state,11,1,1,1,&landing));
  assert(s::accept_private139_input(&state,11,1,1,1,landing,1));
  // Private landed, parent still outstanding: only the other input may issue.
  assert(s::service_cycle(&state,1,&event,~uint32_t{1})==s::kStatusOk);
  assert(event.issued_count==1 && event.issued[0].reservation_id==12);
  for(uint64_t cycle=2;cycle<9;++cycle) {
    assert(s::service_cycle(&state,cycle,&event,~uint32_t{1})==s::kStatusOk);
    assert(event.issued_count==0 && state.operations[0].phase==s::kPhaseReserved);
    assert(s::active_pipeline_count(state)==0);
  }
  assert(s::accept_result(&state,12,8)==s::kStatusOk);
  assert(s::service_cycle(&state,9,&event)==s::kStatusOk);
  assert(event.issued_count==1 && event.issued[0].reservation_id==11 && event.issued[0].result_ready_cycle==10);
  assert(s::service_cycle(&state,10,&event)==s::kStatusOk);
  assert(s::accept_result(&state,11,10)==s::kStatusOk);
  assert(s::reserved_operation_count(state)==0 && s::result_ready_count(state)==0);
}
static void same_warp_resume_outputs() {
  s::state_v1 state{};s::cycle_result_v1 event{};
  assert(s::initialize(&state,s::split_config())==s::kStatusOk);
  // Two lane results of one warp, issued through the real one-wide pipeline.
  for(unsigned cycle=0;cycle<2;++cycle) {
    assert(s::reserve_operation(&state,100+cycle,s::kOperationShaderResume,true,cycle)==s::kStatusOk);
    assert(s::service_cycle(&state,cycle,&event)==s::kStatusOk && event.issued_count==1);
  }
  assert(s::service_cycle(&state,2,&event)==s::kStatusOk && event.issued_count==0);
  // Exhaust all four input positions while both outputs are held.
  for(unsigned cycle=2;cycle<6;++cycle)
    assert(s::reserve_operation(&state,200+cycle,s::kOperationFrontierControl,false,cycle)==s::kStatusOk);
  assert(!s::input_available(state,6));
  unsigned calls=0;
  assert(s::visit_results(state,s::kOperationShaderResume,[&](uint64_t id) {
    assert(id==100+calls++);
    if(id==100)return false;
    return s::store_final_result(&state,id,nullptr,nullptr,0,6);
  }));
  assert(calls==2 && s::result_ready_count(state)==2);
  calls=0;
  assert(s::visit_results(state,s::kOperationShaderResume,[&](uint64_t id) {
    assert(id==100);++calls;return s::store_final_result(&state,id,nullptr,nullptr,0,7);
  }));
  assert(calls==1); // Registered second output is never reoffered while held.
  assert(!s::visit_results(state,s::kOperationShaderResume,[](uint64_t){assert(false);return false;}));
  assert(s::accept_result(&state,100,8)==s::kStatusOk);
  assert(s::accept_result(&state,101,8)==s::kStatusOk);
  std::cout << "Resume output visitor PASS: same-warp lanes, refused first, full input queue, stable held/forwarded outputs\n";
}
int main() {
  external_parent_wait();
  same_warp_resume_outputs();
  auto cfg=s::split_config(); cfg.input_width=4; s::state_v1 state{}; s::cycle_result_v1 event{};
  assert(s::initialize(&state,cfg)==s::kStatusOk);
  reserve(state,1,false,0); reserve(state,2,false,0); reserve(state,3,true,0); reserve(state,4,true,0);
  assert(s::reserve_operation(&state,5,s::kOperationFrontierControl,true,0)==s::kStatusOperationCapacity);
  uint8_t a=255,b=255;
  assert(s::reserve_private139_input(&state,1,1,2,1,&a));
  assert(s::reserve_private139_input(&state,2,2,2,1,&b));
  assert(a!=b);
  assert(s::service_cycle(&state,1,&event)==s::kStatusOk && event.issued_count==1);
  assert(event.issued[0].reservation_id==3); // waiting SRAM inputs do not lock compute
  assert(s::accept_private139_input(&state,1,1,2,1,a,2));
  assert(s::accept_private139_input(&state,2,2,2,1,b,2));
  assert(!s::accept_private139_input(&state,2,2,2,1,b,2));
  assert(s::service_cycle(&state,2,&event)==s::kStatusOk && event.issued_count==1);
  assert(event.issued[0].reservation_id==4 && event.issued[0].result_ready_cycle==3);
  assert(s::reserve_operation(&state,5,s::kOperationFrontierControl,true,2)==s::kStatusOperationCapacity);
  assert(s::service_cycle(&state,3,&event)==s::kStatusOk && !event.issued_count);
  assert(s::result_ready_count(state)==2 && s::active_pipeline_count(state)==0);
  reserve(state,5,false,3); // output blockage does not retain the old input
  assert(s::accept_result(&state,3,3)==s::kStatusOk);
  assert(s::service_cycle(&state,4,&event)==s::kStatusOk && event.issued_count==1);
  assert(event.issued[0].reservation_id==1);
  reserve(state,6,true,4);
  uint8_t c=255;
  assert(s::reserve_private139_input(&state,5,5,6,1,&c));
  assert(s::cancel_private139_input(&state,5,5,6,1,c));
  assert(s::mark_operands_ready(&state,5)==s::kStatusOk);
  for (uint64_t cycle=5;cycle<20;++cycle) {
    assert(s::service_cycle(&state,cycle,&event)==s::kStatusOk);
    for (unsigned i=cfg.input_capacity;i<cfg.operation_capacity;++i)
      if(state.operations[i].valid) assert(s::accept_result(&state,state.operations[i].reservation_id,cycle)==s::kStatusOk);
  }
  assert(state.total_reserved==6 && state.total_retired==6 && !state.result_reserved_mask);
  // Capture before the main cycle service cannot make the same result slot
  // reusable in that edge; promotion also releases its input only next cycle.
  auto narrow=cfg; narrow.result_capacity=1; narrow.operation_capacity=5;
  assert(s::initialize(&state,narrow)==s::kStatusOk);
  reserve(state,1,true,0);
  assert(s::service_cycle(&state,0,&event)==s::kStatusOk && event.issued_count==1);
  s::operation_receipt_v1 receipt{};
  assert(s::promote_result_ready(&state,1,1,&receipt)==s::kStatusOk);
  assert(s::accept_result(&state,1,1)==s::kStatusOk);
  reserve(state,2,true,1);
  assert(s::service_cycle(&state,1,&event)==s::kStatusOk && !event.issued_count);
  assert(s::service_cycle(&state,2,&event)==s::kStatusOk && event.issued_count==1);
  assert(s::reserve_operation(&state,3,s::kOperationNodeMultiChild,true,2)==s::kStatusInvalidArgument);
  assert(s::reserve_operation(&state,3,s::kOperationInstanceEnter,true,2)==s::kStatusInvalidArgument);
  // Final bytes remain in the reserved output, independently of RC/ACK.
  assert(s::initialize(&state,narrow)==s::kStatusOk);
  reserve(state,90,true,0);
  assert(s::service_cycle(&state,0,&event)==s::kStatusOk);
  assert(s::service_cycle(&state,1,&event)==s::kStatusOk);
  rtcore::v05::private_state_139::image_v1 image{};
  uint8_t fragments[s::kMaxFinalFragments][32]{};
  for(unsigned i=0;i<s::kMaxFinalFragments;++i)
    for(unsigned j=0;j<32;++j) fragments[i][j]=i*7+j;
  assert(!s::store_final_result(&state,91,&image,fragments,28,1));
  assert(s::store_final_result(&state,90,&image,fragments,28,1));
  assert(!s::store_final_result(&state,90,&image,fragments,28,1));
  assert(s::accept_result(&state,90,1)==s::kStatusResultNotReady);
  for(int i=27;i>=0;--i) {
    const auto *bytes=s::memory_result(state,90,i); assert(bytes);
    for(unsigned j=0;j<32;++j) assert(bytes[j]==fragments[i][j]);
    assert(s::capture_memory_result(&state,90,i));
    assert(!s::capture_memory_result(&state,90,i));
    assert(!s::memory_result(state,90,i));
    assert(s::accept_result(&state,90,2)==s::kStatusResultNotReady);
  }
  assert(!s::capture_memory_result(&state,90,28));
  assert(s::private_result(state,90));
  assert(s::capture_private_result(&state,90));
  assert(!s::capture_private_result(&state,90));
  assert(s::accept_result(&state,90,2)==s::kStatusOk);
  reserve(state,91,true,2);
  assert(s::service_cycle(&state,2,&event)==s::kStatusOk && !event.issued_count);
  assert(s::service_cycle(&state,3,&event)==s::kStatusOk && event.issued_count==1);
  assert(s::service_cycle(&state,4,&event)==s::kStatusOk);
  assert(s::store_final_result(&state,91,nullptr,nullptr,0,4));
  assert(s::accept_result(&state,91,3)==s::kStatusCycleRegression);
  assert(s::accept_result(&state,91,4)==s::kStatusOk);
  assert(state.total_private_stored==1 && state.total_private_captured==1);
  assert(state.total_memory_stored==28 && state.total_memory_captured==28);
  // Both sources consume one common default admission budget. Refusal must
  // neither consume a slot nor advance age; next cycle refreshes the budget.
  assert(s::initialize(&state,s::split_config())==s::kStatusOk);
  reserve(state,1,false,0);
  assert(!s::input_available(state,0));
  assert(s::reserve_operation(&state,2,s::kOperationShaderResume,false,0)==s::kStatusInputBandwidth);
  assert(state.total_reserved==1 && state.next_reservation_age==2);
  assert(s::input_available(state,1));
  assert(s::reserve_operation(&state,2,s::kOperationShaderResume,false,1)==s::kStatusOk);
  assert(s::reserve_operation(&state,3,s::kOperationFrontierControl,false,1)==s::kStatusInputBandwidth);
  assert(s::reserve_operation(&state,3,s::kOperationFrontierControl,false,0)==s::kStatusCycleRegression);
  assert(state.total_reserved==2 && state.total_input_bandwidth_refusals==2);
  auto wide=s::split_config(); wide.input_width=2;
  assert(s::initialize(&state,wide)==s::kStatusOk);
  reserve(state,1,false,0); reserve(state,2,false,0);
  assert(s::reserve_operation(&state,3,s::kOperationShaderResume,false,0)==s::kStatusInputBandwidth);
  for(unsigned seed=1;seed<=100;++seed) {
    std::mt19937 rng(seed); s::initialize(&state,cfg); uint64_t next=1;
    for(uint64_t cycle=0;cycle<2000;++cycle) {
      if(next<=100 && rng()%2) {
        auto r=s::reserve_operation(&state,next,next%2 ? s::kOperationFrontierControl : s::kOperationShaderResume,false,cycle);
        assert(r==s::kStatusOk || r==s::kStatusOperationCapacity);
        if(r==s::kStatusOk) ++next;
      }
      for(unsigned i=0;i<cfg.input_capacity;++i)
        if(state.operations[i].valid && state.operations[i].phase==s::kPhaseReserved &&
           !state.operations[i].operands_ready && (rng()%4==0 || cycle>1500))
          assert(s::mark_operands_ready(&state,state.operations[i].reservation_id)==s::kStatusOk);
      assert(s::service_cycle(&state,cycle,&event)==s::kStatusOk);
      assert(event.issued_count<=1 && s::result_ready_count(state)<=2 && s::active_pipeline_count(state)<=1);
      for(unsigned i=cfg.input_capacity;i<cfg.operation_capacity;++i) {
        if(!state.operations[i].valid) continue;
        const auto id=state.operations[i].reservation_id;
        auto *payload=s::final_payload(state,id); assert(payload);
        if(!payload->forwarded) {
          for(unsigned f=0;f<3;++f)
            for(unsigned j=0;j<32;++j) fragments[f][j]=uint8_t(id+f+j);
          assert(s::store_final_result(&state,id,&image,fragments,3,cycle));
        }
        // Refusals preserve the exact bytes; consumers may accept in any order.
        for(unsigned f=0;f<3;++f) {
          const auto *bytes=s::memory_result(state,id,f);
          if(!bytes) continue;
          for(unsigned j=0;j<32;++j) assert(bytes[j]==uint8_t(id+f+j));
          if(rng()%5==0 || cycle>1500) assert(s::capture_memory_result(&state,id,f));
        }
        if(s::private_result(state,id) && (rng()%7==0 || cycle>1500))
          assert(s::capture_private_result(&state,id));
        payload=s::final_payload(state,id);
        const bool pending=payload->private_valid || payload->memory_pending_mask;
        assert(s::accept_result(&state,id,cycle)==(pending ? s::kStatusResultNotReady : s::kStatusOk));
      }
      unsigned inputs=0;
      for(unsigned i=0;i<cfg.input_capacity;++i) inputs+=state.operations[i].valid!=0;
      assert(inputs<=4 && s::reserved_operation_count(state)<=6);
      assert(state.total_reserved - state.observed_input_handoffs == inputs && !state.observed_flow_invalid);
      assert(state.total_issued - state.total_retired == unsigned(__builtin_popcount(state.result_reserved_mask)));
    }
    assert(next==101 && state.total_issued==100 && state.total_retired==100);
    assert(state.total_issued_by_kind[s::kOperationShaderResume]==50);
    assert(state.total_issued_by_kind[s::kOperationFrontierControl]==50);
    assert(!state.result_reserved_mask && !s::reserved_operation_count(state));
    assert(state.total_payload_forwarded==100 && state.total_memory_stored==300);
    assert(state.total_memory_captured==300 && state.total_private_captured==100);
  }
  // Observation overflow must diagnose without blocking the real handoff.
  assert(s::initialize(&state,s::split_config())==s::kStatusOk);
  reserve(state,1,true,0);
  state.observed_input_handoffs=UINT64_MAX;
  assert(s::service_cycle(&state,0,&event)==s::kStatusOk);
  assert(s::service_cycle(&state,1,&event)==s::kStatusOk);
  assert(state.observed_flow_invalid && state.observed_input_handoffs==UINT64_MAX);
  assert(s::result_ready_count(state)==1);
  assert(s::accept_result(&state,1,1)==s::kStatusOk);
  std::cout<<"Complex slots PASS: 4 inputs/2 reserved results, latency1/II1, ready RR, SRAM landing independent, held outputs, next-cycle reuse, 100 randomized drain histories\n";
}
