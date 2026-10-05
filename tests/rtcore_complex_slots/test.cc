#include "rtcore_v05_complex_stack_timing.h"
#include <cassert>
#include <iostream>
#include <random>
namespace s = rtcore::v05::complex_stack_timing;
static void reserve(s::state_v1 &state, uint64_t id, bool ready, uint64_t cycle) {
  assert(s::reserve_operation(&state,id,s::kOperationFrontierControl,ready,cycle)==s::kStatusOk);
}
int main() {
  auto cfg=s::split_config(); s::state_v1 state{}; s::cycle_result_v1 event{};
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
  for(unsigned seed=1;seed<=100;++seed) {
    std::mt19937 rng(seed); s::initialize(&state,cfg); uint64_t next=1;
    for(uint64_t cycle=0;cycle<2000;++cycle) {
      if(next<=100 && rng()%2) {
        auto r=s::reserve_operation(&state,next,s::kOperationFrontierControl,false,cycle);
        assert(r==s::kStatusOk || r==s::kStatusOperationCapacity);
        if(r==s::kStatusOk) ++next;
      }
      for(unsigned i=0;i<cfg.input_capacity;++i)
        if(state.operations[i].valid && state.operations[i].phase==s::kPhaseReserved &&
           !state.operations[i].operands_ready && (rng()%4==0 || cycle>1500))
          assert(s::mark_operands_ready(&state,state.operations[i].reservation_id)==s::kStatusOk);
      assert(s::service_cycle(&state,cycle,&event)==s::kStatusOk);
      assert(event.issued_count<=1 && s::result_ready_count(state)<=2 && s::active_pipeline_count(state)<=1);
      for(unsigned i=cfg.input_capacity;i<cfg.operation_capacity;++i)
        if(state.operations[i].valid && (rng()%3==0 || cycle>1500))
          assert(s::accept_result(&state,state.operations[i].reservation_id,cycle)==s::kStatusOk);
      unsigned inputs=0;
      for(unsigned i=0;i<cfg.input_capacity;++i) inputs+=state.operations[i].valid!=0;
      assert(inputs<=4 && s::reserved_operation_count(state)<=6);
    }
    assert(next==101 && state.total_issued==100 && state.total_retired==100);
    assert(!state.result_reserved_mask && !s::reserved_operation_count(state));
  }
  std::cout<<"Complex slots PASS: 4 inputs/2 reserved results, latency1/II1, ready RR, SRAM landing independent, held outputs, next-cycle reuse, 100 randomized drain histories\n";
}
