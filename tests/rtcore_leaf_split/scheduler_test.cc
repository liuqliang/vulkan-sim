#include "rtcore_v05_request_control.h"
#include "rtcore_v05_private139_address_prefetch.h"
#include <cassert>
#include <cstring>
#include <cstdio>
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
int main() {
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
  assert(receipt.selected_slot_class==ps::kSlotClassPrimitive);
  assert(receipt.post_pop_control.selected_slot_class==ps::kSlotClassInvalid);
  assert(rc::select_target(state,rc::kTargetProcedural,&p)==rc::kStatusOk && p.winner.entry_index==24);
  assert(rc::select_target(state,rc::kTargetTriangle,&t)==rc::kStatusOk && t.winner.entry_index==0);
  assert(state.row_rr[0][rc::kTargetTriangle-1]==0 && state.row_rr[0][rc::kTargetProcedural-1]==2);
  assert(rc::accept_target_winner(&state,t,yes,2,&receipt)==rc::kStatusOk);
  assert(rc::step_bank_ready_latches(state,nullptr,103,&latches)==rc::kStatusOk);
  assert(latches.stale_drops==2 && latches.address_stale_drops==1);
  assert(rc::peek_bank_ready_latch(state,latches,0,rc::kTargetProcedural,104,&candidate)==rc::kStatusOk && candidate.entry_index==24);
  rc::initialize(&state);publish(state,0,false);publish(state,8,true);
  assert(rc::target_count(state)==4);
  assert(rc::select_target(state,rc::kTargetProcedural,&p)==rc::kStatusNoReadyCandidate);
  assert(rc::select_target(state,rc::kTargetPrimitive,&t)==rc::kStatusOk && t.winner.entry_index==0);
  assert(rc::accept_target_winner(&state,t,yes,3,&receipt)==rc::kStatusOk);
  assert(rc::select_target(state,rc::kTargetPrimitive,&t)==rc::kStatusOk && t.winner.entry_index==8);
  puts("physical scheduler PASS: same-bank independent leaf nominees/RR/latches, blocked Triangle does not mask Procedural, real acceptance preserves logical ABI, old mode unchanged");
}
