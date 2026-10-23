#include "rtcore_v05_fetch_target_queue.h"
#include <cassert>
#include <cstring>
#include <memory>
#include <cstdio>
namespace q = rtcore::v05::fetch_target;
namespace n = rtcore::v05::typed_node;
static q::reservation_input_v0 input(unsigned id, uint8_t kind) {
  q::reservation_input_v0 r{};
  r.owner.request_identity=id; r.owner.generation=1; r.owner.lane_id=id%32;
  r.target_operation_seq=id; r.target_kind=q::kTargetPrimitive;
  r.raw_payload_base_address=0x1000+id*128; r.raw_payload_bytes=64;
  r.target_reference.payload_kind=kind; r.target_reference.payload_byte_count=64;
  r.target_reference.level=n::kLevelBlas;
  r.target_reference.source_kind=q::kTargetReferenceSelectedFetchCompatibilityAdapter;
  r.target_reference.proxy_delegated=1;
  r.required_operand_mask=q::kOperandTargetReferenceValid|q::kOperandRawPayloadValid;
  return r;
}
static unsigned observed_budget=0,observed_capacity=0;
static unsigned observed_targets[4]{};
static void observe(const q::engine_state_v0 &engine,const q::reservation_input_v0 &,
    q::target_kind target,uint64_t,q::status_kind status,uint8_t first,uint8_t end) {
  const unsigned capacity=target==q::kTargetNode ? engine.config.node_capacity : target==q::kTargetInstance ? engine.config.instance_capacity : engine.config.primitive_capacity;
  assert(target>=q::kTargetNode && target<=q::kTargetInstance && first<end && end<=capacity);
  ++observed_targets[target];
  assert(status==q::kStatusReservationBudgetBackpressure || status==q::kStatusCapacityBackpressure);
  (status==q::kStatusReservationBudgetBackpressure ? observed_budget : observed_capacity)++;
}
static void stable_instance_offer() {
  auto state=std::unique_ptr<q::engine_state_v0>(new q::engine_state_v0);
  q::config_v0 cfg{}; cfg.node_capacity=cfg.primitive_capacity=1;
  cfg.node_reservation_width=cfg.primitive_reservation_width=cfg.instance_reservation_width=1;
  cfg.instance_capacity=8;
  assert(q::initialize(state.get(),cfg)==q::kStatusOk);
  q::reservation_receipt_v0 receipt[8]{};
  uint8_t raw[128]{};
  for(unsigned i=0;i<8;++i) {
    auto request=input(i+1,n::kInstancePayloadKind);
    request.target_kind=q::kTargetInstance;request.raw_payload_bytes=128;
    request.target_reference.payload_byte_count=128;request.target_reference.level=n::kLevelTlas;
    assert(q::try_reserve(state.get(),request,i,&receipt[i])==q::kStatusOk);
  }
  // Younger B starts preparation before older A's RAW returns. A becoming
  // ready must not replace B's offer while B owns the shared query service.
  assert(q::fill_raw_payload(state.get(),receipt[1],raw,128)==q::kStatusOk);
  q::operation_packet_v0 offered{},again{},head{},popped{};
  assert(q::peek_ready_operation(*state,q::kTargetInstance,&offered)==q::kStatusOk);
  assert(offered.reservation_id==receipt[1].reservation_id);
  for(unsigned i=0;i<8;++i) if(i!=1)
    assert(q::fill_raw_payload(state.get(),receipt[i],raw,128)==q::kStatusOk);
  assert(q::peek_ready_operation(*state,q::kTargetInstance,&head)==q::kStatusOk);
  assert(head.reservation_id==receipt[0].reservation_id);
  assert(q::peek_ready_instance_offer(*state,offered.reservation_id,&again)==q::kStatusOk);
  assert(!std::memcmp(&offered,&again,sizeof(offered)));
  assert(q::pop_ready_instance_offer(state.get(),offered.reservation_id,&popped)==q::kStatusOk);
  assert(!std::memcmp(&offered,&popped,sizeof(offered)));
  assert(q::peek_ready_instance_offer(*state,offered.reservation_id,&again)==q::kStatusUnknownReservation);
  assert(q::ready_slot_count(*state,q::kTargetInstance)==7);
  for(unsigned i=0;i<8;++i) if(i!=1) {
    assert(q::pop_ready_operation_kind(state.get(),q::kTargetInstance,q::kOperationFetchTarget,true,&popped)==q::kStatusOk);
    assert(popped.reservation_id==receipt[i].reservation_id);
  }
  assert(q::active_slot_count(*state,q::kTargetInstance)==0);
  std::puts("Instance stable offer PASS: older late RAW cannot replace query owner; exact selected pop; remaining order preserved; inventory0");
}
static void node_eight_slots() {
  static_assert(q::kDefaultNodeSlots==8,"selected Node capacity");
  auto state=std::unique_ptr<q::engine_state_v0>(new q::engine_state_v0);
  q::config_v0 cfg{};
  cfg.node_capacity=q::kDefaultNodeSlots;cfg.primitive_capacity=16;cfg.instance_capacity=8;
  cfg.node_reservation_width=cfg.primitive_reservation_width=cfg.instance_reservation_width=1;
  assert(q::initialize(state.get(),cfg)==q::kStatusOk);
  q::reservation_receipt_v0 receipts[8]{},extra{};
  auto request=input(1,n::kInternalPayloadKind);request.target_kind=q::kTargetNode;
  for(unsigned i=0;i<8;++i) {
    request.owner.request_identity=i+1;request.target_operation_seq=i+1;
    assert(q::try_reserve(state.get(),request,i,&receipts[i])==q::kStatusOk);
  }
  assert(q::try_reserve(state.get(),request,8,&extra)==q::kStatusCapacityBackpressure);
  uint8_t raw[64];for(unsigned b=0;b<64;++b)raw[b]=uint8_t(b);
  // Reverse response order, with only the upper sector present at first.
  for(int i=7;i>=0;--i)
    assert(q::fill_raw_payload_chunk(state.get(),receipts[i],1,2,raw+32,32)==q::kStatusOk);
  assert(q::ready_slot_count(*state,q::kTargetNode)==0);
  for(int i=7;i>=0;--i)
    assert(q::fill_raw_payload_chunk(state.get(),receipts[i],0,2,raw,32)==q::kStatusOk);
  q::operation_packet_v0 packet{};
  for(unsigned i=0;i<8;++i) {
    assert(q::pop_ready_operation_kind(state.get(),q::kTargetNode,q::kOperationFetchTarget,true,&packet)==q::kStatusOk);
    assert(packet.reservation_id==receipts[i].reservation_id);
    assert(!std::memcmp(packet.raw_payload,raw,64));
  }
  assert(q::active_slot_count(*state,q::kTargetNode)==0);
  request.owner.request_identity=9;request.target_operation_seq=9;
  assert(q::try_reserve(state.get(),request,9,&extra)==q::kStatusOk);
  assert(q::fill_raw_payload(state.get(),extra,raw,64)==q::kStatusOk);
  assert(q::pop_ready_operation_kind(state.get(),q::kTargetNode,q::kOperationFetchTarget,true,&packet)==q::kStatusOk);
  assert(q::active_slot_count(*state,q::kTargetNode)==0);
  std::puts("Node8 PASS: saturation, partial/OOO two-sector returns, reservation order, reuse, inventory0");
}
int main() {
  node_eight_slots();
  stable_instance_offer();
  q::set_reservation_refusal_observer(observe);
  auto s=std::unique_ptr<q::engine_state_v0>(new q::engine_state_v0);
  q::config_v0 c{}; c.node_capacity=1; c.node_reservation_width=1;
  c.primitive_capacity=16; c.primitive_reservation_width=1;
  c.instance_capacity=1; c.instance_reservation_width=1;
  c.triangle_capacity=8; c.procedural_capacity=8;
  assert(q::initialize(s.get(),c)==q::kStatusOk);
  auto bad=c; bad.procedural_capacity=7;
  assert(q::initialize(s.get(),bad)==q::kStatusInvalidConfiguration);
  q::reservation_receipt_v0 t[8]{},p[8]{},extra{};
  for(unsigned i=0;i<8;++i) {
    assert(q::try_reserve(s.get(),input(i+1,n::kQuadPayloadKind),i,&t[i])==q::kStatusOk);
    assert(q::try_reserve(s.get(),input(i+41,n::kProceduralPayloadKind),i,&p[i])==q::kStatusOk);
    assert(t[i].slot_index==i && p[i].slot_index==i+8);
    assert(q::try_reserve(s.get(),input(90,n::kQuadPayloadKind),i,&extra)==q::kStatusReservationBudgetBackpressure);
  }
  assert(s->triangle_counters.accepted==8 && s->procedural_counters.accepted==8);
  assert(q::active_leaf_slot_count(*s,n::kQuadPayloadKind)==8);
  assert(q::active_leaf_slot_count(*s,n::kProceduralPayloadKind)==8);
  assert(q::try_reserve(s.get(),input(90,n::kQuadPayloadKind),20,&extra)==q::kStatusCapacityBackpressure);
  uint8_t bytes[64]; std::memset(bytes,0x67,sizeof(bytes));
  // SRAM delivery completes the already-owned input carrier, independently
  // of compute acceptance. No advance arithmetic reservation is required.
  assert(q::require_private139_read(s.get(),p[3])==q::kStatusOk);
  // Make an older Triangle ready first; Procedural must still issue.
  assert(q::fill_raw_payload(s.get(),t[0],bytes,64)==q::kStatusOk);
  assert(q::fill_raw_payload_chunk(s.get(),p[3],1,2,bytes+32,32)==q::kStatusOk);
  q::operation_packet_v0 packet{};
  assert(q::peek_ready_leaf(*s,n::kProceduralPayloadKind,&packet)==q::kStatusNoReadyOperation);
  assert(q::fill_raw_payload_chunk(s.get(),p[3],0,2,bytes,32)==q::kStatusOk);
  assert(q::peek_ready_leaf(*s,n::kProceduralPayloadKind,&packet)==q::kStatusNoReadyOperation);
  assert(q::complete_private139_read(s.get(),p[3])==q::kStatusOk);
  assert(q::complete_private139_read(s.get(),p[3])==q::kStatusStaleReservation);
  for(unsigned cycle=8;cycle<20;++cycle) {
    assert(q::pop_ready_leaf(s.get(),n::kProceduralPayloadKind,false,cycle,&packet)==q::kStatusUnitInputBackpressure);
    assert(q::peek_ready_leaf(*s,n::kProceduralPayloadKind,&packet)==q::kStatusOk);
    assert(packet.private139_input_reservation_valid==0);
    assert(std::memcmp(packet.raw_payload,bytes,64)==0);
    assert(s->primitive_slots[p[3].slot_index].metadata.private139_ready==1);
  }
  assert(q::fill_raw_payload(s.get(),p[1],bytes,64)==q::kStatusOk);
  assert(q::pop_ready_leaf(s.get(),n::kQuadPayloadKind,false,20,&packet)==q::kStatusUnitInputBackpressure);
  assert(q::peek_ready_leaf(*s,n::kProceduralPayloadKind,&packet)==q::kStatusOk && packet.owner.request_identity==42);
  assert(q::pop_ready_leaf(s.get(),n::kProceduralPayloadKind,true,20,&packet)==q::kStatusOk && packet.owner.request_identity==42);
  assert(std::memcmp(packet.raw_payload,bytes,64)==0);
  assert(q::pop_ready_leaf(s.get(),n::kProceduralPayloadKind,true,20,&packet)==q::kStatusOk && packet.owner.request_identity==44);
  // A free Procedural slot cannot expand a full Triangle input pool.
  assert(q::try_reserve(s.get(),input(90,n::kQuadPayloadKind),21,&extra)==q::kStatusCapacityBackpressure);
  assert(q::try_reserve(s.get(),input(91,n::kProceduralPayloadKind),21,&extra)==q::kStatusOk && extra.slot_index==9);
  assert(q::pop_ready_leaf(s.get(),n::kQuadPayloadKind,true,21,&packet)==q::kStatusOk && packet.owner.request_identity==1);
  assert(q::try_reserve(s.get(),input(92,n::kQuadPayloadKind),21,&extra)==q::kStatusCapacityBackpressure);
  assert(q::try_reserve(s.get(),input(92,n::kQuadPayloadKind),22,&extra)==q::kStatusOk && extra.slot_index==0);
  // An unrelated pop neither frees nor overwrites the other leaf's input.
  assert(q::active_leaf_slot_count(*s,n::kQuadPayloadKind)==8);
  assert(q::active_leaf_slot_count(*s,n::kProceduralPayloadKind)==7);
  auto copy=std::unique_ptr<q::engine_state_v0>(new q::engine_state_v0);
  assert(q::copy_active_state(copy.get(),*s)==q::kStatusOk);
  assert(copy->procedural_ready_cursor==s->procedural_ready_cursor &&
         copy->triangle_window.accepted_this_cycle==1 && copy->procedural_window.accepted_this_cycle==1);
  // Compatibility mode is explicitly shared and preserves its original width.
  c.triangle_capacity=c.procedural_capacity=0;
  assert(q::initialize(s.get(),c)==q::kStatusOk);
  assert(q::try_reserve(s.get(),input(1,n::kQuadPayloadKind),1,&extra)==q::kStatusOk);
  assert(q::try_reserve(s.get(),input(2,n::kProceduralPayloadKind),1,&extra)==q::kStatusReservationBudgetBackpressure);
  // Root/child Node and Instance share the same actual refusal callback; it
  // must preserve both width and capacity failures for each physical range.
  for(auto target:{q::kTargetNode,q::kTargetInstance}) {
    assert(q::initialize(s.get(),c)==q::kStatusOk);
    auto request=input(21,target==q::kTargetNode ? n::kInternalPayloadKind : n::kInstancePayloadKind);
    request.target_kind=target;request.raw_payload_bytes=target==q::kTargetNode ? 64 : 128;
    request.target_reference.payload_byte_count=request.raw_payload_bytes;
    request.target_reference.level=target==q::kTargetNode ? n::kLevelBlas : n::kLevelTlas;
    assert(q::try_reserve(s.get(),request,1,&extra)==q::kStatusOk);
    const unsigned before=observed_targets[target];
    assert(q::try_reserve(s.get(),request,1,&extra)==q::kStatusReservationBudgetBackpressure);
    assert(q::try_reserve(s.get(),request,2,&extra)==q::kStatusCapacityBackpressure);
    assert(observed_targets[target]==before+2);
  }
  assert(q::initialize(s.get(),c)==q::kStatusOk);
  assert(q::try_reserve(s.get(),input(1,n::kQuadPayloadKind),1,&extra)==q::kStatusOk);
  assert(observed_budget>=9 && observed_capacity>=1);
  q::set_reservation_refusal_observer(NULL);
  const unsigned saved_budget=observed_budget,saved_capacity=observed_capacity;
  assert(q::try_reserve(s.get(),input(3,n::kQuadPayloadKind),1,&extra)==q::kStatusReservationBudgetBackpressure);
  assert(observed_budget==saved_budget && observed_capacity==saved_capacity);
  std::puts("leaf input PASS: independent 8+8 capacity, same-cycle reservations, subtype RR, no cross-unit HOL, out-of-order input fill, compatibility width");
}
