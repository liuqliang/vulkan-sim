#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include "rtcore_backend_v1_control_prepare.h"
#include "rtcore_backend_v1_context_sram.h"
using namespace rtcore;
static void check_resume_edges() {
  v05::request_control::resume_intents_v1 intents{};
  auto rows = [&](uint64_t cycle, unsigned cursor) {
    std::vector<unsigned> result;
    intents.for_each_visible(cycle, cursor, [&](unsigned row) { result.push_back(row); });
    return result;
  };
  for(unsigned row=0;row<256;row++) intents.capture(row,10);
  assert(rows(10,30).empty());
  for(unsigned cursor=0;cursor<256;cursor++) {
    const auto result=rows(11,cursor);
    assert(result.size()==256);
    for(unsigned i=0;i<256;i++) assert(result[i]==(cursor+i)%256);
  }
  for(unsigned row=0;row<256;row++) if(row!=30) intents.clear(row);
  intents.capture(30,12); // A command held across clocks keeps its original age.
  intents.capture(255,12);
  assert(rows(12,0)==std::vector<unsigned>{30});
  intents.clear(30);
  assert(rows(12,0).empty());
  intents.capture(30,13); // A second round for the same binding needs a fresh edge.
  assert(rows(13,0)==std::vector<unsigned>{255});
  assert((rows(14,64)==std::vector<unsigned>{255,30}));
  backend_v1::control_prepare prep;
  auto *winner=prep.nominate(255,4,1,backend_v1::control_prepare::Resume,14);
  assert(winner && winner->due==15);
  assert(!prep.nominate(30,4,1,backend_v1::control_prepare::Resume,15));
}
int main() {
  check_resume_edges();
  namespace a=v05::private139_atomic_sram;
  namespace p=v05::private_state_139;
  backend_v1::control_prepare model;
  a::model_v1 banks{};assert(a::initialize(&banks,4,1)==a::kStatusOk);
  v05::private_state_352::request_control_v1 cold{};
  cold.stack_count=6;cold.stack_top_ptr=5;cold.entry_valid_mask=63;
  cold.current_target_physical_index=5;cold.current_target_valid=1;
  auto packed=backend_v1::pack_cold_control(cold);
  assert((packed&7)==6 && ((packed>>3)&7)==5 && ((packed>>16)&7)==5);
  auto v=cold;v.request_identity=123;v.commit_epoch=99;v.lifecycle_state=4;v.selected_slot_class=2;
  assert(backend_v1::pack_cold_control(v)==packed); // V/hot fields not stored as cold bits
  model.install(0,packed);
  auto *packet=model.nominate(0,1,1,backend_v1::control_prepare::Raw,1);
  assert(packet && !model.nominate(8,1,2,backend_v1::control_prepare::Raw,1));
  assert(a::step(&banks,1)==a::kStatusOk);
  assert(a::note_address_read(&banks,0,1)==a::kStatusOk);
  // Same bank cannot serve late operands after front preparation that cycle.
  a::read_request_v1 read{};read.owner=1;read.private_epoch=1;read.reservation_id=1;
  read.age=1;read.request_index=4;read.operation_seq=1;read.slot_generation=1;
  read.target=1;read.unit_id=0;read.attempt=1;read.field_masks[p::kGroupAs]=1;
  a::read_tag_v1 tag{};
  assert(a::issue_read(&banks,read,1,&tag)==a::kStatusBankConflict);
  assert(banks.counters.bank_conflict_winner_loser[a::kClientAddress][a::kClientNode]==1);
  packet->state=2;packet->due=3;++model.count.grants;
  model.step(2);assert(packet->state==2);
  assert(a::step(&banks,2)==a::kStatusOk);
  assert(a::issue_read(&banks,read,2,&tag)==a::kStatusOk);
  model.step(3);assert(packet->state==3);
  assert(a::step(&banks,3)==a::kStatusOk);
  assert(a::complete(&banks,tag,a::kCompletionAccepted)==a::kStatusOk);
  model.consume(*packet,3);assert(!model.nominate(8,1,2,backend_v1::control_prepare::Raw,3));
  assert(model.nominate(8,1,2,backend_v1::control_prepare::Raw,4));
  // Random backpressure: stable owner/address, no duplicate issue on held packets.
  std::mt19937 random(129);
  unsigned consumed=0;
  for(unsigned cycle=4;cycle<1000;++cycle) {
    model.step(cycle);
    auto *q=model.find(8,backend_v1::control_prepare::Raw);
    if(q && q->state==1) {q->address=0x10000;q->state=2;q->due=cycle+3;++model.count.grants;}
    if(q && q->state==3) {
      assert(q->address==0x10000 && q->row==8);
      if(random()%7==0){model.consume(*q,cycle);++consumed;break;}
    }
  }
  assert(consumed==1 && !model.pending());model.retire(0);
  // AS/hot are the real SRAM values even if the obsolete FF mirror is poisoned.
  p::array_v1 array{};array.control_bindings_enabled=array.unified_control_sram=1;
  array.valid[0]=1;array.owner[0]=1;array.epoch[0]=1;
  array.active_as[0][2]=0x34;array.ray[0][50]=3;
  array.control[0].as_base=~uint64_t{0};array.control[0].hot_valid=0;
  p::control_binding_v1 binding{};
  assert(p::read_control(array,0,1,1,&binding)==p::kStatusOk);
  assert(binding.as_base==0x340000 && binding.hot_valid==3);
  uint8_t ray[p::kRayBytes]{};
  assert(p::read_group(array,0,1,1,p::kGroupRay,ray,sizeof(ray))==p::kStatusOk && ray[50]==3);
  ray[50]=2;
  assert(p::write_group(&array,0,1,1,p::kGroupRay,ray,sizeof(ray))==p::kStatusOk && array.ray[0][50]==2);
  // Cold-only writes use the real bank and ACK path, without inventing byte writes.
  a::model_v1 cold_banks{};assert(a::initialize(&cold_banks,4,1)==a::kStatusOk);
  a::write_request_v1 w{};w.owner=1;w.private_epoch=1;w.commit_epoch=1;
  w.age=1;w.request_index=0;w.operation_seq=1;
  a::write_tag_v1 wt{};
  assert(a::step(&cold_banks,1)==a::kStatusOk);
  assert(a::issue_write(&cold_banks,w,1,&wt)==a::kStatusInvalidArgument);
  w.cold_write=true;
  assert(a::issue_write(&cold_banks,w,1,&wt)==a::kStatusOk);
  assert(wt.valid && wt.useful_bytes==0 && wt.fire_cycle==1 && wt.due_cycle==2);
  assert(a::note_address_read(&cold_banks,4,1)==a::kStatusBankConflict);
  assert(a::complete_write(&cold_banks,wt)!=a::kStatusOk); // no early ACK
  assert(a::step(&cold_banks,2)==a::kStatusOk);
  assert(a::complete_write(&cold_banks,wt)==a::kStatusOk);
  assert(a::complete_write(&cold_banks,wt)!=a::kStatusOk); // no duplicate ACK
  assert(cold_banks.counters.write_grants==1 && cold_banks.counters.write_acks==1 &&
         cold_banks.counters.write_useful_bytes==0);
  w.operation_seq=2;w.field_masks[p::kGroupRay]=0x8000;
  assert(a::issue_write(&cold_banks,w,2,&wt)==a::kStatusInvalidArgument);
  puts("control_prepare: bank conflict, stable backpressure, return/reuse, cold packing and mirror poison PASS");
}
