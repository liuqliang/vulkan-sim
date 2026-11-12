#include "rtcore_backend_v1_private_pipeline.h"
#include "rtcore_backend_v1_payload.h"
#include "rtcore_backend_v1_context_sram.h"
#include <cstdio>
using namespace rtcore::backend_v1;
namespace a=rtcore::v05::private139_atomic_sram;
namespace p=rtcore::v05::private_state_139;
namespace f=rtcore::v05::private139_field_contract;
struct delta {unsigned row=0; uint64_t value=0;};
int main() {
  for(unsigned latency=1;latency<=4;++latency) {
    assert(private_access_latency(latency,true)==latency+1);
    assert(private_access_latency(latency,false)==latency);
  }
  a::model_v1 banks{};assert(a::initialize(&banks,4,private_access_latency(1,true))==a::kStatusOk);
  payload_register<delta,unsigned,true> input,transport;
  uint64_t memory[256]={};a::write_tag_v1 tags[256]{};
  unsigned written=0,acked=0;
  for(unsigned cycle=0;cycle<260;++cycle) {
    assert(a::step(&banks,cycle)==a::kStatusOk);
    if(const auto *d=transport.data(cycle)) {
      assert(cycle==d->row+2 && memory[d->row]==0);
      memory[d->row]=d->value;++written;
      assert(transport.release(cycle)==protocol_status::ok);
    }
    for(auto &t:tags)if(t.valid && t.due_cycle<=cycle) {
      assert(memory[t.request_index]==0x10000+t.request_index);
      assert(a::complete_write(&banks,t)==a::kStatusOk);t.valid=0;++acked;
    }
    if(const auto *d=input.data(cycle)) {
      a::write_request_v1 w{};w.owner=d->row+1;w.private_epoch=w.commit_epoch=w.operation_seq=1;
      w.age=w.owner;w.request_index=d->row;w.field_masks[p::kGroupRay]=f::kRayAll;
      assert(a::issue_write(&banks,w,cycle,&tags[d->row])==a::kStatusOk);
      assert(tags[d->row].due_cycle==cycle+2);
      assert(a::complete_write(&banks,tags[d->row])==a::kStatusNotReady);
      assert(!a::bank_available(banks,d->row,cycle));
      assert(memory[d->row]==0); // launch cannot publish an SRAM write
      assert(transport.capture(*d,*input.route(),cycle)==protocol_status::ok);
      assert(input.release(cycle)==protocol_status::ok);
      assert(!transport.data(cycle));
    }
    if(cycle<256)assert(input.capture(delta{cycle,0x10000+cycle},cycle,cycle)==protocol_status::ok);
  }
  assert(written==256 && acked==256 && !input.live() && !transport.live());
  assert(input.captures()==transport.captures() && transport.captures()==transport.releases());
  // A separate Context query still pays its existing consumer register, in
  // addition to command + array stages. No second port or extra query is added.
  context_sram context;context.start(0,0x10000,300);context.capture();context.install(0,0x10000,302);
  uint64_t address=0;assert(!context.lookup(0,0,0,7,303,&address));
  assert(context.step_reads(banks,304));
  assert(!context.step_reads(banks,305));assert(!context.lookup(0,0,0,7,305,&address));
  assert(!context.step_reads(banks,306));assert(!context.lookup(0,0,0,7,306,&address));
  assert(context.step_reads(banks,307));assert(context.lookup(0,0,0,7,307,&address));
  assert(address==0x10000);context.consume(0,0,0,7);context.retire(0);
  assert(!context.pending_reads() && a::inflight_write_count(banks)==0);
  puts("PRIVATE_FF_PIPELINE_PASS continuous_writes=256 command_cycles=1 response_latency=2 context_landing=3");
}
