#include "rtcore_backend_v1_context_sram.h"
#include "rtcore_backend_v1_payload.h"
#include <cstdio>
#include <deque>
using namespace rtcore::backend_v1;
namespace a=rtcore::v05::private139_atomic_sram;
int main() {
  a::model_v1 banks{}; assert(a::initialize(&banks,4,1)==a::kStatusOk);
  context_sram context;
  context.start(0,0x10000,0);
  assert(!context.installed(0) && !context.install_offer(0));
  // SM B address is already in the input: installation may wait independently.
  const uint64_t forwarded_b=0x10000;
  for(unsigned cycle=1;cycle<8;++cycle) {
    assert(!context.can_start(cycle) && forwarded_b==0x10000);
    assert(!context.installed(0));
  }
  assert(context.install_offer(8));context.capture();
  assert(a::note_context_access(&banks,0,9,true)==a::kStatusOk);
  context.install(0,0x10000,9);
  assert(context.installed(0) && !context.can_start(9) && context.can_start(10));
  assert(context.count.queries==0 && banks.counters.context_reads==0);
  uint64_t result=0;
  assert(!context.lookup(0,7,0,11,11,&result));
  assert(!context.lookup(1,0,0,11,11,&result));
  assert(!context.step_reads(banks,11));
  assert(a::note_context_access(&banks,0,12,true)==a::kStatusOk);
  assert(!context.step_reads(banks,12)); // same bank, writes win
  assert(context.count.read_conflicts==1);
  assert(context.step_reads(banks,13)); // Instance source, physical slot 7
  assert(!context.lookup(0,7,0,11,14,&result));
  assert(context.step_reads(banks,14)); // Complex source next, one logical port
  assert(context.step_reads(banks,15));
  assert(context.lookup(0,7,0,11,15,&result) && result==0x10000);
  context.consume(0,7,0,11);
  assert(context.step_reads(banks,16));
  assert(context.lookup(1,0,0,11,16,&result) && result==0x10000);
  context.consume(1,0,0,11);
  const auto reads=banks.counters.context_reads;
  assert(context.piggyback(0)==0x10000 && reads==banks.counters.context_reads);
  context.retire(0); assert(!context.installed(0) && !context.pending_reads());
  // All twelve address landing positions, randomized bank contention. No
  // second logical grant even if service is invoked twice in a simulator cycle.
  unsigned random=71;
  for (unsigned trial=0; trial<32; ++trial) {
    context_sram m;
    a::model_v1 b{};assert(a::initialize(&b,4,1)==a::kStatusOk);
    for (unsigned row=0;row<12;++row) {
      const unsigned t=row*3;
      m.start(row,0x20000+row*512,t);m.capture();
      assert(a::note_context_access(&b,row,t+1,true)==a::kStatusOk);
      m.install(row,0x20000+row*512,t+1);
    }
    for(unsigned slot=0;slot<12;++slot)
      assert(!m.lookup(slot>=8,slot>=8?slot-8:slot,slot,77,77,&result));
    unsigned done=0;
    for(unsigned cycle=78; cycle<300 && done!=4095;++cycle) {
      random=random*1664525u+1013904223u;
      if(random&1) assert(a::note_context_access(&b,(random>>4)%4,cycle,true)==a::kStatusOk);
      const auto before=m.count.read_grants;
      m.step_reads(b,cycle);m.step_reads(b,cycle);
      assert(m.count.read_grants-before<=1);
      for(unsigned slot=0;slot<12;++slot)if(!(done & (1u<<slot)) &&
          m.lookup(slot>=8,slot>=8?slot-8:slot,slot,77,cycle,&result)) {
        assert(result==0x20000+slot*512);
        m.consume(slot>=8,slot>=8?slot-8:slot,slot,77);
        done|=1u<<slot;
      }
    }
    assert(done==4095 && m.count.read_grants==12 && !m.pending_reads());
  }
  // Configuration regression: scale2 has 16 Instance inputs, not eight.
  // The maximum envelopes of both source arrays must not alias one another.
  for (unsigned instance_capacity : {8u,16u,32u}) {
    context_sram m; a::model_v1 b{};
    assert(a::initialize(&b,4,1)==a::kStatusOk);
    m.configure_source(0,instance_capacity);m.configure_source(1,32);
    const unsigned total=instance_capacity+32;
    for(unsigned row=0;row<total;++row) {
      m.start(row,0x40000+row*512,row*3);m.capture();
      assert(a::note_context_access(&b,row,row*3+1,true)==a::kStatusOk);
      m.install(row,0x40000+row*512,row*3+1);
    }
    for(unsigned row=0;row<total;++row)
      assert(!m.lookup(row>=instance_capacity,row>=instance_capacity?row-instance_capacity:row,
                       row,201,201,&result));
    unsigned done=0;bool consumed[64]={};
    for(unsigned cycle=202;cycle<400 && done<total;++cycle) {
      m.step_reads(b,cycle);
      for(unsigned row=0;row<total;++row)if(!consumed[row] &&
          m.lookup(row>=instance_capacity,row>=instance_capacity?row-instance_capacity:row,
                   row,201,cycle,&result)) {
        assert(result==0x40000+row*512);
        m.consume(row>=instance_capacity,row>=instance_capacity?row-instance_capacity:row,row,201);
        consumed[row]=true;++done;
      }
    }
    assert(done==total && m.count.read_grants==total && !m.pending_reads());
    m.configure_source(0,instance_capacity); // repeated projection is idempotent
    for(unsigned row=0;row<total;++row)m.retire(row);
  }
  // Drain/capture at the same edge, delayed acknowledgements carry no data.
  payload_register<unsigned,unsigned,true> delta;
  std::deque<std::pair<unsigned,unsigned>> acks;
  unsigned writes=0,ack_count=0;
  for(unsigned cycle=100;cycle<400;++cycle) {
    if (auto *data=delta.data(cycle)) {
      assert(*data==*delta.route());
      acks.push_back({cycle+7,*data}); ++writes;
      assert(delta.release(cycle)==protocol_status::ok);
    }
    while(!acks.empty() && acks.front().first==cycle) {++ack_count;acks.pop_front();}
    if(cycle<356) {
      assert(delta.can_capture(cycle));
      assert(delta.capture(cycle,cycle,cycle)==protocol_status::ok);
      assert(!delta.data(cycle));
      assert(delta.capture(9,9,cycle)==protocol_status::backpressure);
    }
  }
  assert(writes==256 && ack_count==256 && delta.captures()==delta.releases());
  assert(context.count.starts==context.count.installs && context.count.installs==context.count.retires);
  assert(context.count.queries==context.count.read_grants && context.count.queries==context.count.consumes);
  puts("PASS: direct initialization, shared-bank address timing, client RR, leaf piggyback, 256 consecutive delta captures, independent delayed ACK");
}
