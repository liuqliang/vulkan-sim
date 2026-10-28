#include "rtcore_memory_write_buffer.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <vector>
struct request { unsigned id; unsigned char payload[32]; };
static bool equal(const request &a, const request &b) { return a.id == b.id; }
static void randomized(unsigned seed) {
  std::mt19937 rng(seed);
  rtcore::memory_write_buffer<request> b;
  std::deque<request> expected;
  std::vector<request> in_receiver;
  unsigned next_id=0, remaining=0, accepted=0;
  uint64_t cycle=0;
  for (; cycle<2000 || remaining; ++cycle) {
    assert(cycle<10000);
    if (cycle<2000 && rng()%3==0) {
      request input[4]={};
      const unsigned n=1+rng()%4;
      for(unsigned i=0;i<n;++i) {
        input[i].id=next_id+i;
        std::memset(input[i].payload,(next_id+i)%251,32);
      }
      if(b.capture(input,n,cycle)) {
        for(unsigned i=0;i<n;++i) expected.push_back(input[i]);
        next_id+=n; remaining+=n;
        assert(!b.capture(input,n,cycle)); // one block/cycle
      }
    }
    const unsigned width=rng()%5;
    for(unsigned i=0;i<width;++i) {
      request out={};
      if(!b.export_sector(cycle,&out)) break;
      assert(!expected.empty());
      assert(out.id==expected.front().id);
      assert(std::memcmp(out.payload,expected.front().payload,32)==0);
      expected.pop_front(); in_receiver.push_back(out);
    }
    // Receiver accepts exported sectors independently, with random delay.
    if(!in_receiver.empty() && rng()%3==0) {
      const unsigned i=rng()%in_receiver.size();
      assert(b.accept_sector(in_receiver[i],cycle,equal));
      assert(!b.accept_sector(in_receiver[i],cycle,equal));
      in_receiver.erase(in_receiver.begin()+i);
      --remaining; ++accepted;
    }
    assert(b.live()<=16 && b.pending()==expected.size());
    assert(b.exports-b.accepts==in_receiver.size());
    assert(b.captures-b.releases==b.live());
  }
  assert(accepted==next_id && b.live()==0 && expected.empty());
}
int main() {
  rtcore::memory_write_buffer<request> b;
  request input[4] = {};
  for (unsigned i=0;i<4;++i) {input[i].id=i; std::memset(input[i].payload, i+1, 32);}
  assert(b.capture(input,4,0));
  assert(!b.peek(0));
  input[0].payload[0]=99;
  request out[4] = {};
  for(unsigned i=0;i<4;++i) {
    assert(b.export_sector(1,&out[i]));
    assert(out[i].payload[0]==i+1);
    assert(b.live()==1); // export alone does not transfer ownership
  }
  for(unsigned i=0;i<3;++i) {assert(b.accept_sector(out[i],1,equal)); assert(b.live()==1);}
  assert(!b.accept_sector(out[0],1,equal));
  assert(b.accept_sector(out[3],1,equal) && b.live()==0);
  assert(b.captures==1 && b.releases==1 && b.accepts==4);
  rtcore::memory_write_buffer<request> full;
  for(unsigned i=0;i<16;++i) { input[0].id=i; assert(full.capture(input,1,i)); }
  input[0].id=16;
  assert(!full.capture(input,1,16));
  assert(full.live()==16 && full.peak==16);
  assert(full.export_sector(16,&out[0]));
  assert(!full.capture(input,1,16)); // even an exported sector retains its slot
  assert(full.accept_sector(out[0],16,equal));
  assert(!full.capture(input,1,16)); // release cannot be reused in same cycle
  assert(full.capture(input,1,17));
  unsigned expected=1;
  for(uint64_t cycle=18;full.pending();++cycle) {
    assert(full.export_sector(cycle,&out[0]));
    assert(out[0].id==expected++);
    assert(full.accept_sector(out[0],cycle,equal));
  }
  assert(expected==17 && full.live()==0 && full.captures==full.releases);
  // Global and Shared use this same pool; the address-space tag belongs to
  // the copied descriptor. A refused Shared export retries in its original
  // block and does not allocate another slot or repeat already accepted data.
  rtcore::memory_write_buffer<request, 32> unified(1);
  for(unsigned i=0;i<4;++i) input[i].id=100+i;
  assert(unified.can_capture(0) && unified.capture(input,4,0));
  assert(!unified.can_capture(1));
  for(unsigned i=0;i<4;++i) assert(unified.export_sector(1,&out[i]));
  assert(unified.accept_sector(out[1],1,equal));
  assert(!unified.retry_sector(out[1],equal));
  assert(unified.retry_sector(out[0],equal));
  assert(!unified.retry_sector(out[0],equal));
  assert(unified.retry_sector(out[3],equal));
  assert(unified.accept_sector(out[2],1,equal));
  assert(unified.pending()==2 && unified.live()==1 && unified.captures==1);
  assert(unified.pending_if([](const request &r) {return r.id==103;})==1);
  request retry{};
  assert(unified.export_sector(2,&retry) && retry.id==100);
  assert(!unified.accept_sector(retry,1,equal)); // cannot accept before export
  assert(unified.accept_sector(retry,2,equal));
  assert(unified.export_sector(2,&retry) && retry.id==103);
  assert(unified.accept_sector(retry,2,equal));
  assert(unified.live()==0 && unified.exports==unified.accepts+unified.retries);
  assert(!unified.can_capture(2) && unified.can_capture(3));
  for(unsigned window : {2u,3u}) {
    rtcore::memory_write_buffer<request> limited(16,window);
    for(unsigned i=0;i<8;++i) {input[0].id=i;assert(limited.capture(input,1,i));}
    for(unsigned i=0;i<window;++i) {
      assert(limited.export_sector(8,&out[0]) && out[0].id==i);
      assert(limited.accept_sector(out[0],8,equal));
    }
    assert(!limited.peek(8) && !limited.export_sector(8,&out[0]));
    assert(limited.pending()==8-window); // slots outside the window stay pending
    assert(limited.export_sector(9,&out[0]) && out[0].id==window);
  }
  for(unsigned seed=0;seed<100;++seed) randomized(seed);
  std::puts("PASS: 100 randomized delayed-accept traces; full 16-slot backpressure, copied payload, partial capture retention, export/accept separation, next-cycle reuse, FIFO drain");
}
