#include "rtcore_backend_v1_boundary.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
using rtcore::backend_v1::boundary_work;
int main() {
  std::array<uint32_t,32> image; image.fill(0xffffffffu);
  rtcore::backend_v1::boundary_selection selection; selection.capture(image);
  const auto projected=selection.image();
  for (unsigned i=0;i<32;++i) {
    const uint32_t mask=i==13 ? 0xffffff00u : i==22 ? 255u :
      (i>=16 && i<=20) ? 0xffffffffu : 0;
    assert(projected[i]==mask);
  }
  image.fill(0); // producer data destroyed; downstream scalar fields persist
  assert(selection.image()==projected);
  boundary_work p; unsigned a = 99, b = 99; uint8_t data[160];
  for (unsigned i=0;i<160;++i) data[i]=uint8_t(i);
  assert(p.reserve(1,31,10,&a) && a==0);
  assert(!p.reserve(2,0,10,&b) && b==99);
  assert(p.reserve(2,0,11,&b) && b==1);
  assert(!p.available(12) && !p.reserve(3,0,12,&b));
  assert(!p.land(a,99,0,data,12));
  for (unsigned i : {4,0,3,1,2}) assert(p.land(a,1,i,data+i*32,12));
  assert(!p.land(a,1,2,data,12) && !p.ready(a,1,12));
  assert(p.publish(b,2,data,1,12));
  assert(!p.fragment(b,2,0,12));
  assert(p.capture(b,2,0,13));
  assert(!p.capture(b,2,0,13) && !p.available(13));
  assert(p.publish(a,1,data,15,13));
  assert(p.reserve(3,0,14,&b) && b==1);
  for (unsigned i : {3,0,2,1}) {
    const auto *f=p.fragment(a,1,i,14); assert(f && std::equal(f,f+32,data+i*32));
    assert(p.capture(a,1,i,14));
  }
  assert(!p.available(14) && p.available(15));
  assert(p.publish(b,3,data,0,14) && p.zero_write_releases==1);
  assert(p.live()==0 && p.reserves==p.releases && p.peak==2);
  assert(p.install_lane(15) && !p.install_lane(15));
  assert(p.handoff_warp(15) && !p.handoff_warp(15)); // independent stages
  assert(!p.install_lane(14) && p.install_lane(16));
  for (unsigned seed=0;seed<100;++seed) {
    std::mt19937 rng(seed); boundary_work q; uint64_t cycle=1;
    for (unsigned n=1;n<100;++n) {
      unsigned slot=9; const uint8_t required=uint8_t(rng()&31), output=uint8_t(rng()&15);
      assert(q.reserve(n,required,cycle,&slot));
      std::array<unsigned,5> order{{0,1,2,3,4}}; std::shuffle(order.begin(),order.end(),rng);
      for(auto f:order) if(required&(1u<<f)) assert(q.land(slot,n,f,data+32*f,++cycle));
      ++cycle; assert(q.publish(slot,n,data,output,cycle));
      std::array<unsigned,4> writes{{0,1,2,3}};std::shuffle(writes.begin(),writes.end(),rng);
      for(auto f:writes) if(output&(1u<<f)) {cycle+=1+rng()%8;assert(q.capture(slot,n,f,cycle));}
      assert(!q.slots[slot].live); ++cycle;
    }
    assert(q.live()==0 && q.reserves==q.releases && q.reserves==q.publishes);
  }
  puts("B work PASS: two160B in-place slots, input budget, shuffled landing/capture, stable bytes, next-cycle reuse, zero-write, separate lane/warp stages, 100 histories");
}
