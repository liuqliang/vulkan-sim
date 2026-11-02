#include "rtcore_memory_write_buffer.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <random>
struct request { unsigned id=0, sector=0; uint64_t payload[4]{}; };
static unsigned position(const request &r) { return r.sector; }
static bool equal(const request &a,const request &b) {
  return a.id==b.id && a.sector==b.sector &&
    std::equal(a.payload,a.payload+4,b.payload);
}
int main() {
  rtcore::memory_write_buffer<request> b(1,1);
  std::mt19937 rng(9471);uint64_t cycle=0;unsigned blocks=0,sectors=0;
  for(unsigned repeat=0;repeat<20;++repeat)
    for(unsigned mask=1;mask<16;++mask)for(unsigned grant=0;grant<16;++grant) {
      request in[4]{},out[4]{};unsigned count=0;
      for(unsigned p=0;p<4;++p)if(mask>>p&1) {
        auto &r=in[count++];r.id=blocks*4+p;r.sector=p;
        for(auto &v:r.payload)v=(uint64_t(rng())<<32)|rng();
      }
      std::shuffle(in,in+count,rng);
      assert(b.can_capture(cycle) && b.capture(in,count,cycle));
      assert(!b.export_block(cycle,out,position,15)); // capture is registered
      ++cycle;
      bool ready=(grant&mask)==mask;
      auto before=b.exports;
      unsigned offered=b.export_block(cycle,out,position,grant);
      assert(offered==(ready?mask:0));
      if(!ready) {
        assert(b.pending()==count && b.live()==1 && b.exports==before);
        assert(!b.can_capture(cycle));
        ++cycle;offered=b.export_block(cycle,out,position,15);
        assert(offered==mask);
      }
      for(unsigned i=0;i<count;++i)assert(equal(out[in[i].sector],in[i]));
      assert(b.live()==1 && b.pending()==0 && !b.can_capture(cycle));
      assert(!b.accept_block(out,mask^1,cycle,position,equal));
      assert(b.live()==1); // wrong/partial receipt cannot mutate ownership
      assert(b.accept_block(out,mask,cycle,position,equal));
      assert(!b.accept_block(out,mask,cycle,position,equal));
      assert(b.live()==0 && !b.can_capture(cycle));
      ++cycle;assert(b.can_capture(cycle));++blocks;sectors+=count;
    }
  assert(b.captures==blocks && b.releases==blocks && b.exports==sectors && b.accepts==sectors && !b.retries);
  printf("WRITE_BLOCK_PASS blocks=%u sectors=%u masks=15 grants=16 repetitions=20 cycles=%llu\n",blocks,sectors,(unsigned long long)cycle);
}
