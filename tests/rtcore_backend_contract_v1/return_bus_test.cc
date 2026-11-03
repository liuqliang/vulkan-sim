#include "../../src/cuda-sim/rtcore_backend_v1_return_bus.h"
#include "../../src/cuda-sim/rtcore_backend_v1_reads.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace rtcore::backend_v1;
struct route {unsigned tag,id;};
int main(){
 unsigned total=0,full_beats=0;
 for(unsigned seed=0;seed<16;++seed){
  std::mt19937 rng(seed);read_frontend<unsigned,128,256,256> reads(128,true,true);return_bus<route> bus;
  bool captured[128]={};unsigned id=0;uint64_t cycle=0;
  for(unsigned step=0;step<32;++step){
   assert(reads.begin_cycle(++cycle)==protocol_status::ok);
   while(reads.ordered_head(cycle)>=0)assert(reads.mark_exported(reads.ordered_head(cycle),cycle)==protocol_status::ok);
   for(unsigned p=0;p<4;++p){read_frontend<unsigned,128,256,256>::offer offer;
    offer.eligible=true;offer.descriptor=id;offer.destination={ReadNode,id,0};unsigned tag=999;
    assert(reads.accept_next(&offer,1,[](unsigned,unsigned,read_destination){return true;},&tag)==protocol_status::ok);++id;
   }
  }
  assert(reads.active()==128);
  while(reads.queued()){++cycle;for(unsigned p=0;p<4;++p){int t=reads.ordered_head(cycle);if(t<0)break;assert(reads.mark_exported(t,cycle)==protocol_status::ok);}}
  std::array<uint8_t,32> original[128];unsigned landed=0;
  while(reads.active() || bus.active()){
   assert(reads.begin_cycle(++cycle)==protocol_status::ok);
   unsigned old_active=reads.active();
   auto land=[&](const route &r,const uint8_t *bytes,uint64_t at){
    assert(at==cycle);for(unsigned b=0;b<32;++b)assert(bytes[b]==original[r.tag][b]);
    assert(reads.lookup(r.tag) && reads.lookup(r.tag)->descriptor==r.id);
    assert(reads.complete(r.tag,at,[](read_destination,unsigned){return true;})==protocol_status::ok);++landed;
   };
   unsigned drained=bus.advance(cycle,land);assert(reads.active()+drained==old_active);
   std::vector<unsigned> candidates;for(unsigned t=0;t<128;++t)if(reads.lookup(t)&&!captured[t])candidates.push_back(t);
   unsigned take=seed%2?std::min(unsigned(candidates.size()),unsigned(rng()%5)):std::min(unsigned(candidates.size()),4u);
   for(unsigned p=0;p<take;++p){unsigned index=rng()%candidates.size(),tag=candidates[index];candidates.erase(candidates.begin()+index);
    for(auto &b:original[tag])b=uint8_t(rng());
    auto bytes=original[tag];
    assert(bus.capture({tag,reads.lookup(tag)->descriptor},bytes.data(),32,cycle));captured[tag]=true;
    bytes.fill(0);assert(reads.lookup(tag));++total;
   }
   if(take==4){++full_beats;uint8_t bytes[32]={};assert(!bus.capture({0,0},bytes,32,cycle));}
   assert(bus.advance(cycle,land)==0); // no same-cycle payload or tag release
   assert(bus.active()==take);
   assert(cycle<500);
  }
  assert(landed==128 && reads.total_active()==0);
 }
 printf("RETURN_BUS_PASS seeds=16 sectors=%u full_beats=%u\n",total,full_beats);
}
