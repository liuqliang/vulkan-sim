#include "rtcore_backend_v1_reads.h"
#include <cassert>
#include <deque>
#include <random>
#include <iostream>
using namespace rtcore::backend_v1;
using table=read_frontend<uint64_t,128,256>;
struct ref {bool live=false,write=false,issued=false;uint64_t id=0,admit=0,release=0;};
void capacity_test(){
 table f(128,true);
 for(unsigned c=1;c<=32;++c){
  assert(f.begin_cycle(c)==protocol_status::ok);
  for(unsigned p=0;p<4;++p){unsigned t=4*(c-1)+p,got=128;
   table::offer o;o.eligible=true;o.ready_cycle=c;o.descriptor=t;o.destination={0,t,0};
   assert(f.accept_next(&o,1,[](unsigned,uint64_t,read_destination){return true;},&got)==protocol_status::ok && got==t);
  }
 }
 assert(f.total_active()==128 && f.queued()==128);
 assert(f.begin_cycle(33)==protocol_status::ok && !f.can_accept_writes(1,33));
 for(unsigned t=0;t<4;++t){assert(f.mark_exported(t,33)==protocol_status::ok);assert(f.complete(t,33,[](read_destination,uint64_t){return true;})==protocol_status::ok);}
 assert(!f.can_accept_writes(4,33)); // no same-edge free/refill
 assert(f.begin_cycle(34)==protocol_status::ok && f.can_accept_writes(4,34));
 uint64_t packets[4]={1000,1001,1002,1003};
 assert(f.accept_writes(packets,4,15,34)==protocol_status::ok);
 assert(f.total_active()==128 && f.ordered_head(34)==4);
 table::offer o;o.eligible=true;o.destination={1,0,0};unsigned got=128;
 assert(f.accept_next(&o,1,[](unsigned,uint64_t,read_destination){return true;},&got)==protocol_status::backpressure);
 for(unsigned t=4;t<128;++t){assert(f.mark_exported(t,35)==protocol_status::ok);assert(f.complete(t,35,[](read_destination,uint64_t){return true;})==protocol_status::ok);}
 for(unsigned t=0;t<4;++t){assert(f.lookup_any(t)->descriptor==packets[t]);assert(f.mark_exported(t,35)==protocol_status::ok);assert(f.complete_write(t,35)==protocol_status::ok);}
 assert(f.total_active()==0 && f.queued()==0);
}
int main(){
 capacity_test();
 for(unsigned seed=0;seed<40;++seed){
  table f(128,true);std::array<ref,128> r{};std::deque<unsigned> fifo;std::mt19937 rng(seed);
  uint64_t id=1;unsigned reads=0,total=0,peak=0;
  for(uint64_t c=1;c<2600;++c){
   assert(f.begin_cycle(c)==protocol_status::ok);
   // Complete random reads out of order, occasionally refuse their landing.
   for(unsigned k=0;k<4;++k){unsigned t=rng()%128;
    if(r[t].live && !r[t].write && r[t].issued){
     const bool land=(rng()%4)!=0;
     assert(f.complete(t,c,[=](read_destination,uint64_t){return land;})==(land?protocol_status::ok:protocol_status::not_ready));
     if(land){r[t].live=false;r[t].release=c;--reads;--total;}
    }
   }
   auto free=[&](){for(unsigned t=0;t<128;++t)if(!r[t].live && r[t].release<c)return int(t);return -1;};
   if(c<1800){
    for(unsigned k=0,n=rng()%5;k<n;++k){
     int t=free();if(t<0)break;
     table::offer o;o.eligible=true;o.ready_cycle=c;o.descriptor=id++;o.destination={0,unsigned(t),0};unsigned got=128;
     assert(f.accept_next(&o,1,[](unsigned,uint64_t,read_destination){return true;},&got)==protocol_status::ok);
     assert(got==unsigned(t));r[t]={true,false,false,o.descriptor,c,0};fifo.push_back(t);++reads;++total;
    }
    unsigned count=1+rng()%4;uint64_t packet[4];for(unsigned k=0;k<count;++k)packet[k]=id++;
    unsigned space=0;for(const auto &x:r)space+=!x.live && x.release<c;
    assert(f.can_accept_writes(count,c)==(space>=count && f.granted()==0));
    if(space>=count && f.granted()==0 && (rng()%2)){
     assert(f.accept_writes(packet,count,rng()%16,c)==protocol_status::ok);
     for(unsigned k=0;k<count;++k){unsigned t=unsigned(free());r[t]={true,true,false,packet[k],c,0};fifo.push_back(t);++total;}
    }
   }
   bool direction=false,selected=false;
   for(unsigned p=0;p<4;++p){
    int expected=fifo.empty() || r[fifo.front()].admit>=c ? -1:int(fifo.front());
    assert(f.ordered_head(c)==expected);
    if(expected<0)break;
    auto &x=r[expected];assert(f.lookup_any(expected)->descriptor==x.id);
    if(selected && x.write!=direction)break;
    selected=true;direction=x.write;
    if(c<1800 && rng()%3==0)continue; // grant bubble keeps offer stable
    assert(f.mark_exported(expected,c)==protocol_status::ok);fifo.pop_front();x.issued=true;
    if(x.write){assert(f.complete_write(expected,c)==protocol_status::ok);x.live=false;x.release=c;--total;}
   }
   assert(f.active()==reads && f.total_active()==total && f.queued()==fifo.size());
   peak=std::max(peak,total);
   // During final drain complete all reads; response order differs from FIFO.
   if(c>=1800)for(int t=127;t>=0;--t)if(r[t].live&&!r[t].write&&r[t].issued){
    assert(f.complete(t,c,[](read_destination,uint64_t){return true;})==protocol_status::ok);
    r[t].live=false;r[t].release=c;--reads;--total;
   }
  }
  assert(total==0 && fifo.empty() && f.total_active()==0);
  assert(peak>0);
 }
 std::cout<<"ordered memory PASS 40 seeds, 103960 random cycles + directed capacity test, shared capacity128, FIFO, read OOO/landing refusal, write enqueue retirement, next-cycle reuse\n";
}
