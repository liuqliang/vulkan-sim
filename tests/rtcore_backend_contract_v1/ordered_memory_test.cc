// Independent read ledger plus one write buffer: no cross-direction FIFO.
#include "rtcore_backend_v1_reads.h"
#include "rtcore_memory_write_buffer.h"
#include <cassert>
#include <deque>
#include <random>
#include <iostream>
using namespace rtcore::backend_v1;
using table=read_frontend<uint64_t,128,256>;
int main(){
 for(unsigned seed=0;seed<40;++seed){
  table f(128,true);rtcore::memory_write_buffer<uint64_t,1> writes(1,1);
  struct row {bool live=false,issued=false;uint64_t value=0,cycle=0,release=0;};
  std::array<row,128> ref{};std::deque<unsigned> fifo;std::mt19937 rng(seed);
  uint64_t next=1;unsigned full_write=0,partial=0,priority=0,read_count=0,write_count=0;
  for(uint64_t c=1;c<2600;++c){
   assert(f.begin_cycle(c)==protocol_status::ok);
   auto free=[&](){for(unsigned t=0;t<128;++t)if(!ref[t].live && ref[t].release<c)return int(t);return -1;};
   if(c<2000 && c>=33 && writes.can_capture(c)){
    uint64_t packets[4]={next++,next++,next++,next++};unsigned n=1+rng()%4;
    assert(writes.capture(packets,n,c));write_count+=n;
    full_write+=f.active()==128;
    assert(!writes.can_capture(c));
   }
   const bool direction=writes.peek(c)!=nullptr;
   priority+=direction && !fifo.empty();
   for(unsigned p=0;p<4;++p){
    if(c>=34 && c<2000 && rng()%3==0)continue;
    if(direction){
     uint64_t value=0;if(!writes.export_sector(c,&value))continue;
     assert(writes.accept_sector(value,c,[](uint64_t a,uint64_t b){return a==b;}));
     partial+=writes.live()!=0;
     assert(!writes.can_capture(c));
    }else{
     const int expected=fifo.empty() || ref[fifo.front()].cycle>=c ? -1:int(fifo.front());
     assert(f.ordered_head(c)==expected);
     if(expected<0)continue;
     assert(f.lookup(expected)->descriptor==ref[expected].value);
     assert(f.mark_exported(expected,c)==protocol_status::ok);ref[expected].issued=true;fifo.pop_front();
    }
   }
   if(c<=33 || (c>=100 && c<2000))for(unsigned k=0,n=c<=33?4:rng()%5;k<n;++k){
    int t=free();if(t<0 || (!fifo.empty() && ref[fifo.front()].cycle<c))break;
    table::offer o;o.eligible=true;o.ready_cycle=c;o.descriptor=next++;o.destination={0,unsigned(t),0};unsigned got=128;
    assert(f.accept_next(&o,1,[](unsigned,uint64_t,read_destination){return true;},&got)==protocol_status::ok && got==unsigned(t));
    ref[t]={true,false,o.descriptor,c,0};fifo.push_back(t);++read_count;
   }
   for(unsigned k=0;k<(c<2000?4:128);++k){
    unsigned t=c<2000?rng()%128:k;if(c<100 || !ref[t].live || !ref[t].issued)continue;
    const bool land=c>=2000 || rng()%3;
    assert(f.complete(t,c,[=](read_destination,uint64_t){return land;})==(land?protocol_status::ok:protocol_status::not_ready));
    if(land){ref[t].live=false;ref[t].release=c;}
   }
   unsigned live=0;for(const auto&r:ref)live+=r.live;
   assert(f.active()==live && f.total_active()==live && f.queued()==fifo.size() && fifo.size()<=4);
  }
  assert(f.active()==0 && fifo.empty() && writes.live()==0);
  assert(writes.accepts==write_count && writes.captures==writes.releases);
  assert(full_write && priority && partial && read_count>128);
 }
 std::cout<<"single write + one-beat read stage PASS 40 seeds, 103960 cycles; full read table independent write, partial capture, OOO landing, next-cycle reuse\n";
}
