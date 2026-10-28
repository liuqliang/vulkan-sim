#include "rtcore_backend_v1_read_work.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace rtcore::backend_v1;
struct payload {unsigned value=0;};
using frontend=read_frontend<payload,128,256,256>;
using offer=frontend::offer;
int main(){
  unsigned total=0;
  for(unsigned seed=0;seed<40;++seed){
    std::mt19937 rng(seed);read_work_frontend<offer> w;
    std::vector<offer> queued;std::array<bool,1024> seen{};unsigned next=0,taken=0;
    for(unsigned c=1;c<3000;++c){
      // At most one live operation per holder; delayed input creation has
      // atomic complete-work publication, just like production collectors.
      if(c<1800 && next<1000 && rng()%3==0){
        const unsigned source=rng()%7,holder=rng()%64;
        bool held=false;for(const auto&o:queued)held|=o.destination.source==source && o.destination.holder==holder;
        if(!held){unsigned parts=1+rng()%4;for(unsigned p=0;p<parts;++p){offer o;o.eligible=true;o.ready_cycle=c;o.destination={source,holder,p};o.descriptor.value=next++;queued.push_back(o);}}
      }
      w.begin_cycle(c,queued.data(),queued.size());
      // Long blocked periods fill work rows and nominations. Partial split
      // rejection is independent of admission and response data storage.
      unsigned grants=(c<80 || (c>=400 && c<600))?0:rng()%5;
      for(unsigned p=0;p<grants;++p){
        const auto*o=w.peek();if(!o)break;
        auto value=o->descriptor.value;assert(!seen[value]);seen[value]=true;++taken;
        auto it=std::find_if(queued.begin(),queued.end(),[&](const offer&q){return q.descriptor.value==value;});assert(it!=queued.end());queued.erase(it);w.consume();
      }
      if(c>=1800 && queued.empty() && !w.active())break;
    }
    assert(queued.empty() && !w.active());assert(next==taken);assert(w.nominated==w.accepted && w.accepted==w.released && w.sectors==taken);total+=taken;
  }
  read_work_frontend<offer> w;offer o;o.eligible=true;o.destination={ReadNode,3,0};
  w.begin_cycle(1,&o,1);assert(!w.peek());
  w.begin_cycle(2,&o,1);assert(!w.peek());
  w.begin_cycle(3,&o,1);assert(w.peek());w.consume();
  w.begin_cycle(4,nullptr,0);assert(!w.active());
  printf("READ_WORK_PASS seeds=40 sectors=%u registered_boundaries=2\n",total);
}
