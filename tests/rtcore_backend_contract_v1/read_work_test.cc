#include "rtcore_backend_v1_read_work.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace rtcore::backend_v1;
struct payload {unsigned value=0;};
using frontend=read_frontend<payload,128,256,256>;
using offer=frontend::offer;
template<unsigned Window> void fifo_window_test() {
  read_work_frontend<offer,8,ReadSourceCount,Window> w;
  std::vector<offer> live;
  for(unsigned i=0;i<9;++i) {
    offer o;o.eligible=true;o.destination={ReadNode,i,0};o.descriptor.value=i;live.push_back(o);
  }
  for(unsigned c=1;c<=11;++c)w.begin_cycle(c,live.data(),live.size());
  assert(w.queued()==8 && w.accepted==8 && w.nominated==9);
  unsigned expected=0;
  for(unsigned c=11;c<30 && !live.empty();++c) {
    if(c!=11)w.begin_cycle(c,live.data(),live.size());
    unsigned n=0;
    while(const auto *o=w.peek()) {
      assert(o->descriptor.value==expected++);++n;
      live.erase(live.begin());w.consume();
    }
    assert(n<=Window);
    if(c==11)assert(n==Window && w.accepted==8 && w.queued()==8-Window);
  }
  assert(expected==9 && !w.active() && w.accepted==w.released);
}
static void physical_order_test() {
  read_work_frontend<offer> w(true);
  std::vector<offer> live;
  for(unsigned i=0;i<8;++i) {
    offer o;o.eligible=true;o.destination={ReadNode,255-i,0};
    o.physical_slot=i;o.descriptor.value=i;live.push_back(o);
  }
  unsigned expected=0;
  for(unsigned c=1;c<40 && (!live.empty() || w.active());++c) {
    w.begin_cycle(c,live.data(),live.size());
    if(c<12)continue; // Hold nominations and fill the work FIFO.
    while(const auto *o=w.peek()) {
      assert(o->physical_slot==expected && o->destination.holder==255-expected);
      ++expected;live.erase(live.begin());w.consume();
    }
  }
  assert(expected==8 && !w.active() && live.empty());
}
// Saturated sources: central ingress is one work/cycle while a four-sector
// work still fills the four-sector expansion beat after the two boundaries.
static void single_admission_test(unsigned parts) {
  read_work_frontend<offer> w;
  std::vector<offer> live;
  constexpr unsigned works=56;
  for(unsigned i=0;i<works;++i)for(unsigned p=0;p<parts;++p) {
    offer o;o.eligible=true;o.destination={i%ReadSourceCount,i,p};
    o.descriptor.value=i*4+p;live.push_back(o);
  }
  unsigned taken=0,full=0;
  for(unsigned c=1;c<100 && (!live.empty() || w.active());++c) {
    const auto previous=w.accepted;
    w.begin_cycle(c,live.data(),live.size());
    assert(w.accepted-previous<=1);
    if(c>=2 && c<=works+1)assert(w.accepted-previous==1);
    unsigned beat=0;
    while(const auto *o=w.peek()) {
      const auto value=o->descriptor.value;
      const auto it=std::find_if(live.begin(),live.end(),[&](const offer &v){return v.descriptor.value==value;});
      assert(it!=live.end());live.erase(it);w.consume();++beat;++taken;
    }
    assert(beat<=4);
    if(c>=3 && c<=works+2)assert(beat==parts);
    full+=beat==4;
  }
  assert(taken==works*parts && !w.active() && live.empty());
  if(parts==4)assert(full==works);
}
int main(){
  single_admission_test(1);single_admission_test(4);
  physical_order_test();
  fifo_window_test<2>();fifo_window_test<3>();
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
