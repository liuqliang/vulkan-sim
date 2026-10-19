#include "rtcore_backend_v1_events.h"
#include <cassert>
#include <cstdio>
#include <random>
int main() {
  using namespace rtcore;
  backend_v1::events::index index;
  bool live[64]={};uint64_t due[64]={};
  std::mt19937 rng(31020);unsigned added=0,removed=0;
  for(uint64_t cycle=0;cycle<20000;++cycle) {
    // Same-edge free/reallocate and out-of-order maturity exercise stale handles.
    for(unsigned n=0;n<4;++n) {
      const unsigned slot=rng()%64;
      if(live[slot] && rng()%3==0) {index.erase(slot);live[slot]=false;++removed;}
      if(!live[slot]) {live[slot]=true;due[slot]=cycle+rng()%128;index.insert(slot,due[slot]);++added;}
    }
    uint64_t reference=0;
    for(unsigned s=0;s<64;++s)if(live[s] && due[s]<=cycle)reference|=uint64_t{1}<<s;
    uint64_t mask=index.select(cycle,64,[&](unsigned s){return live[s] && due[s]<=cycle;});
    if(backend_v1::events::mode()==replay_events::on)assert(mask==reference);
    // Refused results remain due, no notification is lost; retire some only.
    for(unsigned s=0;s<64;++s)if((reference&(uint64_t{1}<<s)) && rng()%4==0) {
      live[s]=false;index.erase(s);++removed;
    }
  }
  for(unsigned s=0;s<64;++s)if(live[s]) {index.erase(s);++removed;}
  assert(added==removed && !index.calendar.live && !index.calendar.ready && !index.calendar.count);
  std::printf("BACKEND_EVENTS_PASS cycles=20000 inserts=%u removals=%u avoided=%llu\n",added,removed,(unsigned long long)index.avoided);
}
