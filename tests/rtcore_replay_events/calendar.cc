#include "rtcore_replay_events.h"
#include <cassert>
#include <random>
using namespace rtcore::replay_events;
int main() {
  slot_set<256> slots = {};
  slots.set(0); slots.set(63); slots.set(64); slots.set(255);
  assert(slots.next(0)==0 && slots.next(1)==63 && slots.next(64)==64);
  assert(slots.next(65)==255 && slots.next(256)==256);
  slots.clear(63); assert(slots.next(1)==64);
  slots.clear(0); slots.clear(64); slots.clear(255); assert(slots.next(0)==256);
  due_calendar q = {};
  std::mt19937 rng(420);
  uint64_t valid=0, reference_due[64]={}, cycle=0;
  for (unsigned n=0;n<200000;++n) {
    unsigned slot=rng()%64, action=rng()%4;
    uint64_t bit=uint64_t{1}<<slot;
    if (action==0 && !(valid&bit)) {
      reference_due[slot]=cycle+(rng()%100);
      q.insert(slot,reference_due[slot]); valid|=bit;
    } else if(action==1 && (valid&bit)) {
      q.erase(slot); valid&=~bit;
    } else if(action==2) cycle+=rng()%3;
    uint64_t expected=0;
    for(unsigned i=0;i<64;++i)
      if((valid&(uint64_t{1}<<i)) && reference_due[i]<=cycle) expected|=uint64_t{1}<<i;
    assert(q.live==valid && q.advance(cycle)==expected);
    // Speculative copies cannot publish events back to the authoritative state.
    due_calendar staged=q;
    if(valid) staged.erase(__builtin_ctzll(valid));
    assert(q.live==valid);
  }
  while(valid) {unsigned s=__builtin_ctzll(valid);q.erase(s);valid&=valid-1;}
  assert(q.live==0 && q.ready==0 && q.count==0);
  for(unsigned i=0;i<64;++i)q.insert(i,cycle+1);
  assert(q.advance(cycle)==0);
  assert(q.advance(cycle+1)==~uint64_t{0});
  for(unsigned i=0;i<64;++i)q.erase(i);
}
