#include "caller_save_ideal_service.h"
#include <cstdio>
int main() {
  caller_save_ideal::slot<unsigned> q;
  assert(!q.full() && !q.ready(0));
  assert(q.accept(17,5) && q.full() && !q.ready(5));
  assert(!q.accept(99,5) && q.peek()==17);
  // A ready result must remain stable under arbitrary consumer backpressure.
  for(unsigned t=6;t<20;++t)assert(q.ready(t) && q.peek()==17 && !q.accept(99,t));
  assert(q.pop(20)==17 && !q.full());
  unsigned accepted=0,completed=0,random=91;uint64_t due=0;
  for(uint64_t t=21;t<10000;++t) {
    random=random*1664525u+1013904223u;
    if(q.ready(t) && (random&3)) {assert(t>=due);assert(q.pop(t)==completed++);}
    if((random&7) && !q.full()) {assert(q.accept(accepted++,t));due=t+1;assert(!q.ready(t));}
    assert(accepted-completed==unsigned(q.full()));
  }
  if(q.full())assert(q.pop(10001)==completed++);
  assert(completed==accepted);
  puts("PASS caller-save ideal slot: next-cycle response, bounded capacity, stable backpressure, ordered unique completion");
}
