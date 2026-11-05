#include "timed_memory_effect.h"
#include <cstdio>
#include <cstring>
int main() {
  // A 16-byte vector straddles two sectors; cache accepts them out of order.
  unsigned char memory[96]{}; unsigned transfers=0, completions=0;
  auto load=std::make_shared<timed_memory_effect>();
  load->address=28;load->size=16;
  load->transfer=[&](uint64_t a,unsigned n,unsigned char *p){++transfers;memcpy(p,memory+a,n);};
  load->complete=[&](const unsigned char *p){++completions;for(unsigned i=0;i<16;++i) assert(p[i]==i+1);};
  // The value is created after issue, before its cache transaction.
  for(unsigned i=0;i<16;++i)memory[28+i]=i+1;
  auto copied=load;
  copied->accept(32,32); assert(!load->finished && completions==0);
  memory[40]=200; // accepted bytes must be a snapshot, never sampled twice.
  copied->accept(32,32);assert(transfers==1);
  load->accept(0,32);assert(load->finished && transfers==2 && completions==1);
  load->accept(0,64);assert(transfers==2 && completions==1);
  // Store operands survive source changes and affect only requested bytes.
  timed_memory_effect store; store.address=30;store.size=8;
  for(unsigned i=0;i<8;++i)store.bytes[i]=90+i;
  unsigned writes=0;
  store.transfer=[&](uint64_t a,unsigned n,unsigned char *p){++writes;memcpy(memory+a,p,n);};
  store.accept(32,32);assert(memory[30]==3 && memory[32]==92);
  store.accept(0,32);assert(store.finished && writes==2);
  for(unsigned i=0;i<8;++i)assert(memory[30+i]==90+i);
  store.accept(0,64);assert(writes==2);
  // Disjoint lane requests have no effect, even if in the same warp.
  timed_memory_effect other;other.address=80;other.size=4;other.transfer=[](uint64_t,unsigned,unsigned char*){assert(false);};
  other.accept(0,64);assert(!other.finished);
  puts("timed memory byte snapshots: PASS");
}
