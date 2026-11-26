#include "gpgpu-sim/sm_global_memory_order.h"
#include "gpgpu-sim/shared_l1_bank_frontend.h"
#include "timed_memory_effect.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Delayed operands at the existing collectors, the real bank FIFO and real
// functional-effect carriers. No capacity or latency is added by the ledger.
static void run(unsigned seed) {
  std::mt19937 random(seed);
  sm_global_memory_order order;
  shared_l1_bank_frontend banks; banks.configure(4,3);
  struct inst {unsigned warp;uint64_t uid,due;bool store;bool sent=false;};
  std::vector<inst> slots;
  uint32_t memory[4]{},loaded[4]{};
  unsigned accepted=0,dispatched=0,cursor=0,blocked=0,independent=0;
  for(unsigned w=0;w<4;++w) {
    order.issue(w,2*w+1);order.issue(w,2*w+2);
    slots.push_back({w,2*w+1,10+random()%20,true,false});
    slots.push_back({w,2*w+2,0,false,false}); // younger load ready first
  }
  for(uint64_t cycle=0;cycle<200 && accepted<8;++cycle) {
    for(unsigned d=1;d<=8;++d) {
      const unsigned n=(cursor+d)%8;auto &i=slots[n];
      if(i.sent || cycle<i.due)continue;
      if(!order.eligible(i.warp,i.uid)){++blocked;continue;}
      if(dispatched<4 && i.warp!=0)++independent;
      order.dispatch(i.warp,i.uid);i.sent=true;++dispatched;cursor=n;
      auto effect=std::make_shared<timed_memory_effect>();
      effect->address=i.warp*32;effect->size=4;
      const unsigned warp=i.warp;const bool store=i.store;
      const uint32_t value=0x100+warp;
      if(store)memcpy(effect->bytes.data(),&value,4);
      effect->transfer=[&,warp,store](uint64_t,unsigned count,unsigned char *data){
        assert(count==4);
        if(store)memcpy(&memory[warp],data,4);else memcpy(data,&memory[warp],4);
      };
      if(!store)effect->complete=[&,warp](const unsigned char *data){memcpy(&loaded[warp],data,4);assert(loaded[warp]==0x100+warp);};
      banks.enqueue(warp,cycle,store,[&,effect](uint64_t now){
        if(now<80 && random()%3==0)return false;
        effect->accept(effect->address,32);++accepted;return true;
      });
      break;
    }
    assert(banks.cycle(cycle)<=4);
  }
  assert(blocked && independent && accepted==8 && dispatched==8 && order.empty() && !banks.pending());
  for(unsigned w=0;w<4;++w)assert(loaded[w]==memory[w] && loaded[w]==0x100+w);
}
int main(){for(unsigned seed=0;seed<100;++seed)run(seed);puts("SM Global order PASS: 100 delayed-operand/refused-bank histories, younger load held, other warps advance, final drain");}
