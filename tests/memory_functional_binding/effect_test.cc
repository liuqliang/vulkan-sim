#include "rtcore_memory_effect_probe.h"
#include "rtcore_memory_functional_write.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <random>
#include <vector>
struct backing {
  std::array<uint8_t,128> bytes{};
  unsigned writes=0;
  void read_simulator_backing(uint64_t a,size_t n,void *out) {
    assert(a+n<=bytes.size()); std::memcpy(out,bytes.data()+a,n);
  }
  void write_simulator_backing(uint64_t a,size_t n,const void *in) {
    assert(a+n<=bytes.size()); std::memcpy(bytes.data()+a,in,n); ++writes;
  }
};
int main() {
  using namespace rtcore::memory_effect;
  probe p; receipt r{};
  std::array<uint8_t,64> old{},payload{},after{},selected{};
  payload.fill(71); selected.fill(1); after=payload;
  assert(p.observe(r,old.data(),payload.data(),after.data(),selected.data(),64));
  auto counts=p.counts;
  after[32]=72;
  assert(!p.observe(r,old.data(),payload.data(),after.data(),selected.data(),64));
  selected[32]=0;
  assert(!p.observe(r,old.data(),payload.data(),after.data(),selected.data(),64));
  after[32]=0;
  assert(p.observe(r,old.data(),payload.data(),after.data(),selected.data(),64));
  selected[1]=2;
  assert(!p.observe(r,old.data(),payload.data(),after.data(),selected.data(),64));
  assert(!p.observe(r,nullptr,payload.data(),after.data(),selected.data(),64));
  assert(!p.observe(r,old.data(),payload.data(),after.data(),selected.data(),65));
  assert(!p.observe(r,old.data(),payload.data(),after.data(),selected.data(),0));
  selected.fill(0);after=old;
  assert(!p.observe(r,old.data(),payload.data(),after.data(),selected.data(),64));
  assert(p.counts[0].writes==counts[0].writes+1);
  std::mt19937 rng(60519);
  for (unsigned trial=0;trial<100;++trial) {
    backing memory; probe checker;
    std::vector<unsigned> ack_order;
    for (unsigned write=0;write<50;++write) {
      const unsigned sector=rng()%4;
      const uint32_t mask=rng()|1u;
      std::array<uint8_t,32> before{},data{},got{},mask_bytes{};
      memory.read_simulator_backing(sector*32,32,before.data());
      for (unsigned i=0;i<32;++i) {data[i]=rng();mask_bytes[i]=bool(mask&(1u<<i));}
      assert(rtcore::memory_functional::write_phase(&memory,sector*32,mask,data.data(),true,true,false));
      memory.read_simulator_backing(sector*32,32,got.data());
      r.source=trial%SourceCount; r.address=sector*32; r.cycle=write;
      assert(checker.observe(r,before.data(),data.data(),got.data(),mask_bytes.data(),32));
      ack_order.push_back(write);
    }
    const auto final=memory.bytes;
    std::shuffle(ack_order.begin(),ack_order.end(),rng);
    for (unsigned id:ack_order) {
      (void)id;
      assert(rtcore::memory_functional::write_phase(&memory,0,1,payload.data(),true,false,true));
      assert(memory.bytes==final && memory.writes==50);
    }
    assert(checker.counts[trial%SourceCount].writes==50);
  }
  std::puts("memory effects PASS: selected bytes, preservation, invalid/corrupt effects,100x50 masked writes and shuffled timing-only ACKs");
}
