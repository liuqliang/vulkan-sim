#include "rtcore_memory_functional_write.h"
#include "shared_l1_bank_frontend.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
struct backing {
  std::array<unsigned char, 128> bytes = {};
  unsigned writes = 0;
  void read_simulator_backing(uint64_t a, size_t n, void *out) {
    assert(a+n<=bytes.size()); std::memcpy(out, bytes.data()+a, n);
  }
  void write_simulator_backing(uint64_t a, size_t n, const void *in) {
    assert(a+n<=bytes.size()); std::memcpy(bytes.data()+a, in, n); ++writes;
  }
};
using rtcore::memory_functional::write_phase;
struct write {
  uint64_t address; uint32_t mask;
  std::array<unsigned char,32> data;
  bool bound = false;
};
static void accept(backing &b, write &w) {
  assert(write_phase(&b,w.address,w.mask,w.data.data(),true,true,w.bound));
  w.bound=true;
}
static void ack(backing &b, const write &w) {
  const auto before=b.bytes; const auto writes=b.writes;
  assert(write_phase(&b,w.address,w.mask,w.data.data(),true,false,w.bound));
  assert(b.bytes==before && b.writes==writes);
}
static void queued_rejection() {
  backing memory; shared_l1_bank_frontend pool; pool.configure(4,1);
  write first={},second={}; first.mask=second.mask=1;
  first.data.fill(11);second.data.fill(22);
  unsigned attempts=0; bool independent=false;
  std::vector<unsigned char> values;
  pool.enqueue(0,0,true,[&](uint64_t) {
    if(++attempts<3) {assert(memory.writes==0);return false;}
    accept(memory,first);return true;
  });
  pool.enqueue(0,0,false,[&](uint64_t) {values.push_back(memory.bytes[0]);return true;});
  pool.enqueue(0,0,true,[&](uint64_t) {accept(memory,second);return true;});
  pool.enqueue(0,0,false,[&](uint64_t) {values.push_back(memory.bytes[0]);return true;});
  pool.enqueue(1,0,false,[&](uint64_t) {independent=true;return true;});
  // Merely entering the pool cannot change the functional data.
  assert(memory.writes==0);
  for(unsigned cycle=0;pool.pending();++cycle) {assert(cycle<30);pool.cycle(cycle);}
  assert(independent && attempts==3 && values.size()==2);
  assert(values[0]==11 && values[1]==22);
  ack(memory,second);ack(memory,first);
  assert(memory.bytes[0]==22 && memory.writes==2);
}
int main() {
  queued_rejection();
  backing b; write w1={},w2={}; w1.mask=1; w2.mask=0x80000001u;
  w1.data.fill(1); w2.data.fill(2);
  assert(!write_phase(&b,0,1,w1.data.data(),true,false,false)); // no bind, no ACK
  assert(b.writes==0);
  const auto r0=b.bytes; // miss read captured before either write
  accept(b,w1); const auto r1=b.bytes;
  accept(b,w2); const auto r2=b.bytes;
  ack(b,w2); ack(b,w1); // late W1 must never overwrite W2
  assert(r0[0]==0 && r1[0]==1 && r2[0]==2 && b.bytes[0]==2);
  assert(r1[31]==0 && r2[31]==2 && r2[1]==0); // partial mask/preservation
  assert(!write_phase(&b,0,1,w1.data.data(),true,true,true));
  assert(!write_phase(&b,1,1,w1.data.data(),true,true,false));
  assert(!write_phase(&b,0,0,w1.data.data(),true,true,false));
  assert(b.writes==2);
  // Gate-off behavior: only completion changes the backing.
  backing legacy;
  assert(!write_phase(&legacy,0,1,w1.data.data(),false,true,false));
  assert(legacy.bytes[0]==0);
  assert(write_phase(&legacy,0,1,w1.data.data(),false,false,false));
  assert(legacy.bytes[0]==1);
  for(unsigned seed=0;seed<100;++seed) {
    std::mt19937 rng(seed); backing memory;
    std::array<unsigned char,128> reference={};
    std::vector<write> pending;
    std::vector<std::array<unsigned char,128>> reads,expected;
    for(unsigned i=0;i<1000;++i) {
      if(rng()%3) {
        write w={}; w.address=(rng()%4)*32; w.mask=rng()|1u;
        for(auto &v:w.data) v=static_cast<unsigned char>(rng());
        accept(memory,w);
        for(unsigned j=0;j<32;++j) if(w.mask&(uint32_t{1}<<j)) reference[w.address+j]=w.data[j];
        pending.push_back(w);
      } else {
        reads.push_back(memory.bytes); expected.push_back(reference);
      }
      if(!pending.empty() && rng()%2) {
        unsigned which=rng()%pending.size();ack(memory,pending[which]);
        pending.erase(pending.begin()+which);
      }
      assert(memory.bytes==reference);
    }
    for(const auto &w:pending) ack(memory,w);
    assert(reads==expected); // responses/fills use immutable read snapshots
  }
  std::puts("PASS: actual bank-pool retry/FIFO with refused admission; W1-R1-W2-R2, pre-write read snapshot, reversed ACKs, masks, invalid/duplicate binding, gate-off completion, 100 random histories");
}
