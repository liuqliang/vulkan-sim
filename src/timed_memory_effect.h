#ifndef TIMED_MEMORY_EFFECT_H
#define TIMED_MEMORY_EFFECT_H
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
// Simulator functional state attached to an existing dynamic memory instruction.
// Copies in sector requests share byte completion; no new timing/hardware queue.
struct timed_memory_effect {
  uint64_t address;
  unsigned size;
  std::array<unsigned char,32> bytes{};
  std::array<bool,32> accepted{};
  std::function<void(uint64_t,unsigned,unsigned char*)> transfer;
  std::function<void(const unsigned char*)> complete;
  bool finished=false;
  void accept(uint64_t base,unsigned count) {
    assert(size && size<=bytes.size());
    const uint64_t begin=std::max(address,base), end=std::min(address+size,base+count);
    for (uint64_t pos=begin;pos<end;) {
      unsigned i=unsigned(pos-address);
      if (accepted[i]) {++pos;continue;}
      uint64_t next=pos+1;
      while(next<end && !accepted[next-address]) ++next;
      transfer(pos,unsigned(next-pos),bytes.data()+i);
      for (;pos<next;++pos) accepted[pos-address]=true;
    }
    if (!finished && std::all_of(accepted.begin(),accepted.begin()+size,[](bool b){return b;})) {
      finished=true;
      if (complete) complete(bytes.data());
    }
  }
};
#endif
