#include "../src/cuda-sim/vulkan_buffer_range_map.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <deque>
#include <iostream>
#include <random>

// Independent reference: the previous production per-16-byte map and checked
// reader. Compare success, native addresses and partial output on failure.
class legacy_map {
 public:
  typedef uint64_t address;
  struct mapping { unsigned char *host; size_t valid; address base; size_t size; };
  std::map<void *, mapping> blocks;
  void bind(void *host, size_t size, address base) {
    for (size_t offset=0; offset<size; offset+=16) {
      mapping value={static_cast<unsigned char *>(host)+offset,
                     std::min(size-offset,size_t(16)),base,size};
      blocks[reinterpret_cast<void *>(base+offset)]=value;
    }
  }
  bool find(address addr, void **host) const {
    auto it=blocks.find(reinterpret_cast<void *>(addr&~address(15)));
    if (it==blocks.end() || (addr&15)>=it->second.valid) return false;
    *host=it->second.host+(addr&15);return true;
  }
  bool read(address addr, size_t size, void *dst) const {
    if (size==0) return true;
    if (dst==NULL) return false;
    auto first=blocks.find(reinterpret_cast<void *>(addr&~address(15)));
    if (first==blocks.end() || addr<first->second.base) return false;
    address offset=addr-first->second.base;
    if (offset>first->second.size || size>first->second.size-offset) return false;
    size_t copied=0;
    while (size!=0) {
      auto it=blocks.find(reinterpret_cast<void *>(addr&~address(15)));
      if (it==blocks.end() || it->second.base!=first->second.base ||
          (addr&15)>=it->second.valid) return false;
      size_t count=std::min(size,it->second.valid-size_t(addr&15));
      std::memcpy(static_cast<unsigned char *>(dst)+copied,
                  it->second.host+(addr&15),count);
      addr+=count;copied+=count;size-=count;
    }
    return true;
  }
};

static size_t checks=0;
static void compare(const legacy_map &old, const vulkan_buffer_range_map &now,
                    uint64_t addr, size_t count) {
  void *a=NULL,*b=NULL;
  bool fa=old.find(addr,&a),fb=now.find(addr,&b);
  assert(fa==fb && (!fa || a==b));
  std::array<unsigned char,512> x,y;x.fill(0xa5);y.fill(0xa5);
  assert(count<=x.size());
  bool ra=old.read(addr,count,x.data()),rb=now.read(addr,count,y.data());
  assert(ra==rb && x==y);
  assert(old.read(addr,count,NULL)==now.read(addr,count,NULL));
  ++checks;
}

int main() {
  legacy_map old;vulkan_buffer_range_map now;
  std::deque<std::array<unsigned char,256> > backing;
  std::mt19937 random(0x176025);
  auto bind=[&](uint64_t base,size_t bytes) {
    backing.emplace_back();
    for (auto &byte:backing.back())byte=static_cast<unsigned char>(random());
    old.bind(backing.back().data(),bytes,base);
    now.bind(backing.back().data(),bytes,base);
  };
  // Adjacent allocations, holes, short tails, partial replacement of a block,
  // same-base smaller/larger replacement, unaligned keys and live native edits.
  bind(0x1000,160);bind(0x10a0,1);bind(0x1040,1);bind(0x1000,17);
  bind(0x1000,256);bind(0x1071,57);bind(0x1000,0);
  for (uint64_t a=0x0ff0;a<0x1120;++a)
    for (size_t n:{size_t(0),size_t(1),size_t(17),size_t(80)})compare(old,now,a,n);
  for (unsigned round=0;round<5000;++round) {
    uint64_t base=0x1000+(random()%256)*16;
    if (round%31==0)base+=random()%15+1;
    bind(base,random()%257);
    for (unsigned probe=0;probe<64;++probe)
      compare(old,now,0x0ff0+random()%4400,random()%257);
    void *a=NULL,*b=NULL;
    if (old.find(base,&a) && now.find(base,&b)) {
      assert(a==b);*static_cast<unsigned char *>(b)=0x7f;
      compare(old,now,base,1);
    }
  }
  // Modulo address-wrap and UINT64_MAX endpoint preserve previous lookup and
  // checked-read behavior; no huge native storage allocation is involved.
  legacy_map wrap_old;vulkan_buffer_range_map wrap_now;
  std::array<unsigned char,64> wrap;
  for (size_t i=0;i<wrap.size();++i)wrap[i]=static_cast<unsigned char>(i);
  uint64_t top=std::numeric_limits<uint64_t>::max()-15;
  wrap_old.bind(wrap.data(),33,top);wrap_now.bind(wrap.data(),33,top);
  for (unsigned i=0;i<64;++i)
    for (size_t n:{size_t(0),size_t(1),size_t(7),size_t(32)})
      compare(wrap_old,wrap_now,top+i,n);
  wrap_old.bind(wrap.data()+32,3,0);wrap_now.bind(wrap.data()+32,3,0);
  compare(wrap_old,wrap_now,top,32);compare(wrap_old,wrap_now,0,3);
  std::array<unsigned char,64> alias_old,alias_now;
  for (size_t i=0;i<64;++i)alias_old[i]=alias_now[i]=static_cast<unsigned char>(i);
  legacy_map alias_reference;vulkan_buffer_range_map alias_candidate;
  alias_reference.bind(alias_old.data(),48,0x2000);
  alias_candidate.bind(alias_now.data(),48,0x2000);
  assert(alias_reference.read(0x2000,32,alias_old.data()+16));
  assert(alias_candidate.read(0x2000,32,alias_now.data()+16));
  assert(alias_old==alias_now);
  // Resource regression: indexing a multi-GiB extent must not allocate a node
  // for each16 bytes. Only the prefix is read from this synthetic backing.
  vulkan_buffer_range_map large;
  large.bind(wrap.data(),size_t(4)*1024*1024*1024,uint64_t(0x100000000));
  assert(large.range_count()==1);
  std::array<unsigned char,64> result;
  assert(large.read(0x100000000,64,result.data()) && result==wrap);
  std::cout<<"PASS legacy_differential_checks="<<checks
           <<" randomized_bindings=5000 huge_extent_ranges="<<large.range_count()<<"\n";
}
