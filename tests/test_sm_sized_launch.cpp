#include "../src/cuda-sim/rtcore_sm_launch_descriptor.h"
#include <cassert>
#include <array>
#include <cstdint>
int main() {
  using namespace rtcore::sm_dispatch;
  object_launch_descriptor old = {{{0x123456789abcdef0ULL,16,0xfedcba9876543210ULL,32},0x44444444,48},0xabcdefedcba,8192};
  uint8_t prefix[64]; encode(old,prefix);
  for (uint32_t width : {1u,19u,32u,33u,65u,0xffffffffu}) {
    sized_launch_descriptor value = {old,width,7,3,0xffffffff};
    std::array<uint8_t,82> bytes;bytes.fill(0xa5);
    encode(value,bytes.data()+1);
    assert(bytes[0]==0xa5 && bytes[81]==0xa5);
    for(unsigned i=0;i<64;++i)assert(bytes[i+1]==prefix[i]);
    for(unsigned i=0;i<4;++i)assert(bytes[65+i]==uint8_t(width>>(8*i)));
    assert(bytes[69]==7 && bytes[73]==3);
    for(unsigned i=77;i<81;++i)assert(bytes[i]==0);
  }
}
