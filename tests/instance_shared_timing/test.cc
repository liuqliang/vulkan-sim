#include "rtcore_v05_instance_shared_timing.h"
#include <array>
#include <cassert>
#include <cstdio>
using namespace rtcore::v05::instance_shared_timing;
int main() {
  uint32_t rng=73;unsigned cases=0;
  for(unsigned sector=0;sector<11;++sector)for(unsigned n=0;n<1024;++n) {
    std::array<uint8_t,32> before{},payload{},split{},legacy{};
    for(unsigned b=0;b<32;++b){rng=rng*1664525+1013904223;before[b]=uint8_t(rng>>24);payload[b]=uint8_t(rng);}
    // Include sparse semantic masks; validation restoration must not widen
    // the original write. Actual Instance Enter uses full semantic sectors.
    const uint32_t semantic=n%2?~uint32_t{0}:rng;
    const uint32_t h=hardware_mask(sector,semantic),v=validation_mask(sector)&semantic;
    assert(!(h&v) && (h|v)==semantic);
    assert((sector==1 || sector==3 || sector==10) || v==0);
    split=legacy=before;
    for(unsigned b=0;b<32;++b){if(h&(uint32_t{1}<<b))split[b]=payload[b];if(semantic&(uint32_t{1}<<b))legacy[b]=payload[b];}
    for(unsigned b=0;b<32;++b)if(!(h&(uint32_t{1}<<b)))assert(split[b]==before[b]);
    merge_validation(split.data(),payload.data(),v);
    assert(split==legacy);++cases;
  }
  assert(validation_mask(10)==0x0fff00ffu);
  assert(validation_mask(1)==0x0fff00ffu && validation_mask(3)==0x00000ff0u);
  std::printf("INSTANCE_SHARED_TIMING_PASS cases=%u serial_image_exact=1 H_V_disjoint=1 no_extra_transaction=1\n",cases);
}
