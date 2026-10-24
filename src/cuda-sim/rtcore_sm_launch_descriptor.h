#ifndef RTCORE_SM_LAUNCH_DESCRIPTOR_H
#define RTCORE_SM_LAUNCH_DESCRIPTOR_H
#include <cstdint>
#include <cstring>
namespace rtcore { namespace sm_dispatch {
// H: one immutable launch-scoped Global descriptor, addressed by a kernel
// parameter. Sizes and registry generations remain V, outside these bytes.
struct launch_descriptor {
  uint64_t hit_base, hit_byte_stride, miss_base, miss_byte_stride;
};
static_assert(sizeof(launch_descriptor) == 32, "SM launch descriptor ABI");
inline void encode(const launch_descriptor &value, uint8_t bytes[32]) {
  const uint64_t fields[4] = {value.hit_base, value.hit_byte_stride,
                            value.miss_base, value.miss_byte_stride};
  for (unsigned f=0; f<4; ++f)
    for (unsigned b=0; b<8; ++b) bytes[f*8+b]=uint8_t(fields[f]>>(8*b));
}
} }
#endif
