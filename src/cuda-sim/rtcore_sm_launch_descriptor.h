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
// Approved full-dispatch candidate. The legacy 32B prefix is byte-identical.
struct full_launch_descriptor {
  launch_descriptor hit_miss;
  uint64_t callable_base, callable_byte_stride;
};
static_assert(sizeof(full_launch_descriptor) == 48, "full SM launch ABI");
inline void encode(const full_launch_descriptor &value, uint8_t bytes[48]) {
  encode(value.hit_miss, bytes);
  const uint64_t fields[2] = {value.callable_base, value.callable_byte_stride};
  for (unsigned f=0; f<2; ++f)
    for (unsigned b=0; b<8; ++b) bytes[32+f*8+b]=uint8_t(fields[f]>>(8*b));
}
// Approved resident object-root extension; no extra shader argument.
struct object_launch_descriptor {
  full_launch_descriptor dispatch;
  uint64_t object_base, object_warp_stride;
};
static_assert(sizeof(object_launch_descriptor) == 64, "resident object launch ABI");
inline void encode(const object_launch_descriptor &value, uint8_t bytes[64]) {
  encode(value.dispatch, bytes);
  const uint64_t fields[2] = {value.object_base, value.object_warp_stride};
  for (unsigned f=0; f<2; ++f)
    for (unsigned b=0; b<8; ++b) bytes[48+f*8+b]=uint8_t(fields[f]>>(8*b));
}
// User-approved exact launch dimensions. Existing 64B prefix is unchanged.
struct sized_launch_descriptor {
  object_launch_descriptor objects;
  uint32_t width, height, depth, reserved;
};
static_assert(sizeof(sized_launch_descriptor) == 80, "sized SM launch ABI");
inline void encode(const sized_launch_descriptor &value, uint8_t bytes[80]) {
  encode(value.objects, bytes);
  const uint32_t fields[4] = {value.width, value.height, value.depth, 0};
  for (unsigned f=0; f<4; ++f)
    for (unsigned b=0; b<4; ++b) bytes[64+f*4+b]=uint8_t(fields[f]>>(8*b));
}
} }
#endif
