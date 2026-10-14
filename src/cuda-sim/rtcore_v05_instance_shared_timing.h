#ifndef RTCORE_V05_INSTANCE_SHARED_TIMING_H
#define RTCORE_V05_INSTANCE_SHARED_TIMING_H
#include <cstdint>
namespace rtcore { namespace v05 { namespace instance_shared_timing {
// V-only target AS identity64/extent64/generation32 and TLAS/BLAS build generations. Existing
// Saved parent AS identity/extent/generation (sector10) are also V.
// The serialized layout is unchanged; these bytes have no hardware consumer.
inline uint32_t validation_mask(unsigned sector) {
  return (sector == 1 || sector == 10) ? 0x0fff00ffu : sector == 3 ? 0x00000ff0u : 0u;
}
inline uint32_t hardware_mask(unsigned sector, uint32_t semantic_mask) {
  return semantic_mask & ~validation_mask(sector);
}
// Software backing update only, performed at the same functional write point
// after observing the H effect. It creates no transport, port use or ACK.
inline void merge_validation(uint8_t *image, const uint8_t *payload,
                             uint32_t mask) {
  for (unsigned b=0;b<32;++b) if(mask & (uint32_t{1}<<b)) image[b]=payload[b];
}
}}}
#endif
