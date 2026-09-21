#include "cuda-sim/rtcore_megakernel_mode.h"

#include <assert.h>
#include <stdint.h>

int main(void) {
  uint32_t mode = UINT32_MAX;
  assert(rtcore_parse_megakernel_mode("resident-megakernel", &mode));
  assert(mode == RTCORE_RESIDENT_MEGAKERNEL);
  assert(rtcore_parse_megakernel_mode("continuation-megakernel", &mode));
  assert(mode == RTCORE_CONTINUATION_MEGAKERNEL);
  assert(!rtcore_parse_megakernel_mode("unknown", &mode));
  assert(mode == RTCORE_CONTINUATION_MEGAKERNEL);
  assert(!rtcore_megakernel_mode_valid(UINT32_MAX));
  return 0;
}
