#include "cuda-sim/rtcore_megakernel_mode.h"

#include <cassert>

int main() {
  using rtcore::megakernel::KernelContract;
  using rtcore::megakernel::LaunchStatus;

  KernelContract resident;
  assert(resident.mode() == RTCORE_RESIDENT_MEGAKERNEL);
  assert(resident.launch_status() == LaunchStatus::ok);
  assert(resident.configure(RTCORE_RESIDENT_MEGAKERNEL,
                            RTCORE_RESIDENT_MEGAKERNEL) == LaunchStatus::ok);
  assert(resident.configure(RTCORE_RESIDENT_MEGAKERNEL,
                            RTCORE_RESIDENT_MEGAKERNEL) ==
         LaunchStatus::contract_sealed);

  KernelContract mismatch;
  assert(mismatch.configure(RTCORE_RESIDENT_MEGAKERNEL,
                            RTCORE_CONTINUATION_MEGAKERNEL) ==
         LaunchStatus::artifact_mismatch);
  assert(!mismatch.sealed());

  KernelContract detached;
  assert(detached.configure(RTCORE_CONTINUATION_MEGAKERNEL,
                            RTCORE_CONTINUATION_MEGAKERNEL) ==
         LaunchStatus::ok);
  assert(detached.launch_status() ==
         LaunchStatus::continuation_megakernel_unavailable);

  KernelContract invalid;
  assert(invalid.configure(UINT32_MAX, UINT32_MAX) ==
         LaunchStatus::invalid_mode);
  return 0;
}
