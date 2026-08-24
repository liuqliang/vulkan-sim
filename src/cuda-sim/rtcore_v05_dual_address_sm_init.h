#ifndef RTCORE_V05_DUAL_ADDRESS_SM_INIT_H
#define RTCORE_V05_DUAL_ADDRESS_SM_INIT_H

#include "rtcore_simulator_profile.h"

namespace rtcore {
namespace v05 {
namespace dual_address_sm_init {

static const char kGateEnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_DUAL_ADDRESS_SM_INIT_ADMISSION";

inline bool gate_value_is_enabled() {
  return rtcore::simulator_profile::is_v05() &&
         rtcore::simulator_profile::gate_enabled(kGateEnvironmentName);
}

}  // namespace dual_address_sm_init
}  // namespace v05
}  // namespace rtcore

#endif
