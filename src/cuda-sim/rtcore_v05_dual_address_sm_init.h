#ifndef RTCORE_V05_DUAL_ADDRESS_SM_INIT_H
#define RTCORE_V05_DUAL_ADDRESS_SM_INIT_H

#include <cstdlib>
#include <cstring>

namespace rtcore {
namespace v05 {
namespace dual_address_sm_init {

static const char kGateEnvironmentName[] =
    "VULKAN_SIM_RTCORE_V05_DUAL_ADDRESS_SM_INIT_ADMISSION";

inline bool gate_value_is_enabled() {
  const char *value = std::getenv(kGateEnvironmentName);
  return value != NULL &&
         (std::strcmp(value, "1") == 0 ||
          std::strcmp(value, "true") == 0 ||
          std::strcmp(value, "on") == 0 ||
          std::strcmp(value, "yes") == 0 ||
          std::strcmp(value, "enabled") == 0);
}

}  // namespace dual_address_sm_init
}  // namespace v05
}  // namespace rtcore

#endif
