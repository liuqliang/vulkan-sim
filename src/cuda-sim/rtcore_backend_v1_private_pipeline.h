#ifndef RTCORE_BACKEND_V1_PRIVATE_PIPELINE_H
#define RTCORE_BACKEND_V1_PRIVATE_PIPELINE_H
#include <cassert>
#include <cstdint>
namespace rtcore { namespace backend_v1 {
// H: one bank command FF stage. Array service and downstream landing are
// separate intervals. M: callers use absolute cycles, not hardware counters.
constexpr uint8_t kPrivateCommandCycles = 1;
inline uint8_t private_access_latency(uint8_t array_cycles, bool registered_command) {
  assert(array_cycles >= 1 && array_cycles <= 4);
  return array_cycles + (registered_command ? kPrivateCommandCycles : 0);
}
}}
#endif
