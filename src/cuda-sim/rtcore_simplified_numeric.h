#ifndef RTCORE_SIMPLIFIED_NUMERIC_H
#define RTCORE_SIMPLIFIED_NUMERIC_H
#include "rtcore_custom_compute.h"
namespace rtcore {
namespace custom_compute {
// Direct, untimed C++ numerical function. No queues, memory or ownership
// effects.
response evaluate_simplified(kind unit, const request& input);
}  // namespace custom_compute
}  // namespace rtcore
#endif
