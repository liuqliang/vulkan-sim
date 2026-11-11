#ifndef RTCORE_CUSTOM_TRIANGLE_H
#define RTCORE_CUSTOM_TRIANGLE_H
#include "rtcore_custom_compute.h"
#include "rtcore_v05_typed_primitive_kernel.h"
namespace rtcore { namespace custom_compute {
struct triangle_evaluation {
  v05::typed_primitive::route_result_v0 result{};
  v05::typed_primitive::candidate_result_v0 candidate{};
  uint64_t latency = 0; // M: measured component first-ready edge.
};
// Single system compute position. The FSM prepares compensated projection
// parameters from O/D/raw inverse supplied by the timed late Private read.
bool evaluate_triangle(const v05::typed_primitive::route_input_v0 &,
                       triangle_evaluation *);
} }
#endif
