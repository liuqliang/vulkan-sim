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
// Single system compute position; no repeated ray preparation. The caller
// supplies the 72-bit companion value returned with its late Private read.
bool evaluate_triangle(const v05::typed_primitive::route_input_v0 &,
                       const compact_ray &, triangle_evaluation *);
} }
#endif
