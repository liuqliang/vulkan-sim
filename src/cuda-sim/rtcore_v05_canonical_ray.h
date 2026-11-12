#ifndef RTCORE_V05_CANONICAL_RAY_H
#define RTCORE_V05_CANONICAL_RAY_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "rtcore_v05_ventus_reciprocal_candidate.h"
#include "rtcore_custom_reciprocal_check.h"
#include "rtcore_simulator_profile.h"

namespace rtcore {
namespace v05 {
namespace canonical_ray {

inline float inverse_direction(float direction) {
  if (ventus_reciprocal_candidate::enabled())
    return ventus_reciprocal_candidate::reciprocal(direction);
  const float minimum_magnitude = std::ldexp(1.0f, -80);
  const float denominator =
      std::fabs(direction) > minimum_magnitude
          ? direction
          : std::copysign(minimum_magnitude, direction);
  return 1.0f / denominator;
}

inline bool inverse_direction_matches(float direction, float inverse) {
  if (!std::isfinite(direction)) return false;
  if (simulator_profile::custom_compute_enabled()) {
    uint32_t d, r;
    std::memcpy(&d, &direction, 4); std::memcpy(&r, &inverse, 4);
    if (custom_compute::simplified_numeric_enabled()) {
      const float native=custom_compute::simplified_inverse(direction);
      uint32_t expected;std::memcpy(&expected,&native,4);
      if(r==expected)return true;
    } else if (r == custom_compute::reciprocal_check_bits(d)) return true;
  }
  // Legacy-derived values remain valid in V-only compatibility projections;
  // actual Custom Node/Triangle operands additionally require paired prepvalid.
  return std::isfinite(inverse) && inverse == inverse_direction(direction);
}

struct aabb_interval_result {
  bool valid;
  bool hit;
  float near_t;
};

inline aabb_interval_result intersect_aabb_interval(
    const float origin[3], const float direction[3],
    const float inverse[3], const float low[3], const float high[3],
    float t_min, float t_max) {
  aabb_interval_result result = {true, false, t_min};
  float near_t = t_min;
  float far_t = t_max;

  if (!std::isfinite(near_t) || !std::isfinite(far_t) || near_t > far_t) {
    result.valid = false;
    return result;
  }

  for (unsigned axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(origin[axis]) ||
        !std::isfinite(direction[axis]) ||
        !std::isfinite(inverse[axis]) ||
        !std::isfinite(low[axis]) || !std::isfinite(high[axis]) ||
        low[axis] > high[axis]) {
      result.valid = false;
      return result;
    }

    if (direction[axis] == 0.0f) {
      if (origin[axis] < low[axis] || origin[axis] > high[axis]) {
        result.near_t = near_t;
        return result;
      }
      continue;
    }

    const float t0 = (low[axis] - origin[axis]) * inverse[axis];
    const float t1 = (high[axis] - origin[axis]) * inverse[axis];
    if (!std::isfinite(t0) || !std::isfinite(t1)) {
      result.valid = false;
      return result;
    }

    near_t = std::max(near_t, std::min(t0, t1));
    far_t = std::min(far_t, std::max(t0, t1));
    if (near_t > far_t) {
      result.near_t = near_t;
      return result;
    }
  }

  result.near_t = near_t;
  result.hit = near_t <= far_t;
  return result;
}

}  // namespace canonical_ray
}  // namespace v05
}  // namespace rtcore

#endif
