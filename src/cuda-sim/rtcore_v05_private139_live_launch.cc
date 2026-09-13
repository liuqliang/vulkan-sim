#include "rtcore_v05_private139_live_launch.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "rtcore_v05_canonical_ray.h"
#include "rtcore_v05_typed_instance_kernel.h"

namespace rtcore {
namespace v05 {
namespace private139_live_launch {
namespace {

uint32_t fp32_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

}  // namespace

status_kind make_image(
    const private_frontier::root_private_operands_v0 &operands,
    const typed_node::ray_policy_v0 &policy,
    const fetch_target::target_reference_v0 &root,
    private_state_139::image_v1 *image) {
  if (image == NULL) return kStatusInvalidArgument;
  const private_frontier::mutable_ray_state_v0 &ray = operands.mutable_ray;
  if (!std::isfinite(ray.t_min) || !std::isfinite(ray.t_max) ||
      ray.t_min > ray.t_max || operands.committed_hit.valid != 0 ||
      policy.reserved_zero[0] != 0 || policy.reserved_zero[1] != 0 ||
      policy.reserved_zero[2] != 0)
    return kStatusInvalidRay;
  for (unsigned axis = 0; axis != 3; ++axis) {
    if (!std::isfinite(ray.origin[axis]) ||
        !canonical_ray::inverse_direction_matches(
            ray.direction[axis], ray.inverse_direction[axis]))
      return kStatusInvalidRay;
  }
  const typed_blas::as_decode_context_v0 &as = operands.decode_context;
  if (as.bvh_format_profile_id != typed_blas::kGenRtDerivedProfileId ||
      as.as_object.as_type != typed_instance::kAsTypeTlas ||
      as.device_base == 0 || as.device_range_bytes == 0 ||
      as.device_range_bytes > private_state_139::kMaximumAsBytes ||
      as.device_base >
          std::numeric_limits<uint64_t>::max() - as.device_range_bytes)
    return kStatusInvalidAs;
  if (root.payload_kind != typed_node::kInternalPayloadKind ||
      root.payload_byte_count != fetch_target::kNodeRawPayloadBytes ||
      root.level != typed_instance::kLevelTlas ||
      (root.payload_offset & uint64_t{63}) != 0 ||
      root.payload_offset >= as.device_range_bytes ||
      root.payload_byte_count > as.device_range_bytes - root.payload_offset ||
      (root.payload_offset >> 6) > UINT32_MAX)
    return kStatusInvalidRoot;

  private_state_139::row_v1 row = {};
  for (unsigned axis = 0; axis != 3; ++axis) {
    row.ray.origin_bits[axis] = fp32_bits(ray.origin[axis]);
    row.ray.direction_bits[axis] = fp32_bits(ray.direction[axis]);
    row.ray.inverse_direction_bits[axis] =
        fp32_bits(ray.inverse_direction[axis]);
  }
  row.ray.t_min_bits = fp32_bits(ray.t_min);
  row.ray.current_t_max_bits = fp32_bits(ray.t_max);
  row.ray.ray_flags = policy.ray_flags;
  row.ray.cull_mask = policy.cull_mask;
  row.ray.instance_policy = 0;
  row.ray.hot_valid = 0;
  row.active_as.device_base = as.device_base;
  return private_state_139::encode_row(row, 0, image) ==
                 private_state_139::kStatusOk
             ? kStatusOk
             : kStatusEncodingRejected;
}

status_kind consume_root_node(
    const private_state_139::image_v1 &image,
    const private_frontier::root_private_operands_v0 &legacy,
    const typed_node::ray_policy_v0 &legacy_policy,
    private_frontier::root_private_operands_v0 *operands,
    typed_node::ray_policy_v0 *policy) {
  if (operands == NULL || policy == NULL) return kStatusInvalidArgument;
  private_state_139::row_v1 row = {};
  if (private_state_139::decode_row(image, 0, &row) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  if (legacy.committed_hit.valid != 0 ||
      legacy.decode_context.device_base != row.active_as.device_base ||
      row.ray.hot_valid != 0 || row.ray.instance_policy != 0 ||
      legacy_policy.ray_flags != row.ray.ray_flags ||
      legacy_policy.cull_mask != row.ray.cull_mask)
    return kStatusProjectionMismatch;
  for (unsigned axis = 0; axis != 3; ++axis) {
    if (fp32_bits(legacy.mutable_ray.origin[axis]) !=
            row.ray.origin_bits[axis] ||
        fp32_bits(legacy.mutable_ray.direction[axis]) !=
            row.ray.direction_bits[axis] ||
        fp32_bits(legacy.mutable_ray.inverse_direction[axis]) !=
            row.ray.inverse_direction_bits[axis])
      return kStatusProjectionMismatch;
  }
  if (fp32_bits(legacy.mutable_ray.t_min) != row.ray.t_min_bits ||
      fp32_bits(legacy.mutable_ray.t_max) != row.ray.current_t_max_bits)
    return kStatusProjectionMismatch;
  private_frontier::root_private_operands_v0 next = legacy;
  for (unsigned axis = 0; axis != 3; ++axis) {
    std::memcpy(&next.mutable_ray.origin[axis],
                &row.ray.origin_bits[axis], 4);
    std::memcpy(&next.mutable_ray.direction[axis],
                &row.ray.direction_bits[axis], 4);
    std::memcpy(&next.mutable_ray.inverse_direction[axis],
                &row.ray.inverse_direction_bits[axis], 4);
  }
  std::memcpy(&next.mutable_ray.t_min, &row.ray.t_min_bits, 4);
  std::memcpy(&next.mutable_ray.t_max, &row.ray.current_t_max_bits, 4);
  typed_node::ray_policy_v0 next_policy = legacy_policy;
  next_policy.ray_flags = row.ray.ray_flags;
  next_policy.cull_mask = row.ray.cull_mask;
  *operands = next;
  *policy = next_policy;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusInvalidRay: return "invalid_ray";
    case kStatusInvalidAs: return "invalid_as";
    case kStatusInvalidRoot: return "invalid_root";
    case kStatusEncodingRejected: return "encoding_rejected";
    case kStatusProjectionMismatch: return "projection_mismatch";
  }
  return "unknown";
}

}  // namespace private139_live_launch
}  // namespace v05
}  // namespace rtcore
