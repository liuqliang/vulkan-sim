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

status_kind refresh_committed_ray_as(
    const private_state_352::persistent_state_v1 &committed,
    private_state_139::image_v1 *image) {
  if (image == NULL) return kStatusInvalidArgument;
  if (committed.committed_hot.valid > 1)
    return kStatusInvalidRay;
  private_state_139::row_v1 row = {};
  if (private_state_139::decode_row(*image, 0, &row) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  if (committed.active_as.device_base == 0)
    return kStatusInvalidAs;
  if (!std::isfinite(committed.ray.t_min) ||
      !std::isfinite(committed.ray.t_max) ||
      committed.ray.t_min > committed.ray.t_max)
    return kStatusInvalidRay;
  for (unsigned axis = 0; axis != 3; ++axis) {
    if (!std::isfinite(committed.ray.origin[axis]))
      return kStatusInvalidRay;
    row.ray.origin_bits[axis] = fp32_bits(committed.ray.origin[axis]);
    row.ray.direction_bits[axis] = fp32_bits(committed.ray.direction[axis]);
    row.ray.inverse_direction_bits[axis] = fp32_bits(
        canonical_ray::inverse_direction(committed.ray.direction[axis]));
  }
  row.ray.t_min_bits = fp32_bits(committed.ray.t_min);
  row.ray.current_t_max_bits = fp32_bits(committed.ray.t_max);
  row.ray.ray_flags = committed.ray_flags;
  row.ray.cull_mask = committed.active_as.cull_mask;
  row.ray.hot_valid = committed.committed_hot.valid;
  const private_state_384::current_instance_v1 &instance =
      committed.current_instance;
  if (instance.instance_metadata_ref != 0) {
    row.ray.hot_valid |= 0x02;
    row.ray.instance_policy = instance.instance_policy_flags;
    row.instance.metadata_address = instance.instance_metadata_ref;
    row.instance.instance_index = instance.instance_index;
    row.instance.custom_index = instance.instance_custom_index;
    row.instance.sbt_contribution = instance.instance_sbt_contribution;
  }
  row.active_as.device_base = committed.active_as.device_base;
  private_state_139::image_v1 next = {};
  if (private_state_139::encode_row(row, 0, &next) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  std::memcpy(next.frontier, image->frontier, sizeof(next.frontier));
  *image = next;
  return kStatusOk;
}

status_kind refresh_committed_frontier(
    const private_state_352::persistent_state_v1 &committed,
    const private_state_352::request_control_v1 &control,
    private_state_139::image_v1 *image) {
  if (image == NULL ||
      control.stack_count > short_stack::kLogicalCapacity ||
      control.stack_top_ptr >= short_stack::kLogicalCapacity ||
      (control.entry_valid_mask & ~uint8_t{0x3f}) != 0)
    return kStatusInvalidArgument;
  uint8_t expected_mask = 0;
  for (unsigned logical = 0; logical < control.stack_count; ++logical) {
    const unsigned physical =
        (control.stack_top_ptr + logical) % short_stack::kLogicalCapacity;
    expected_mask |= uint8_t{1} << physical;
  }
  if (control.entry_valid_mask != expected_mask)
    return kStatusInvalidArgument;
  private_state_139::row_v1 row = {};
  if (private_state_139::decode_row(*image, 0, &row) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  for (unsigned index = 0; index != short_stack::kLogicalCapacity; ++index) {
    if ((control.entry_valid_mask & (uint8_t{1} << index)) == 0) continue;
    const short_stack::entry_v0 &source = committed.frontier_entries[index];
    private_state_139::frontier_entry_v1 compact = {};
    short_stack::entry_v0 expanded = {};
    if (private_state_139::compress_frontier_entry(
            source, private_state_139::kMaximumAsBytes, &compact) !=
            private_state_139::kStatusOk ||
        private_state_139::expand_frontier_entry(
            compact, private_state_139::kMaximumAsBytes, &expanded) !=
            private_state_139::kStatusOk ||
        expanded.payload_offset != source.payload_offset ||
        expanded.payload_byte_count != source.payload_byte_count ||
        expanded.near_t_bits != source.near_t_bits ||
        expanded.payload_kind != source.payload_kind ||
        expanded.control != source.control)
      return kStatusInvalidFrontier;
    row.frontier[index] = compact;
  }
  private_state_139::image_v1 next = {};
  if (private_state_139::encode_row(row, control.entry_valid_mask, &next) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  *image = next;
  return kStatusOk;
}

status_kind consume_root_node(
    const private_state_139::image_v1 &image,
    const private_frontier::root_private_operands_v0 &legacy,
    const typed_node::ray_policy_v0 &legacy_policy,
    private_frontier::root_private_operands_v0 *operands,
    typed_node::ray_policy_v0 *policy,
    uint8_t *mismatch_mask) {
  if (operands == NULL || policy == NULL) return kStatusInvalidArgument;
  if (mismatch_mask != NULL) *mismatch_mask = 0;
  private_state_139::row_v1 row = {};
  if (private_state_139::decode_row(image, 0, &row) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  uint8_t mismatch = 0;
  if (legacy.committed_hit.valid != 0)
    mismatch |= kMismatchCommittedHit;
  if (legacy.decode_context.device_base != row.active_as.device_base)
    mismatch |= kMismatchActiveAs;
  if ((row.ray.hot_valid & 0x01) != 0)
    mismatch |= kMismatchPrivateHot;
  if (legacy_policy.ray_flags != row.ray.ray_flags ||
      legacy_policy.cull_mask != row.ray.cull_mask)
    mismatch |= kMismatchPolicy;
  for (unsigned axis = 0; axis != 3; ++axis) {
    if (fp32_bits(legacy.mutable_ray.origin[axis]) !=
            row.ray.origin_bits[axis] ||
        fp32_bits(legacy.mutable_ray.direction[axis]) !=
            row.ray.direction_bits[axis] ||
        fp32_bits(legacy.mutable_ray.inverse_direction[axis]) !=
            row.ray.inverse_direction_bits[axis])
      mismatch |= kMismatchRay;
  }
  if (fp32_bits(legacy.mutable_ray.t_min) != row.ray.t_min_bits ||
      fp32_bits(legacy.mutable_ray.t_max) != row.ray.current_t_max_bits)
    mismatch |= kMismatchRay;
  if (mismatch_mask != NULL) *mismatch_mask = mismatch;
  if (mismatch != 0) return kStatusProjectionMismatch;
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
  next.decode_context.device_base = row.active_as.device_base;
  typed_node::ray_policy_v0 next_policy = legacy_policy;
  next_policy.ray_flags = row.ray.ray_flags;
  next_policy.cull_mask = row.ray.cull_mask;
  *operands = next;
  *policy = next_policy;
  return kStatusOk;
}

status_kind consume_primitive_instance(
    const private_state_139::image_v1 &image,
    const private_frontier::instance_shader_projection_v0 &legacy,
    private_frontier::instance_shader_projection_v0 *instance) {
  if (instance == NULL) return kStatusInvalidArgument;
  private_state_139::row_v1 row = {};
  if (private_state_139::decode_row(image, 0, &row) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  if ((row.ray.hot_valid & 0x02) == 0 ||
      row.instance.metadata_address == 0 ||
      row.instance.metadata_address != legacy.instance_metadata_ref ||
      row.instance.instance_index != legacy.instance_index ||
      row.instance.custom_index != legacy.instance_custom_index ||
      row.instance.sbt_contribution != legacy.instance_sbt_contribution ||
      row.ray.instance_policy != legacy.instance_policy_flags)
    return kStatusProjectionMismatch;
  private_frontier::instance_shader_projection_v0 next = legacy;
  next.instance_metadata_ref = row.instance.metadata_address;
  next.instance_index = row.instance.instance_index;
  next.instance_custom_index = row.instance.custom_index;
  next.instance_sbt_contribution = row.instance.sbt_contribution;
  next.instance_policy_flags = row.ray.instance_policy;
  *instance = next;
  return kStatusOk;
}

status_kind project_timed_target(
    const private_state_139::image_v1 &image,
    fetch_target::target_kind target,
    const fetch_target::target_reference_v0 &reference,
    const typed_blas::as_decode_context_v0 &live_as,
    const private_frontier::committed_hit_projection_v0 &committed_c,
    private_frontier::root_private_operands_v0 *operands,
    private_frontier::instance_shader_projection_v0 *instance,
    typed_node::ray_policy_v0 *policy) {
  if (operands == NULL || instance == NULL || policy == NULL ||
      (target != fetch_target::kTargetNode &&
       target != fetch_target::kTargetPrimitive &&
       target != fetch_target::kTargetInstance))
    return kStatusInvalidArgument;
  private_state_139::row_v1 row = {};
  if (private_state_139::decode_row(image, 0, &row) !=
      private_state_139::kStatusOk)
    return kStatusEncodingRejected;
  const uint8_t required_as_type =
      reference.level == typed_instance::kLevelTlas
          ? typed_instance::kAsTypeTlas
          : reference.level == typed_instance::kLevelBlas
                ? typed_blas::kAsTypeBlas : 0;
  if (required_as_type == 0 ||
      live_as.bvh_format_profile_id != typed_blas::kGenRtDerivedProfileId ||
      live_as.as_object.object_id == 0 ||
      live_as.as_object.generation == 0 ||
      live_as.as_object.as_type != required_as_type ||
      live_as.device_base == 0 ||
      live_as.device_base != row.active_as.device_base ||
      live_as.device_range_bytes == 0 ||
      live_as.device_range_bytes > private_state_139::kMaximumAsBytes ||
      live_as.device_base >
          std::numeric_limits<uint64_t>::max() - live_as.device_range_bytes ||
      reference.payload_offset >= live_as.device_range_bytes ||
      reference.payload_byte_count == 0 ||
      reference.payload_byte_count >
          live_as.device_range_bytes - reference.payload_offset)
    return kStatusInvalidAs;
  if (committed_c.valid > 1 || (row.ray.hot_valid & ~uint8_t{3}) != 0 ||
      committed_c.valid != (row.ray.hot_valid & 1u))
    return kStatusProjectionMismatch;
  private_frontier::root_private_operands_v0 next = {};
  for (unsigned axis = 0; axis != 3; ++axis) {
    std::memcpy(&next.mutable_ray.origin[axis],
                &row.ray.origin_bits[axis], 4);
    std::memcpy(&next.mutable_ray.direction[axis],
                &row.ray.direction_bits[axis], 4);
    const float direction = next.mutable_ray.direction[axis];
    // H: Node/Primitive consume the actual SRAM response, as RTL does.
    // Instance does not request inverse; its compatibility projection derives
    // it from direction. This derived value is not an extra SRAM read.
    float inverse;
    if (target == fetch_target::kTargetInstance)
      inverse = canonical_ray::inverse_direction(direction);
    else
      std::memcpy(&inverse, &row.ray.inverse_direction_bits[axis], 4);
    next.mutable_ray.inverse_direction[axis] = inverse;
    // V: canonical consistency diagnoses producer/protocol violations. The
    // recomputation below never supplies the functional operand or creates a
    // modeled memory transaction / hardware reciprocal datapath.
    if (!std::isfinite(next.mutable_ray.origin[axis]) ||
        !canonical_ray::inverse_direction_matches(direction, inverse))
      return kStatusInvalidRay;
  }
  std::memcpy(&next.mutable_ray.t_min, &row.ray.t_min_bits, 4);
  std::memcpy(&next.mutable_ray.t_max, &row.ray.current_t_max_bits, 4);
  if (!std::isfinite(next.mutable_ray.t_min) ||
      !std::isfinite(next.mutable_ray.t_max) ||
      next.mutable_ray.t_min > next.mutable_ray.t_max)
    return kStatusInvalidRay;
  next.decode_context = live_as;
  next.committed_hit = committed_c;
  typed_node::ray_policy_v0 next_policy = {};
  next_policy.ray_flags = row.ray.ray_flags;
  next_policy.cull_mask = row.ray.cull_mask;
  private_frontier::instance_shader_projection_v0 current = {};
  if (target == fetch_target::kTargetPrimitive) {
    if ((row.ray.hot_valid & 2u) == 0 ||
        row.instance.metadata_address == 0 ||
        live_as.as_object.as_type != typed_blas::kAsTypeBlas)
      return kStatusProjectionMismatch;
    current.instance_metadata_ref = row.instance.metadata_address;
    current.instance_index = row.instance.instance_index;
    current.instance_custom_index = row.instance.custom_index;
    current.instance_sbt_contribution = row.instance.sbt_contribution;
    current.instance_policy_flags = row.ray.instance_policy;
  }
  *operands = next;
  *instance = current;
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
    case kStatusInvalidFrontier: return "invalid_frontier";
    case kStatusEncodingRejected: return "encoding_rejected";
    case kStatusProjectionMismatch: return "projection_mismatch";
  }
  return "unknown";
}

}  // namespace private139_live_launch
}  // namespace v05
}  // namespace rtcore
