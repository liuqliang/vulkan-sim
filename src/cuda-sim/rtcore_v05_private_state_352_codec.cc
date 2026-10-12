#include "rtcore_v05_private_state_352_codec.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace rtcore {
namespace v05 {
namespace private_state_352 {
namespace {

static const uint32_t kFullSectorMask = 0xffffffffu;

bool bytes_are_zero(const void *value, size_t byte_count) {
  const uint8_t *bytes = static_cast<const uint8_t *>(value);
  for (size_t index = 0; index < byte_count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

void store_u32(uint8_t *bytes, uint32_t value) {
  for (unsigned index = 0; index < 4; ++index) {
    bytes[index] = static_cast<uint8_t>(value >> (8 * index));
  }
}

uint32_t load_u32(const uint8_t *bytes) {
  uint32_t value = 0;
  for (unsigned index = 0; index < 4; ++index) {
    value |= static_cast<uint32_t>(bytes[index]) << (8 * index);
  }
  return value;
}

uint32_t fp32_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float fp32_value(uint32_t bits) {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

shared_layout::control_tags_v1 shared_control(
    const request_control_v1 &control) {
  shared_layout::control_tags_v1 result = {};
  result.union_arm = control.union_arm;
  result.boundary_reason = control.boundary_reason;
  result.pending_parent_resume_valid =
      control.pending_parent_resume_valid;
  result.parent_restore_valid = control.parent_restore_valid;
  result.recovery_target_inflight = control.recovery_target_inflight;
  return result;
}

shared_layout::state_v1 shared_state(const persistent_state_v1 &state,
                                     const request_control_v1 &control) {
  shared_layout::state_v1 result = {};
  result.ray = state.ray;
  result.active_as = state.active_as;
  result.current_instance = state.current_instance;
  result.ray_flags = state.ray_flags;
  result.tlas_build_generation = state.tlas_build_generation;
  result.blas_build_generation = state.blas_build_generation;
  std::memcpy(result.stack.entries, state.frontier_entries,
              sizeof(result.stack.entries));
  result.stack.stack_count = control.stack_count;
  result.stack.stack_top_ptr = control.stack_top_ptr;
  result.stack.lost = control.lost;
  result.stack.active_domain = control.active_domain;
  result.stack.cross_as = control.cross_as;
  result.boundary = state.boundary;
  result.transition = state.transition;
  result.parent_restore = state.parent_restore;
  return result;
}

status_kind validate_hot(const hot_hit_v1 &hot) {
  if (hot.valid > 1 ||
      !bytes_are_zero(hot.reserved_zero, sizeof(hot.reserved_zero)) ||
      (hot.valid != 0 && !std::isfinite(hot.hit_t)) ||
      (hot.valid == 0 && fp32_bits(hot.hit_t) != 0)) {
    return kStatusInvalidHotHit;
  }
  return kStatusOk;
}

status_kind validate_state(const persistent_state_v1 &state,
                           const request_control_v1 &control,
                           shared_layout::image_v1 *shared_image) {
  status_kind status = validate_request_control(control);
  if (status != kStatusOk) return status;
  status = validate_hot(state.committed_hot);
  if (status != kStatusOk) return status;
  const shared_layout::state_v1 compatibility =
      shared_state(state, control);
  const shared_layout::status_kind shared_status =
      shared_layout::encode_image(
          shared_layout::kPrivateLayoutProfileId,
          shared_layout::kGenRtBvhFormatProfileId, compatibility,
          shared_control(control), shared_image);
  return shared_status == shared_layout::kStatusOk
             ? kStatusOk
             : kStatusInvalidPersistentState;
}

void map_shared_layout_to_private352(
    const shared_layout::image_v1 &source, const hot_hit_v1 &hot,
    image_v1 *image) {
  std::memset(image->bytes, 0, sizeof(image->bytes));
  std::memcpy(image->bytes + kRayOffset,
              source.bytes + shared_layout::kMutableRayOffset, kSectorBytes);
  std::memcpy(image->bytes + kActiveAsOffset,
              source.bytes + shared_layout::kActiveAsContextOffset,
              kSectorBytes);
  std::memcpy(image->bytes + kCurrentInstanceHotHitOffset,
              source.bytes + shared_layout::kCurrentInstanceRefOffset, 20);
  image->bytes[kCurrentInstanceHotHitOffset + 24] = hot.valid;
  store_u32(image->bytes + kCurrentInstanceHotHitOffset + 28,
            fp32_bits(hot.hit_t));
  std::memcpy(image->bytes + kRayPolicyGenerationOffset,
              source.bytes + 0x08c, 12);
  std::memcpy(image->bytes + kFrontierEntriesOffset,
              source.bytes + shared_layout::kStackEntriesOffset,
              short_stack::kLogicalCapacity *
                  sizeof(short_stack::entry_v0));
  std::memcpy(image->bytes + kBoundaryTransitionOffset,
              source.bytes + shared_layout::kBoundaryTransitionOffset, 64);
  std::memcpy(image->bytes + kParentRestoreOffset,
              source.bytes + shared_layout::kParentRestoreOffset, 64);
}

void map_private352_to_shared_layout(
    const image_v1 &source, const request_control_v1 &control,
    shared_layout::image_v1 *image) {
  std::memset(image->bytes, 0, sizeof(image->bytes));
  std::memcpy(image->bytes + shared_layout::kMutableRayOffset,
              source.bytes + kRayOffset, kSectorBytes);
  std::memcpy(image->bytes + shared_layout::kActiveAsContextOffset,
              source.bytes + kActiveAsOffset, kSectorBytes);
  std::memcpy(image->bytes + shared_layout::kCurrentInstanceRefOffset,
              source.bytes + kCurrentInstanceHotHitOffset, 20);
  std::memcpy(image->bytes + 0x08c,
              source.bytes + kRayPolicyGenerationOffset, 12);
  image->bytes[shared_layout::kStackMetadataOffset + 0] =
      control.stack_count;
  image->bytes[shared_layout::kStackMetadataOffset + 1] =
      control.stack_top_ptr;
  image->bytes[shared_layout::kStackMetadataOffset + 2] = control.lost;
  image->bytes[shared_layout::kStackMetadataOffset + 3] =
      control.active_domain;
  std::memcpy(image->bytes + shared_layout::kStackEntriesOffset,
              source.bytes + kFrontierEntriesOffset,
              short_stack::kLogicalCapacity *
                  sizeof(short_stack::entry_v0));
  std::memcpy(image->bytes + shared_layout::kBoundaryTransitionOffset,
              source.bytes + kBoundaryTransitionOffset, 64);
  std::memcpy(image->bytes + shared_layout::kParentRestoreOffset,
              source.bytes + kParentRestoreOffset, 64);
}

void add_sector(read_plan_v1 *plan, uint8_t sector) {
  sector_read_v1 &read = plan->reads[plan->read_count++];
  read.sector_index = sector;
  read.slot_byte_offset = static_cast<uint16_t>(sector * kSectorBytes);
  read.byte_count = kSectorBytes;
}

void add_mask(read_plan_v1 *plan, uint16_t mask) {
  for (uint8_t sector = 0; sector < kSectorCount; ++sector) {
    if ((mask & (uint16_t{1} << sector)) != 0) add_sector(plan, sector);
  }
}

}  // namespace

uint8_t expected_entry_valid_mask(uint8_t stack_count,
                                  uint8_t stack_top_ptr) {
  if (stack_count > short_stack::kLogicalCapacity ||
      stack_top_ptr >= short_stack::kLogicalCapacity ||
      (stack_count == 0 && stack_top_ptr != 0)) {
    return 0xffu;
  }
  uint8_t mask = 0;
  for (uint8_t logical = 0; logical < stack_count; ++logical) {
    const uint8_t physical = static_cast<uint8_t>(
        (stack_top_ptr + logical) % short_stack::kLogicalCapacity);
    mask = static_cast<uint8_t>(mask | (uint8_t{1} << physical));
  }
  return mask;
}

status_kind validate_request_control(const request_control_v1 &control) {
  if (!bytes_are_zero(control.reserved_zero,
                      sizeof(control.reserved_zero)) ||
      control.request_identity == 0 || control.request_generation == 0 ||
      control.lifecycle_state < kLifecycleReady ||
      control.lifecycle_state > kLifecycleTerminal ||
      control.stack_count > short_stack::kLogicalCapacity ||
      control.stack_top_ptr >= short_stack::kLogicalCapacity ||
      (control.stack_count == 0 && control.stack_top_ptr != 0) ||
      control.entry_valid_mask !=
          expected_entry_valid_mask(control.stack_count,
                                    control.stack_top_ptr) ||
      control.lost > 1 || control.active_domain > short_stack::kDomainBlas ||
      control.cross_as > 1 ||
      control.cross_as !=
          (control.active_domain == short_stack::kDomainBlas ? 1 : 0) ||
      control.selected_slot_class > kSlotClassFrontierControl ||
      control.current_target_from_bootstrap > 1 ||
      control.current_target_valid > 1 ||
      (control.current_target_valid == 0 &&
       (control.selected_slot_class != kSlotClassInvalid ||
        control.current_target_from_bootstrap != 0 ||
        control.current_target_physical_index != 0)) ||
      (control.current_target_valid != 0 &&
       (control.selected_slot_class == kSlotClassInvalid ||
        control.selected_slot_class > kSlotClassFrontierControl ||
        (control.current_target_from_bootstrap == 0 &&
         (control.current_target_physical_index >=
              short_stack::kLogicalCapacity ||
          (control.entry_valid_mask &
           (uint8_t{1} << control.current_target_physical_index)) == 0)))) ||
      control.union_arm > shared_layout::kUnionArmTransition ||
      control.boundary_reason >
          shared_layout::kBoundaryReasonProceduralIntersection ||
      control.pending_parent_resume_valid > 1 ||
      control.parent_restore_valid > 1 ||
      control.recovery_target_inflight > 1) {
    return kStatusInvalidControl;
  }
  if (control.union_arm == shared_layout::kUnionArmBoundary) {
    if (control.boundary_reason == shared_layout::kBoundaryReasonNone ||
        control.pending_parent_resume_valid != 0) {
      return kStatusInvalidControl;
    }
  } else if (control.union_arm == shared_layout::kUnionArmTransition) {
    if (control.boundary_reason != shared_layout::kBoundaryReasonNone) {
      return kStatusInvalidControl;
    }
  } else if (control.boundary_reason !=
                 shared_layout::kBoundaryReasonNone ||
             control.pending_parent_resume_valid != 0) {
    return kStatusInvalidControl;
  }
  if (control.lifecycle_state == kLifecycleCommitWait &&
      control.commit_epoch == 0) {
    return kStatusInvalidControl;
  }
  return kStatusOk;
}

status_kind encode_image(uint32_t private_layout_profile_id,
                         uint32_t bvh_format_profile_id,
                         const persistent_state_v1 &state,
                         const request_control_v1 &control,
                         image_v1 *image) {
  if (image == NULL) return kStatusInvalidArgument;
  if (!supported_layout(private_layout_profile_id)) {
    return kStatusUnsupportedPrivateLayout;
  }
  if (bvh_format_profile_id != kGenRtBvhFormatProfileId) {
    return kStatusUnsupportedBvhProfile;
  }
  shared_layout::image_v1 compatibility = {};
  const status_kind status = validate_state(state, control, &compatibility);
  if (status != kStatusOk) return status;
  if (private_layout_profile_id == kInverseLayoutProfileId) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(state.inverse_direction[axis]) ||
          (control.parent_restore_valid &&
           !std::isfinite(state.parent_restore.inverse_direction[axis])))
        return kStatusInvalidPersistentState;
    }
  }
  map_shared_layout_to_private352(
      compatibility, state.committed_hot, image);
  if (private_layout_profile_id == kInverseLayoutProfileId) {
    // Functional payload copies only. Numerical consistency belongs to V/oracles.
    for (unsigned axis = 0; axis < 3; ++axis) {
      store_u32(image->bytes + kInverseOffset + 4 * axis,
                fp32_bits(state.inverse_direction[axis]));
      const unsigned offset = axis == 0 ? kParentInverseXOffset :
          kParentInverseYZOffset + 4 * (axis - 1);
      store_u32(image->bytes + offset, control.parent_restore_valid ?
                fp32_bits(state.parent_restore.inverse_direction[axis]) : 0);
    }
  }
  return kStatusOk;
}

status_kind decode_image(uint32_t private_layout_profile_id,
                         uint32_t bvh_format_profile_id,
                         const image_v1 &image,
                         const request_control_v1 &control,
                         persistent_state_v1 *state) {
  if (state == NULL) return kStatusInvalidArgument;
  if (!supported_layout(private_layout_profile_id)) {
    return kStatusUnsupportedPrivateLayout;
  }
  if (bvh_format_profile_id != kGenRtBvhFormatProfileId) {
    return kStatusUnsupportedBvhProfile;
  }
  status_kind status = validate_request_control(control);
  if (status != kStatusOk) return status;
  if (private_layout_profile_id == kPrivateLayoutProfileId &&
      (!bytes_are_zero(image.bytes + kCurrentInstanceHotHitOffset + 20, 4) ||
       !bytes_are_zero(image.bytes + kRayPolicyGenerationOffset + 12, 20))) {
    return kStatusInvalidReservedBits;
  }
  shared_layout::image_v1 compatibility = {};
  map_private352_to_shared_layout(image, control, &compatibility);
  shared_layout::state_v1 decoded = {};
  const shared_layout::status_kind shared_status =
      shared_layout::decode_image(
          shared_layout::kPrivateLayoutProfileId,
          shared_layout::kGenRtBvhFormatProfileId, compatibility,
          shared_control(control), &decoded);
  if (shared_status != shared_layout::kStatusOk) {
    return kStatusInvalidPersistentState;
  }
  persistent_state_v1 result = {};
  result.ray = decoded.ray;
  result.active_as = decoded.active_as;
  result.current_instance = decoded.current_instance;
  result.committed_hot.valid =
      image.bytes[kCurrentInstanceHotHitOffset + 24];
  std::memcpy(result.committed_hot.reserved_zero,
              image.bytes + kCurrentInstanceHotHitOffset + 25, 3);
  result.committed_hot.hit_t = fp32_value(
      load_u32(image.bytes + kCurrentInstanceHotHitOffset + 28));
  status = validate_hot(result.committed_hot);
  if (status != kStatusOk) return status;
  result.ray_flags = decoded.ray_flags;
  result.tlas_build_generation = decoded.tlas_build_generation;
  result.blas_build_generation = decoded.blas_build_generation;
  std::memcpy(result.frontier_entries, decoded.stack.entries,
              sizeof(result.frontier_entries));
  result.boundary = decoded.boundary;
  result.transition = decoded.transition;
  result.parent_restore = decoded.parent_restore;
  if (private_layout_profile_id == kInverseLayoutProfileId) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      result.inverse_direction[axis] = fp32_value(load_u32(
          image.bytes + kInverseOffset + 4 * axis));
      const unsigned offset = axis == 0 ? kParentInverseXOffset :
          kParentInverseYZOffset + 4 * (axis - 1);
      const uint32_t parent_bits = load_u32(image.bytes + offset);
      result.parent_restore.inverse_direction[axis] = fp32_value(parent_bits);
      if (!std::isfinite(result.inverse_direction[axis]) ||
          (control.parent_restore_valid ?
           !std::isfinite(result.parent_restore.inverse_direction[axis]) :
           parent_bits != 0)) return kStatusInvalidPersistentState;
    }
  }
  *state = result;
  return kStatusOk;
}

status_kind initialize_new_launch_image(
    uint32_t private_layout_profile_id,
    uint32_t bvh_format_profile_id, const launch_input_v1 &input,
    image_v1 *image, request_control_v1 *control,
    launch_write_plan_v1 *plan) {
  if (image == NULL || control == NULL || plan == NULL ||
      control->request_identity == 0 || control->request_generation == 0) {
    return kStatusInvalidArgument;
  }
  persistent_state_v1 initial = {};
  initial.ray = input.ray;
  std::memcpy(initial.inverse_direction, input.inverse_direction, sizeof(initial.inverse_direction));
  initial.active_as = input.tlas_context;
  initial.ray_flags = input.ray_flags;
  initial.tlas_build_generation = input.tlas_build_generation;
  request_control_v1 initial_control = *control;
  initial_control.lifecycle_state = kLifecycleReady;
  initial_control.stack_count = 0;
  initial_control.stack_top_ptr = 0;
  initial_control.entry_valid_mask = 0;
  initial_control.lost = 0;
  initial_control.active_domain = short_stack::kDomainTlas;
  initial_control.cross_as = 0;
  initial_control.selected_slot_class = kSlotClassInvalid;
  initial_control.current_target_from_bootstrap = 0;
  initial_control.current_target_physical_index = 0;
  initial_control.current_target_valid = 0;
  initial_control.union_arm = shared_layout::kUnionArmNone;
  initial_control.boundary_reason = shared_layout::kBoundaryReasonNone;
  initial_control.pending_parent_resume_valid = 0;
  initial_control.parent_restore_valid = 0;
  initial_control.recovery_target_inflight = 0;
  initial_control.commit_epoch = 0;
  std::memset(initial_control.reserved_zero, 0,
              sizeof(initial_control.reserved_zero));
  status_kind status = encode_image(private_layout_profile_id,
                                    bvh_format_profile_id, initial,
                                    initial_control, image);
  if (status != kStatusOk) return status;
  launch_write_plan_v1 result = {};
  result.write_count = kLaunchWriteCount;
  for (uint8_t sector = 0; sector < kLaunchWriteCount; ++sector) {
    sector_write_v1 &write = result.writes[sector];
    write.slot_byte_offset = static_cast<uint16_t>(sector * kSectorBytes);
    write.byte_count = kSectorBytes;
    write.byte_mask = kFullSectorMask;
    std::memcpy(write.payload, image->bytes + write.slot_byte_offset,
                kSectorBytes);
  }
  *control = initial_control;
  *plan = result;
  return kStatusOk;
}

status_kind make_read_plan(uint32_t private_layout_profile_id,
                           const read_request_v1 &request,
                           read_plan_v1 *plan) {
  if (plan == NULL || request.reserved_zero != 0 ||
      (request.frontier_sector_mask & ~0x7u) != 0 ||
      (request.optional_base_sector_mask & ~0x0fu) != 0) {
    return kStatusInvalidArgument;
  }
  if (!supported_layout(private_layout_profile_id)) {
    return kStatusUnsupportedPrivateLayout;
  }
  uint16_t mask = 0;
  switch (request.consumer) {
    case kConsumerNode:
      mask = static_cast<uint16_t>(
          (private_layout_profile_id == kInverseLayoutProfileId ? 0x00fu : 0x007u) |
          (static_cast<uint16_t>(request.frontier_sector_mask) << 4));
      break;
    case kConsumerPrimitive:
      mask = static_cast<uint16_t>(
          0x00fu |
          (static_cast<uint16_t>(request.frontier_sector_mask) << 4));
      break;
    case kConsumerInstance:
      // P2 is required even though the Instance datapath does not consume
      // current-instance fields: its hot committed-hit projection must stay
      // in the operation route carrier across a TLAS -> BLAS transition.
      mask = static_cast<uint16_t>(
          0x00fu |
          (static_cast<uint16_t>(request.frontier_sector_mask) << 4));
      break;
    case kConsumerFrontierControl:
      // Complex Stack validates and advances the persistent frontier, so it
      // also needs P3's ray policy and TLAS/BLAS generation authority.
      mask = static_cast<uint16_t>(0x00fu |
             (static_cast<uint16_t>(request.frontier_sector_mask) << 4));
      break;
    case kConsumerSoftwareResume:
      mask = static_cast<uint16_t>(0x184u |
             request.optional_base_sector_mask);
      break;
    case kConsumerTerminal:
      mask = 0x004u;
      break;
    case kConsumerCrossAs:
      mask = static_cast<uint16_t>(0x60fu |
             (static_cast<uint16_t>(request.frontier_sector_mask) << 4));
      break;
    default:
      return kStatusInvalidReadPlan;
  }
  read_plan_v1 result = {};
  result.private_layout_profile_id = private_layout_profile_id;
  result.consumer = request.consumer;
  add_mask(&result, mask);
  *plan = result;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusUnsupportedPrivateLayout: return "unsupported_private_layout";
    case kStatusUnsupportedBvhProfile: return "unsupported_bvh_profile";
    case kStatusInvalidControl: return "invalid_control";
    case kStatusInvalidHotHit: return "invalid_hot_hit";
    case kStatusInvalidPersistentState: return "invalid_persistent_state";
    case kStatusInvalidReservedBits: return "invalid_reserved_bits";
    case kStatusInvalidReadPlan: return "invalid_read_plan";
  }
  return "unknown";
}

}  // namespace private_state_352
}  // namespace v05
}  // namespace rtcore
