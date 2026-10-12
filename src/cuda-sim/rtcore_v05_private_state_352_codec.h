#ifndef RTCORE_V05_PRIVATE_STATE_352_CODEC_H
#define RTCORE_V05_PRIVATE_STATE_352_CODEC_H

#include <cstddef>
#include <cstdint>
#include "rtcore_simulator_profile.h"

#include "rtcore_v05_private_state_384_codec.h"

namespace rtcore {
namespace v05 {
namespace private_state_352 {

namespace shared_layout = rtcore::v05::private_state_384;
namespace short_stack = rtcore::v05::short_stack;

static const uint32_t kPrivateLayoutProfileId = 0x00050031u;
// Explicit default-off candidate encoding. Not a replacement for the old ABI.
static const uint32_t kInverseLayoutProfileId = 0x80050031u;
inline uint32_t runtime_layout_profile_id() {
  return simulator_profile::shared_inverse_enabled() ? kInverseLayoutProfileId : kPrivateLayoutProfileId;
}
inline bool supported_layout(uint32_t id) {
  return id == kPrivateLayoutProfileId || id == kInverseLayoutProfileId;
}
static const uint16_t kInverseOffset = 0x06c;
static const uint16_t kParentInverseXOffset = 0x054;
static const uint16_t kParentInverseYZOffset = 0x078;
static const uint32_t kGenRtBvhFormatProfileId =
    shared_layout::kGenRtBvhFormatProfileId;
static const uint32_t kSlotBytes = 352;
static const uint32_t kSlotAlignmentBytes = 32;
static const uint32_t kSectorBytes = 32;
static const uint8_t kSectorCount = 11;
static const uint8_t kLaunchWriteCount = 4;

static const uint16_t kRayOffset = 0x000;
static const uint16_t kActiveAsOffset = 0x020;
static const uint16_t kCurrentInstanceHotHitOffset = 0x040;
static const uint16_t kRayPolicyGenerationOffset = 0x060;
static const uint16_t kFrontierEntriesOffset = 0x080;
static const uint16_t kBoundaryTransitionOffset = 0x0e0;
static const uint16_t kParentRestoreOffset = 0x120;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusUnsupportedPrivateLayout,
  kStatusUnsupportedBvhProfile,
  kStatusInvalidControl,
  kStatusInvalidHotHit,
  kStatusInvalidPersistentState,
  kStatusInvalidReservedBits,
  kStatusInvalidReadPlan,
};

enum lifecycle_state_kind : uint8_t {
  kLifecycleInvalid = 0,
  kLifecycleReady = 1,
  kLifecycleOperandWait = 2,
  kLifecycleExecuting = 3,
  kLifecycleCommitWait = 4,
  kLifecyclePaused = 5,
  kLifecycleTerminal = 6,
};

enum slot_class_kind : uint8_t {
  kSlotClassInvalid = 0,
  kSlotClassNode = 1,
  kSlotClassPrimitive = 2,
  kSlotClassInstance = 3,
  kSlotClassFrontierControl = 4,
};

struct hot_hit_v1 {
  uint8_t valid;
  uint8_t reserved_zero[3];
  float hit_t;
};

// Persistent stack entries remain in Shared.  All narrow ownership and
// validity metadata lives here in RequestControl, never in the 352B image.
struct request_control_v1 {
  uint32_t request_identity;
  uint32_t request_generation;
  uint32_t producer_operation_seq;
  uint32_t commit_epoch;
  uint8_t lifecycle_state;
  uint8_t stack_count;
  uint8_t stack_top_ptr;
  uint8_t entry_valid_mask;
  uint8_t lost;
  uint8_t active_domain;
  uint8_t cross_as;
  uint8_t selected_slot_class;
  // The currently published target is either the admission bootstrap root or
  // a physical frontier entry.  Bootstrap is the only ordinary target that
  // does not pop P4-P6: those sectors are intentionally not initialized by
  // the four-sector SM launch sequence.
  uint8_t current_target_from_bootstrap;
  uint8_t current_target_physical_index;
  uint8_t current_target_valid;
  uint8_t union_arm;
  uint8_t boundary_reason;
  uint8_t pending_parent_resume_valid;
  uint8_t parent_restore_valid;
  uint8_t recovery_target_inflight;
  uint8_t reserved_zero[3];
};

struct persistent_state_v1 {
  float inverse_direction[3]; // H: candidate Shared bytes, never decoder-generated.
  shared_layout::ray_v1 ray;
  shared_layout::as_context_v1 active_as;
  shared_layout::current_instance_v1 current_instance;
  hot_hit_v1 committed_hot;
  uint32_t ray_flags;
  uint32_t tlas_build_generation;
  uint32_t blas_build_generation;
  short_stack::entry_v0 frontier_entries[short_stack::kLogicalCapacity];
  shared_layout::boundary_state_v1 boundary;
  shared_layout::transition_state_v1 transition;
  shared_layout::parent_restore_state_v1 parent_restore;
};

struct alignas(kSlotAlignmentBytes) image_v1 {
  uint8_t bytes[kSlotBytes];
};

struct sector_write_v1 {
  uint16_t slot_byte_offset;
  uint16_t byte_count;
  uint32_t byte_mask;
  uint8_t payload[kSectorBytes];
};

struct launch_write_plan_v1 {
  uint8_t write_count;
  uint8_t reserved_zero[7];
  sector_write_v1 writes[kLaunchWriteCount];
};

struct launch_input_v1 {
  float inverse_direction[3]; // Supplied by initialization arithmetic.
  shared_layout::ray_v1 ray;
  shared_layout::as_context_v1 tlas_context;
  uint32_t ray_flags;
  uint32_t tlas_build_generation;
};

enum consumer_kind : uint8_t {
  kConsumerInvalid = 0,
  kConsumerNode,
  kConsumerPrimitive,
  kConsumerInstance,
  kConsumerFrontierControl,
  kConsumerSoftwareResume,
  kConsumerTerminal,
  kConsumerCrossAs,
};

struct read_request_v1 {
  uint8_t consumer;
  uint8_t frontier_sector_mask;
  uint8_t optional_base_sector_mask;
  uint8_t reserved_zero;
};

struct sector_read_v1 {
  uint8_t sector_index;
  uint8_t reserved_zero;
  uint16_t slot_byte_offset;
  uint16_t byte_count;
  uint16_t reserved_zero1;
};

struct read_plan_v1 {
  uint32_t private_layout_profile_id;
  uint8_t consumer;
  uint8_t read_count;
  uint8_t reserved_zero[2];
  sector_read_v1 reads[kSectorCount];
};

status_kind validate_request_control(const request_control_v1 &control);

status_kind encode_image(uint32_t private_layout_profile_id,
                         uint32_t bvh_format_profile_id,
                         const persistent_state_v1 &state,
                         const request_control_v1 &control,
                         image_v1 *image);

status_kind decode_image(uint32_t private_layout_profile_id,
                         uint32_t bvh_format_profile_id,
                         const image_v1 &image,
                         const request_control_v1 &control,
                         persistent_state_v1 *state);

status_kind initialize_new_launch_image(
    uint32_t private_layout_profile_id,
    uint32_t bvh_format_profile_id, const launch_input_v1 &input,
    image_v1 *image, request_control_v1 *control,
    launch_write_plan_v1 *plan);

status_kind make_read_plan(uint32_t private_layout_profile_id,
                           const read_request_v1 &request,
                           read_plan_v1 *plan);

uint8_t expected_entry_valid_mask(uint8_t stack_count,
                                  uint8_t stack_top_ptr);
const char *status_name(status_kind status);

static_assert(sizeof(hot_hit_v1) == 8,
              "Private352 hot hit must remain 8 bytes");
static_assert(sizeof(image_v1) == kSlotBytes,
              "Private352 image size changed");
static_assert(alignof(image_v1) == kSlotAlignmentBytes,
              "Private352 image alignment changed");
static_assert(sizeof(short_stack::entry_v0) == 16,
              "Private352 frontier entry size changed");
static_assert(kFrontierEntriesOffset +
                      short_stack::kLogicalCapacity *
                          sizeof(short_stack::entry_v0) ==
                  kBoundaryTransitionOffset,
              "Private352 frontier range changed");
static_assert(kParentRestoreOffset + 2 * kSectorBytes == kSlotBytes,
              "Private352 parent restore range changed");

}  // namespace private_state_352
}  // namespace v05
}  // namespace rtcore

#endif
