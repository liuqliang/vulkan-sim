#ifndef RTCORE_V05_CONTEXT_480_CODEC_H
#define RTCORE_V05_CONTEXT_480_CODEC_H

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace rtcore {
namespace v05 {
namespace context_480 {

// Default-off Simulator candidate. Offsets are from the detached Context
// implementation contract; the 64B warp prefix is not part of a lane image.
static const uint32_t kWarpBytes = 64;
static const uint32_t kLaneBytes = 480;
static const uint32_t kLaneCount = 32;
static const uint32_t kTaskBytes = kWarpBytes + kLaneCount * kLaneBytes;
// Candidate physical placement; lane payload/codec image remains 480B.
// Configuration metadata only: never serialized as a hardware field.
inline bool aligned_layout() {
  static const bool enabled = [] {
    const char *v = std::getenv("VULKAN_SIM_RTCORE_CONTEXT512_LAYOUT");
    return v && std::strcmp(v, "1") == 0;
  }();
  return enabled;
}
inline uint32_t lane_stride() { return aligned_layout() ? 512 : kLaneBytes; }
inline uint32_t warp_prefix() { return aligned_layout() ? 0 : kWarpBytes; }
inline uint32_t task_stride() { return warp_prefix() + kLaneCount * lane_stride(); }
inline uint32_t task_alignment() { return aligned_layout() ? 128 : 64; }
static const uint32_t kSectorBytes = 32;
static const uint32_t kSectorCount = kLaneBytes / kSectorBytes;
static const uint32_t kMaxRegionTransactions = 6;
static const uint16_t kSoftwareOffset = 0;
static const uint16_t kBOffset = 32;
static const uint16_t kCOffset = 128;
static const uint16_t kTOffset = 192;
static const uint16_t kEOffset = 384;
static const uint16_t kROffset = 448;
// Context-only SM/RT exchange. Low three bits describe committed payload;
// the next four describe the most recently published shader return.
static const uint32_t kCommittedFieldsMask = 0x07u;
static const uint32_t kCommittedChanged = 0x08u;
static const uint32_t kAcceptCandidate = 0x10u;
static const uint32_t kAcceptReport = 0x20u;
static const uint32_t kTerminateSearch = 0x40u;
static const uint32_t kContextControlMask = 0x7fu;

inline bool valid_committed_control(uint32_t value) {
  const uint32_t fields = value & kCommittedFieldsMask;
  return !(value & ~kContextControlMask) &&
         (fields == 0 || fields == 3 || fields == 7) &&
         (!(value & kCommittedChanged) || (fields & 1u));
}

enum region_kind : uint8_t { kB = 0, kC, kT, kE, kR };
enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidControl,
  kStatusInvalidReserved,
  kStatusUnsupportedEndian,
};

#pragma pack(push, 1)
struct input_b_v1 {
  float origin[3];
  float direction[3];
  float t_min;
  float t_max;
  uint32_t ray_flags;
  uint8_t cull_mask;
  uint8_t as_format;
  uint8_t reserved_zero0[2];
  uint64_t tlas_base;
  uint32_t root_block_index;
  uint32_t sbt_record_offset;
  uint32_t sbt_record_stride;
  uint32_t miss_index;
  uint64_t payload_base;
  uint32_t payload_bytes;
  // Computed by the SM when it publishes Context B. RTcore consumes these
  // bits directly for the world/TLAS ray and never recomputes them.
  float inverse_direction[3];
  uint8_t reserved_zero1[8];
};

struct committed_c_v1 {
  uint32_t valid_fields;
  uint32_t hit_kind;
  float hit_t;
  uint32_t primitive_index;
  uint32_t geometry_index;
  uint32_t instance_index;
  uint32_t instance_custom_index;
  uint32_t instance_sbt_contribution;
  uint64_t instance_metadata_base;
  uint32_t attributes[4];
  // Simulator-only, default-off extension: the detached field map marks
  // these eight bytes reserved. V0.5 terminal publication needs the metadata
  // to reconstruct its full committed-hit projection without a free oracle.
  uint8_t geometry_type;
  uint8_t attribute_word_count;
  uint8_t attribute_location;
  uint8_t attribute_format;
  uint32_t policy_flags;
};

struct checkpoint_t_v1 {
  uint8_t stack_count;
  uint8_t stack_top;
  uint8_t entry_valid_mask;
  uint8_t state_flags;
  uint8_t resume_kind;
  uint8_t instance_policy;
  uint8_t selected_slot_class;
  uint8_t reserved_zero0;
  float origin[3];
  float direction[3];
  float inverse_direction[3];
  float t_min;
  float current_t_max;
  uint8_t reserved_zero1[4];
  uint64_t active_as_base;
  uint64_t instance_metadata_base;
  uint32_t instance_index;
  uint32_t instance_custom_index;
  uint32_t instance_sbt_contribution;
  uint8_t reserved_zero2[4];
  uint8_t frontier_entries[60];
  uint8_t selected_entry[10];
  uint8_t pending_parent_entry[10];
  uint64_t primitive_leaf_base;
  uint64_t primitive_remaining_mask;
  uint8_t reserved_zero3[8];
};

struct event_e_v1 {
  uint32_t event_kind;
  uint32_t valid_fields;
  float candidate_t;
  uint32_t primitive_index;
  uint32_t geometry_index;
  uint32_t instance_index;
  uint32_t instance_custom_index;
  uint32_t instance_sbt_contribution;
  uint64_t instance_metadata_base;
  uint32_t instance_policy;
  uint32_t geometry_flags;
  uint32_t attributes[4];
};

struct return_r_v1 {
  float current_t_max;
  uint32_t valid_fields;
  uint8_t reserved_zero[24];
};

struct root_v1 {
  uint64_t launch_linear_base;
  uint32_t member_mask;
  uint32_t permanent_done_mask;
  uint64_t object_base;
  uint32_t object_capacity;
  uint32_t fault_code;
};

struct call_v1 {
  uint8_t call_kind;
  uint8_t dispatch_phase;
  uint8_t reserved_zero0[2];
  uint32_t call_mask;
  uint32_t terminal_mask;
  uint32_t shader_done_mask;
  uint32_t object_layer;
  uint8_t reserved_zero1[12];
};
#pragma pack(pop)

struct alignas(64) task_image_v1 {
  uint8_t bytes[kTaskBytes];
};

// One mask per physical 32B sector. Mask bits name bytes that are semantically
// needed; a nonzero mask also identifies the sector transaction to issue.
struct access_plan_v1 {
  uint32_t byte_masks[kSectorCount];
  uint16_t useful_bytes;
  uint8_t sector_count;
};

struct sector_transaction_v1 {
  uint64_t aligned_32b_address;
  uint32_t byte_mask;
  uint8_t payload[kSectorBytes];
};

struct transaction_plan_v1 {
  sector_transaction_v1 transactions[kMaxRegionTransactions];
  uint16_t useful_bytes;
  uint8_t count;
};

uint64_t lane_address(uint64_t task_base, uint8_t lane);
status_kind make_read_plan(region_kind region, uint32_t valid_fields,
                           uint8_t state_flags, uint8_t entry_valid_mask,
                           access_plan_v1 *plan);
status_kind make_write_plan(region_kind region, uint32_t valid_fields,
                            uint8_t state_flags, uint8_t entry_valid_mask,
                            access_plan_v1 *plan);
status_kind write_region(task_image_v1 *image, uint8_t lane,
                         region_kind region, const void *record,
                         size_t record_bytes);
status_kind read_region(const task_image_v1 &image, uint8_t lane,
                        region_kind region, void *record,
                        size_t record_bytes);
// Translate a sparse field plan to bounded 32B Global memory transactions.
// The caller owns issue/ACK timing and may only expose written state after
// every transaction in the plan commits for the same request and epoch.
status_kind make_read_transactions(uint64_t task_base, uint8_t lane,
                                   region_kind region,
                                   uint32_t valid_fields,
                                   uint8_t state_flags,
                                   uint8_t entry_valid_mask,
                                   transaction_plan_v1 *output);
status_kind make_write_transactions(uint64_t task_base, uint8_t lane,
                                    region_kind region, const void *record,
                                    size_t record_bytes,
                                    transaction_plan_v1 *output);
// Resident candidate: the original Private Stack remains authoritative. The
// checkpoint retains true Control fields but never transfers T[88,148).
status_kind make_resident_t_read_transactions(uint64_t task_base, uint8_t lane,
                                             transaction_plan_v1 *output);
status_kind make_resident_t_write_transactions(uint64_t task_base, uint8_t lane,
                                              const checkpoint_t_v1 &record,
                                              transaction_plan_v1 *output);

static_assert(sizeof(float) == 4, "Context480 needs IEEE-754 binary32");
static_assert(sizeof(input_b_v1) == 96, "Context480 B layout drift");
static_assert(sizeof(committed_c_v1) == 64, "Context480 C layout drift");
static_assert(sizeof(checkpoint_t_v1) == 192, "Context480 T layout drift");
static_assert(sizeof(event_e_v1) == 64, "Context480 E layout drift");
static_assert(sizeof(return_r_v1) == 32, "Context480 R layout drift");
static_assert(sizeof(root_v1) == 32, "Context480 root layout drift");
static_assert(sizeof(call_v1) == 32, "Context480 call layout drift");
static_assert(sizeof(task_image_v1) == kTaskBytes,
              "Context480 task image drift");
static_assert(offsetof(input_b_v1, tlas_base) == 40,
              "Context480 B TLAS offset drift");
static_assert(offsetof(input_b_v1, inverse_direction) == 76,
              "Context480 B inverse-direction offset drift");
static_assert(offsetof(committed_c_v1, instance_metadata_base) == 32,
              "Context480 C instance offset drift");
static_assert(offsetof(committed_c_v1, geometry_type) == 56 &&
                  offsetof(committed_c_v1, policy_flags) == 60,
              "Context480 C experimental metadata offset drift");
static_assert(offsetof(checkpoint_t_v1, frontier_entries) == 88 &&
                  offsetof(checkpoint_t_v1, primitive_leaf_base) == 168,
              "Context480 T frontier offset drift");

}  // namespace context_480
}  // namespace v05
}  // namespace rtcore

#endif
