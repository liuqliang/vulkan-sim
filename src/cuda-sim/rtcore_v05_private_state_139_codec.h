#ifndef RTCORE_V05_PRIVATE_STATE_139_CODEC_H
#define RTCORE_V05_PRIVATE_STATE_139_CODEC_H

#include <cstddef>
#include <cstdint>

#include "rtcore_v05_short_stack_replay.h"

namespace rtcore {
namespace v05 {
namespace private_state_139 {

// Default-off Simulator candidate. These are logical payload widths; no C++
// struct layout or physical SRAM macro width is part of the format.
static const uint32_t kRequestCapacity = 256;
static const uint32_t kPrivateLayoutProfileId = 0x00050032u;
static const uint8_t kRayBytes = 51;
static const uint8_t kAsBytes = 8;
static const uint8_t kInstanceBytes = 20;
static const uint8_t kFrontierEntryBytes = 10;
static const uint8_t kFrontierBytes = 60;
static const uint16_t kLogicalBytes = 139;
static const uint64_t kMaximumAsBytes = uint64_t{1} << 38;

enum group_kind : uint8_t {
  kGroupRay = 0,
  kGroupAs,
  kGroupInstance,
  kGroupFrontier,
  kGroupCount,
};

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidMask,
  kStatusInvalidHotValid,
  kStatusInvalidFrontier,
  kStatusAsRange,
  kStatusSlotOccupied,
  kStatusOwnerMismatch,
  kStatusEpochReuse,
  kStatusPreparationNotReady,
};

struct ray_v1 {
  uint32_t origin_bits[3];
  uint32_t direction_bits[3];
  uint32_t inverse_direction_bits[3];
  uint32_t t_min_bits;
  uint32_t current_t_max_bits;
  uint32_t ray_flags;
  uint8_t cull_mask;
  uint8_t instance_policy;
  uint8_t hot_valid;
};

struct active_as_v1 {
  uint64_t device_base;
};

struct instance_v1 {
  uint64_t metadata_address;
  uint32_t instance_index;
  uint32_t custom_index;
  uint32_t sbt_contribution;
};

struct frontier_entry_v1 {
  uint32_t block_index;
  uint32_t near_t_bits;
  uint8_t payload_kind;
  uint8_t control;
};

struct row_v1 {
  ray_v1 ray;
  active_as_v1 active_as;
  instance_v1 instance;
  frontier_entry_v1 frontier[short_stack::kLogicalCapacity];
};

struct image_v1 {
  uint8_t ray[kRayBytes];
  uint8_t active_as[kAsBytes];
  uint8_t instance[kInstanceBytes];
  uint8_t frontier[kFrontierBytes];
};

// A logical owner map. The data arrays are separate to prevent a whole-row
// access from becoming an accidental API requirement. Epochs must increase on
// slot reuse; matching responses from an earlier owner are rejected.
// H: resident request binding, physically Control registers, NOT SRAM bytes.
// Shares the existing slot allocation lifetime through the final drained release.
// C++ padding and owner/epoch checks are V/M, not additional hardware fields.
struct control_binding_v1 {
  uint64_t as_base;       // H64: actual init / complete AS delta capture.
  uint8_t hot_valid;      // H2: committed-hit and current-instance validity.
  uint8_t prepared_valid; // H1: paired ray/inverse + 72-bit state committed.
};

struct prepared_ray_v1 {
  uint8_t bytes[9]; // H72; companion SRAM, outside the serialized Private139.
};

struct array_v1 {
  uint8_t control_bindings_enabled; // M: default-off topology selection.
  uint8_t unified_control_sram; // M: AS/hot live in the actual SRAM row, no FF mirror.
  uint8_t prepared_enabled; // M: Custom candidate only; no hardware mode bit.
  control_binding_v1 control[kRequestCapacity];
  prepared_ray_v1 prepared[kRequestCapacity];
  uint8_t ray[kRequestCapacity][kRayBytes];
  uint8_t active_as[kRequestCapacity][kAsBytes];
  uint8_t instance[kRequestCapacity][kInstanceBytes];
  uint8_t frontier[kRequestCapacity][kFrontierBytes];
  uint64_t owner[kRequestCapacity];
  uint64_t epoch[kRequestCapacity];
  uint8_t valid[kRequestCapacity];
};

status_kind encode_row(const row_v1 &row, uint8_t frontier_valid_mask,
                       image_v1 *image);
status_kind decode_row(const image_v1 &image, uint8_t frontier_valid_mask,
                       row_v1 *row);

// The existing checked 64-bit relative-offset entry is the migration source.
// The AS size is validated at the input boundary, including the object end.
status_kind compress_frontier_entry(const short_stack::entry_v0 &source,
                                    uint64_t as_size_bytes,
                                    frontier_entry_v1 *entry);
status_kind expand_frontier_entry(const frontier_entry_v1 &entry,
                                  uint64_t as_size_bytes,
                                  short_stack::entry_v0 *target);

status_kind install(array_v1 *array, uint32_t request_index, uint64_t owner,
                    uint64_t epoch, const image_v1 &image,
                    uint8_t frontier_valid_mask);
// Capture from an accepted producer delta, never reconstruct from SRAM.
status_kind capture_control(array_v1 *array, uint32_t request_index,
                            uint64_t owner, uint64_t epoch,
                            const image_v1 &image, bool hot_write, bool as_write);
status_kind read_control(const array_v1 &array, uint32_t request_index,
                         uint64_t owner, uint64_t epoch,
                         control_binding_v1 *binding);
status_kind release(array_v1 *array, uint32_t request_index, uint64_t owner,
                    uint64_t epoch);
status_kind read_group(const array_v1 &array, uint32_t request_index,
                       uint64_t owner, uint64_t epoch, group_kind group,
                       uint8_t *bytes, size_t byte_capacity);
status_kind write_group(array_v1 *array, uint32_t request_index,
                        uint64_t owner, uint64_t epoch, group_kind group,
                        const uint8_t *bytes, size_t byte_count,
                        uint16_t ray_field_mask = 0x1ffu,
                        const prepared_ray_v1 *prepared = nullptr);
// These are functional storage operations, NOT additional SRAM accesses.
// Call only at the existing bank grant/return boundary. A companion write is
// legal only with all origin/direction/inverse fields (mask bits 0..2). The
// same write completion publishes prepared_valid before the existing RC ACK.
// tMax/policy writes preserve preparation; ray writes without a companion
// invalidate it even when the new data happens to have identical bits.
status_kind read_prepared(const array_v1 &array, uint32_t request_index,
                         uint64_t owner, uint64_t epoch,
                         prepared_ray_v1 *prepared);
status_kind invalidate_prepared(array_v1 *array, uint32_t request_index,
                               uint64_t owner, uint64_t epoch);
size_t group_bytes(group_kind group);
const char *status_name(status_kind status);

static_assert(sizeof(image_v1) == kLogicalBytes,
              "Private139 logical payload changed");
static_assert(sizeof(prepared_ray_v1) == 9,
              "Custom preparation must remain 72 functional bits");
static_assert(kFrontierEntryBytes * short_stack::kLogicalCapacity ==
                  kFrontierBytes,
              "Private139 frontier capacity changed");
static_assert(kLogicalBytes * kRequestCapacity == 35584,
              "Private139 total logical capacity changed");

}  // namespace private_state_139
}  // namespace v05
}  // namespace rtcore

#endif
