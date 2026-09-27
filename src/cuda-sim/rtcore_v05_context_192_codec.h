#ifndef RTCORE_V05_CONTEXT_192_CODEC_H
#define RTCORE_V05_CONTEXT_192_CODEC_H

#include <cstdint>

#include "rtcore_v05_typed_stack_kernel.h"

namespace rtcore {
namespace v05 {
namespace context_192 {

static const uint32_t kContextLayoutProfileId = 0x00050021u;
static const uint8_t kLayoutRevision = 1;
static const uint32_t kContextBytes = 192;
static const uint32_t kContextAlignmentBytes = 64;
static const uint32_t kLineBytes = 64;
static const uint16_t kHeaderOffset = 0x000;
static const uint16_t kPayloadOffset = 0x040;
static const uint16_t kCommittedHitOffset = 0x080;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusUnsupportedLayout,
  kStatusInvalidHeader,
  kStatusInvalidPayload,
  kStatusInvalidCommittedHit,
  kStatusInvalidReservedBits,
};

enum lifecycle_state_kind : uint8_t {
  kLifecycleInvalid = 0,
  kLifecycleReady = 1,
  kLifecyclePaused = 2,
  kLifecycleTerminal = 3,
  kLifecycleRetired = 4,
};

enum valid_flag_kind : uint8_t {
  kPayloadValid = 1u << 0,
  kCommittedHitPublished = 1u << 1,
};

struct header_v1 {
  uint8_t lifecycle_state;
  uint8_t valid_flags;
  uint16_t reserved_zero;
  uint32_t commit_epoch;
  uint32_t context_generation;
  uint32_t reserved_zero1;
};

struct ray_payload_v1 {
  float origin[3];
  float direction[3];
  float t_min;
  float t_max;
  uint64_t traversable_reference;
  uint32_t ray_flags;
  uint32_t cull_mask;
  uint32_t sbt_record_offset;
  uint32_t sbt_record_stride;
  uint32_t miss_index;
  uint32_t reserved_zero;
};

struct state_v1 {
  header_v1 header;
  ray_payload_v1 payload;
  rtcore::v05::typed_stack::committed_hit_projection_v0 committed_hit;
};

struct alignas(kContextAlignmentBytes) image_v1 {
  uint8_t bytes[kContextBytes];
};

struct line_write_v1 {
  uint16_t context_byte_offset;
  uint16_t byte_count;
  uint8_t payload[kLineBytes];
};

struct initialize_plan_v1 {
  uint8_t write_count;
  uint8_t reserved_zero[7];
  line_write_v1 writes[2];
};

struct committed_hit_plan_v1 {
  uint8_t write_count;
  uint8_t reserved_zero[7];
  line_write_v1 writes[2];
};

status_kind encode_image(uint32_t layout_profile_id,
                         const state_v1 &state, image_v1 *image);
status_kind decode_image(uint32_t layout_profile_id,
                         const image_v1 &image, state_v1 *state);

// Decode the immutable public input line without requiring mutable header or
// committed-hit lines. This is used by a timed traversal restore read.
status_kind decode_payload_line(const uint8_t bytes[kLineBytes],
                                ray_payload_v1 *payload);

// Terminal publication consumes only the independently committed header and
// committed-hit lines. Traversal restore may reread the immutable payload
// through its separately identified Memory Unit transaction.
status_kind decode_terminal_projection(
    uint32_t layout_profile_id, const uint8_t header_line[kLineBytes],
    const uint8_t committed_hit_line[kLineBytes],
    uint32_t expected_context_generation, uint8_t terminal_hit,
    rtcore::v05::typed_stack::committed_hit_projection_v0 *hit);

status_kind initialize_new_context(uint32_t layout_profile_id,
                                   const ray_payload_v1 &payload,
                                   uint32_t context_generation,
                                   image_v1 *image,
                                   initialize_plan_v1 *plan);

status_kind stage_committed_hit(
    uint32_t layout_profile_id, const image_v1 &current,
    const rtcore::v05::typed_stack::committed_hit_projection_v0 &hit,
    uint32_t commit_epoch, image_v1 *next,
    committed_hit_plan_v1 *plan);

const char *status_name(status_kind status);

static_assert(sizeof(header_v1) == 16,
              "Context192 logical header fields changed");
static_assert(sizeof(ray_payload_v1) == kLineBytes,
              "Context192 payload must occupy one 64B line");
static_assert(sizeof(image_v1) == kContextBytes,
              "Context192 image size changed");
static_assert(alignof(image_v1) == kContextAlignmentBytes,
              "Context192 image alignment changed");
static_assert(sizeof(rtcore::v05::typed_stack::committed_hit_projection_v0) ==
                  kLineBytes,
              "Context192 committed-hit semantic record changed");

}  // namespace context_192
}  // namespace v05
}  // namespace rtcore

#endif
