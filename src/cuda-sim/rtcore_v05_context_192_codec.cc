#include "rtcore_v05_context_192_codec.h"

#include <cmath>
#include <cstring>

namespace rtcore {
namespace v05 {
namespace context_192 {
namespace {

static const uint32_t kHeaderDefinedMask = 0x00ffffffu;
static const uint32_t kCommittedPolicyMask = 0x1u;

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

void store_u64(uint8_t *bytes, uint64_t value) {
  for (unsigned index = 0; index < 8; ++index) {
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

uint64_t load_u64(const uint8_t *bytes) {
  uint64_t value = 0;
  for (unsigned index = 0; index < 8; ++index) {
    value |= static_cast<uint64_t>(bytes[index]) << (8 * index);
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

status_kind validate_header(const header_v1 &header) {
  if (header.lifecycle_state < kLifecycleReady ||
      header.lifecycle_state > kLifecycleRetired ||
      (header.valid_flags & ~(kPayloadValid | kCommittedHitPublished)) != 0 ||
      (header.valid_flags & kPayloadValid) == 0 ||
      header.reserved_zero != 0 || header.reserved_zero1 != 0 ||
      header.context_generation == 0 ||
      ((header.valid_flags & kCommittedHitPublished) == 0 &&
       header.commit_epoch != 0)) {
    return kStatusInvalidHeader;
  }
  return kStatusOk;
}

status_kind validate_payload(const ray_payload_v1 &payload) {
  for (unsigned axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(payload.origin[axis]) ||
        !std::isfinite(payload.direction[axis])) {
      return kStatusInvalidPayload;
    }
  }
  if (!std::isfinite(payload.t_min) || !std::isfinite(payload.t_max) ||
      payload.t_min > payload.t_max || payload.traversable_reference == 0 ||
      (payload.cull_mask & 0xffffff00u) != 0 ||
      payload.reserved_zero != 0) {
    return kStatusInvalidPayload;
  }
  return kStatusOk;
}

uint32_t pack_hit_control(
    const rtcore::v05::typed_stack::committed_hit_projection_v0 &hit) {
  return static_cast<uint32_t>(hit.valid) |
         static_cast<uint32_t>(hit.geometry_type) << 1 |
         static_cast<uint32_t>(hit.hit_kind) << 8 |
         static_cast<uint32_t>(hit.attribute_word_count) << 16 |
         static_cast<uint32_t>(hit.attribute_location) << 24 |
         static_cast<uint32_t>(hit.attribute_format) << 26;
}

status_kind validate_hit(
    const rtcore::v05::typed_stack::committed_hit_projection_v0 &hit,
    bool published) {
  typedef rtcore::v05::typed_stack::committed_hit_projection_v0 hit_v0;
  if (!bytes_are_zero(hit.reserved_zero0, sizeof(hit.reserved_zero0)) ||
      hit.reserved_zero1 != 0 || hit.valid > 1 || hit.geometry_type > 2 ||
      hit.attribute_word_count > 4 || hit.attribute_location > 2 ||
      hit.attribute_format > 2 ||
      (hit.policy_flags & ~kCommittedPolicyMask) != 0 ||
      (hit.instance_sbt_contribution & 0xff000000u) != 0) {
    return kStatusInvalidCommittedHit;
  }
  if (!published) {
    const hit_v0 zero = {};
    return std::memcmp(&hit, &zero, sizeof(hit)) == 0
               ? kStatusOk
               : kStatusInvalidCommittedHit;
  }
  if (hit.valid != 1 || !std::isfinite(hit.hit_t) ||
      hit.instance_metadata_ref == 0 || hit.geometry_type == 0) {
    return kStatusInvalidCommittedHit;
  }
  return kStatusOk;
}

void encode_payload(uint8_t *bytes, const ray_payload_v1 &payload) {
  for (unsigned axis = 0; axis < 3; ++axis) {
    store_u32(bytes + axis * 4, fp32_bits(payload.origin[axis]));
    store_u32(bytes + 12 + axis * 4, fp32_bits(payload.direction[axis]));
  }
  store_u32(bytes + 24, fp32_bits(payload.t_min));
  store_u32(bytes + 28, fp32_bits(payload.t_max));
  store_u64(bytes + 32, payload.traversable_reference);
  store_u32(bytes + 40, payload.ray_flags);
  store_u32(bytes + 44, payload.cull_mask);
  store_u32(bytes + 48, payload.sbt_record_offset);
  store_u32(bytes + 52, payload.sbt_record_stride);
  store_u32(bytes + 56, payload.miss_index);
  store_u32(bytes + 60, 0);
}

void decode_payload(const uint8_t *bytes, ray_payload_v1 *payload) {
  for (unsigned axis = 0; axis < 3; ++axis) {
    payload->origin[axis] = fp32_value(load_u32(bytes + axis * 4));
    payload->direction[axis] = fp32_value(load_u32(bytes + 12 + axis * 4));
  }
  payload->t_min = fp32_value(load_u32(bytes + 24));
  payload->t_max = fp32_value(load_u32(bytes + 28));
  payload->traversable_reference = load_u64(bytes + 32);
  payload->ray_flags = load_u32(bytes + 40);
  payload->cull_mask = load_u32(bytes + 44);
  payload->sbt_record_offset = load_u32(bytes + 48);
  payload->sbt_record_stride = load_u32(bytes + 52);
  payload->miss_index = load_u32(bytes + 56);
  payload->reserved_zero = load_u32(bytes + 60);
}

void encode_hit(
    uint8_t *bytes,
    const rtcore::v05::typed_stack::committed_hit_projection_v0 &hit) {
  store_u32(bytes + 0, pack_hit_control(hit));
  store_u32(bytes + 4, fp32_bits(hit.hit_t));
  store_u32(bytes + 8, hit.policy_flags);
  store_u64(bytes + 12, hit.instance_metadata_ref);
  store_u32(bytes + 20, hit.primitive_index);
  store_u32(bytes + 24, hit.geometry_index);
  store_u32(bytes + 28, hit.instance_index);
  store_u32(bytes + 32, hit.instance_custom_index);
  store_u32(bytes + 36, hit.instance_sbt_contribution);
  for (unsigned word = 0; word < 4; ++word) {
    store_u32(bytes + 40 + word * 4, hit.inline_attributes[word]);
  }
}

status_kind decode_hit(
    const uint8_t *bytes,
    rtcore::v05::typed_stack::committed_hit_projection_v0 *hit) {
  const uint32_t packed = load_u32(bytes);
  static const uint32_t kDefinedMask =
      0x00000001u | 0x00000006u | 0x0000ff00u |
      0x00070000u | 0x03000000u | 0x1c000000u;
  if ((packed & ~kDefinedMask) != 0) return kStatusInvalidReservedBits;
  hit->valid = static_cast<uint8_t>(packed & 0x1u);
  hit->geometry_type = static_cast<uint8_t>((packed >> 1) & 0x3u);
  hit->hit_kind = static_cast<uint8_t>((packed >> 8) & 0xffu);
  hit->attribute_word_count = static_cast<uint8_t>((packed >> 16) & 0x7u);
  hit->attribute_location = static_cast<uint8_t>((packed >> 24) & 0x3u);
  hit->attribute_format = static_cast<uint8_t>((packed >> 26) & 0x7u);
  hit->hit_t = fp32_value(load_u32(bytes + 4));
  hit->policy_flags = load_u32(bytes + 8);
  hit->instance_metadata_ref = load_u64(bytes + 12);
  hit->primitive_index = load_u32(bytes + 20);
  hit->geometry_index = load_u32(bytes + 24);
  hit->instance_index = load_u32(bytes + 28);
  hit->instance_custom_index = load_u32(bytes + 32);
  hit->instance_sbt_contribution = load_u32(bytes + 36);
  for (unsigned word = 0; word < 4; ++word) {
    hit->inline_attributes[word] = load_u32(bytes + 40 + word * 4);
  }
  return bytes_are_zero(bytes + 56, 8) ? kStatusOk
                                        : kStatusInvalidReservedBits;
}

}  // namespace

status_kind decode_payload_line(const uint8_t bytes[kLineBytes],
                                ray_payload_v1 *payload) {
  if (bytes == NULL || payload == NULL) return kStatusInvalidArgument;
  ray_payload_v1 decoded = {};
  decode_payload(bytes, &decoded);
  const status_kind status = validate_payload(decoded);
  if (status != kStatusOk) return status;
  *payload = decoded;
  return kStatusOk;
}

status_kind encode_image(uint32_t layout_profile_id,
                         const state_v1 &state, image_v1 *image) {
  if (image == NULL) return kStatusInvalidArgument;
  if (layout_profile_id != kContextLayoutProfileId) {
    return kStatusUnsupportedLayout;
  }
  status_kind status = validate_header(state.header);
  if (status != kStatusOk) return status;
  status = validate_payload(state.payload);
  if (status != kStatusOk) return status;
  const bool published =
      (state.header.valid_flags & kCommittedHitPublished) != 0;
  status = validate_hit(state.committed_hit, published);
  if (status != kStatusOk) return status;

  std::memset(image->bytes, 0, sizeof(image->bytes));
  const uint32_t packed_header =
      static_cast<uint32_t>(state.header.lifecycle_state) |
      static_cast<uint32_t>(kLayoutRevision) << 8 |
      static_cast<uint32_t>(state.header.valid_flags) << 16;
  store_u32(image->bytes + kHeaderOffset, packed_header);
  store_u32(image->bytes + kHeaderOffset + 4, state.header.commit_epoch);
  store_u32(image->bytes + kHeaderOffset + 8,
            state.header.context_generation);
  encode_payload(image->bytes + kPayloadOffset, state.payload);
  if (published) {
    encode_hit(image->bytes + kCommittedHitOffset, state.committed_hit);
  }
  return kStatusOk;
}

status_kind decode_image(uint32_t layout_profile_id,
                         const image_v1 &image, state_v1 *state) {
  if (state == NULL) return kStatusInvalidArgument;
  if (layout_profile_id != kContextLayoutProfileId) {
    return kStatusUnsupportedLayout;
  }
  state_v1 decoded = {};
  const uint32_t packed_header = load_u32(image.bytes + kHeaderOffset);
  if ((packed_header & ~kHeaderDefinedMask) != 0 ||
      ((packed_header >> 8) & 0xffu) != kLayoutRevision ||
      !bytes_are_zero(image.bytes + kHeaderOffset + 12,
                      kLineBytes - 12)) {
    return kStatusInvalidHeader;
  }
  decoded.header.lifecycle_state = packed_header & 0xffu;
  decoded.header.valid_flags = (packed_header >> 16) & 0xffu;
  decoded.header.commit_epoch = load_u32(image.bytes + kHeaderOffset + 4);
  decoded.header.context_generation =
      load_u32(image.bytes + kHeaderOffset + 8);
  status_kind status = validate_header(decoded.header);
  if (status != kStatusOk) return status;
  decode_payload(image.bytes + kPayloadOffset, &decoded.payload);
  status = validate_payload(decoded.payload);
  if (status != kStatusOk) return status;
  const bool published =
      (decoded.header.valid_flags & kCommittedHitPublished) != 0;
  if (published) {
    status = decode_hit(image.bytes + kCommittedHitOffset,
                        &decoded.committed_hit);
    if (status != kStatusOk) return status;
  } else {
    // Context allocation reuse intentionally initializes only the header and
    // immutable payload lines.  A cleared kCommittedHitPublished bit makes a
    // previous request's hit line unreachable; requiring the invalid line to
    // be physically zero would add an unnecessary third 64B initialization
    // write and would reject otherwise valid address reuse.
    std::memset(&decoded.committed_hit, 0, sizeof(decoded.committed_hit));
  }
  status = validate_hit(decoded.committed_hit, published);
  if (status != kStatusOk) return status;
  *state = decoded;
  return kStatusOk;
}

status_kind decode_terminal_projection(
    uint32_t layout_profile_id, const uint8_t header_line[kLineBytes],
    const uint8_t committed_hit_line[kLineBytes],
    uint32_t expected_context_generation, uint8_t terminal_hit,
    rtcore::v05::typed_stack::committed_hit_projection_v0 *hit) {
  if (header_line == NULL || committed_hit_line == NULL || hit == NULL ||
      expected_context_generation == 0 || terminal_hit > 1) {
    return kStatusInvalidArgument;
  }
  if (layout_profile_id != kContextLayoutProfileId) {
    return kStatusUnsupportedLayout;
  }
  const uint32_t packed_header = load_u32(header_line);
  if ((packed_header & ~kHeaderDefinedMask) != 0 ||
      ((packed_header >> 8) & 0xffu) != kLayoutRevision ||
      !bytes_are_zero(header_line + 12, kLineBytes - 12)) {
    return kStatusInvalidHeader;
  }
  header_v1 header = {};
  header.lifecycle_state = packed_header & 0xffu;
  header.valid_flags = (packed_header >> 16) & 0xffu;
  header.commit_epoch = load_u32(header_line + 4);
  header.context_generation = load_u32(header_line + 8);
  status_kind status = validate_header(header);
  if (status != kStatusOk ||
      header.context_generation != expected_context_generation ||
      ((header.valid_flags & kCommittedHitPublished) != 0) !=
          (terminal_hit != 0)) {
    return kStatusInvalidHeader;
  }
  rtcore::v05::typed_stack::committed_hit_projection_v0 decoded = {};
  if (terminal_hit != 0) {
    status = decode_hit(committed_hit_line, &decoded);
    if (status != kStatusOk) return status;
  } else {
    // A terminal miss is selected by the header bit and never consumes the
    // committed-hit line.  Stale bytes from an older allocation generation
    // therefore carry no semantic authority.
    std::memset(&decoded, 0, sizeof(decoded));
  }
  status = validate_hit(decoded, terminal_hit != 0);
  if (status != kStatusOk) return status;
  *hit = decoded;
  return kStatusOk;
}

status_kind initialize_new_context(uint32_t layout_profile_id,
                                   const ray_payload_v1 &payload,
                                   uint32_t context_generation,
                                   image_v1 *image,
                                   initialize_plan_v1 *plan) {
  if (image == NULL || plan == NULL || context_generation == 0) {
    return kStatusInvalidArgument;
  }
  state_v1 state = {};
  state.header.lifecycle_state = kLifecycleReady;
  state.header.valid_flags = kPayloadValid;
  state.header.context_generation = context_generation;
  state.payload = payload;
  status_kind status = encode_image(layout_profile_id, state, image);
  if (status != kStatusOk) return status;
  initialize_plan_v1 result = {};
  result.write_count = 2;
  result.writes[0].context_byte_offset = kHeaderOffset;
  result.writes[0].byte_count = kLineBytes;
  result.writes[1].context_byte_offset = kPayloadOffset;
  result.writes[1].byte_count = kLineBytes;
  std::memcpy(result.writes[0].payload, image->bytes + kHeaderOffset,
              kLineBytes);
  std::memcpy(result.writes[1].payload, image->bytes + kPayloadOffset,
              kLineBytes);
  *plan = result;
  return kStatusOk;
}

status_kind stage_committed_hit(
    uint32_t layout_profile_id, const image_v1 &current,
    const rtcore::v05::typed_stack::committed_hit_projection_v0 &hit,
    uint32_t commit_epoch, image_v1 *next,
    committed_hit_plan_v1 *plan) {
  if (next == NULL || plan == NULL || commit_epoch == 0) {
    return kStatusInvalidArgument;
  }
  state_v1 state = {};
  status_kind status = decode_image(layout_profile_id, current, &state);
  if (status != kStatusOk) return status;
  status = validate_hit(hit, true);
  if (status != kStatusOk) return status;
  state.header.valid_flags |= kCommittedHitPublished;
  state.header.commit_epoch = commit_epoch;
  state.committed_hit = hit;
  status = encode_image(layout_profile_id, state, next);
  if (status != kStatusOk) return status;
  committed_hit_plan_v1 result = {};
  result.write_count = 2;
  result.writes[0].context_byte_offset = kCommittedHitOffset;
  result.writes[0].byte_count = kLineBytes;
  result.writes[1].context_byte_offset = kHeaderOffset;
  result.writes[1].byte_count = kLineBytes;
  std::memcpy(result.writes[0].payload,
              next->bytes + kCommittedHitOffset, kLineBytes);
  std::memcpy(result.writes[1].payload,
              next->bytes + kHeaderOffset, kLineBytes);
  *plan = result;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusUnsupportedLayout: return "unsupported_layout";
    case kStatusInvalidHeader: return "invalid_header";
    case kStatusInvalidPayload: return "invalid_payload";
    case kStatusInvalidCommittedHit: return "invalid_committed_hit";
    case kStatusInvalidReservedBits: return "invalid_reserved_bits";
  }
  return "unknown";
}

}  // namespace context_192
}  // namespace v05
}  // namespace rtcore
