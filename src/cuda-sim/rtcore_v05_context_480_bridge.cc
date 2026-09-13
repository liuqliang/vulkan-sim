#include "rtcore_v05_context_480_bridge.h"

#include <cmath>
#include <cstring>

namespace rtcore {
namespace v05 {
namespace context_480 {

status_kind encode_input_b(
    const context_192::ray_payload_v1 &old_payload,
    const input_binding_v1 &binding, input_b_v1 *record) {
  if (record == NULL || old_payload.reserved_zero != 0 ||
      old_payload.traversable_reference == 0 ||
      old_payload.traversable_reference != binding.host_root ||
      binding.device_base == 0 || binding.as_format == 0 ||
      old_payload.cull_mask > 255 ||
      ((binding.payload_base == 0) != (binding.payload_bytes == 0))) {
    return kStatusInvalidArgument;
  }
  *record = input_b_v1();
  std::memcpy(record->origin, old_payload.origin, sizeof(record->origin));
  std::memcpy(record->direction, old_payload.direction,
              sizeof(record->direction));
  record->t_min = old_payload.t_min;
  record->t_max = old_payload.t_max;
  record->ray_flags = old_payload.ray_flags;
  record->cull_mask = static_cast<uint8_t>(old_payload.cull_mask);
  record->as_format = binding.as_format;
  record->tlas_base = binding.device_base;
  record->root_block_index = binding.root_block_index;
  record->sbt_record_offset = old_payload.sbt_record_offset;
  record->sbt_record_stride = old_payload.sbt_record_stride;
  record->miss_index = old_payload.miss_index;
  record->payload_base = binding.payload_base;
  record->payload_bytes = binding.payload_bytes;
  return kStatusOk;
}

status_kind decode_input_b(
    const input_b_v1 &record, const input_binding_v1 &live_binding,
    context_192::ray_payload_v1 *old_payload) {
  if (old_payload == NULL || live_binding.host_root == 0 ||
      live_binding.device_base == 0 || record.tlas_base == 0 ||
      record.tlas_base != live_binding.device_base ||
      record.root_block_index != live_binding.root_block_index ||
      record.as_format == 0 || record.as_format != live_binding.as_format ||
      record.payload_base != live_binding.payload_base ||
      record.payload_bytes != live_binding.payload_bytes ||
      ((record.payload_base == 0) != (record.payload_bytes == 0)) ||
      record.reserved_zero0[0] != 0 || record.reserved_zero0[1] != 0) {
    return kStatusInvalidControl;
  }
  for (unsigned i = 0; i < sizeof(record.reserved_zero1); ++i) {
    if (record.reserved_zero1[i] != 0) return kStatusInvalidReserved;
  }
  *old_payload = context_192::ray_payload_v1();
  std::memcpy(old_payload->origin, record.origin, sizeof(record.origin));
  std::memcpy(old_payload->direction, record.direction,
              sizeof(record.direction));
  old_payload->t_min = record.t_min;
  old_payload->t_max = record.t_max;
  old_payload->traversable_reference = live_binding.host_root;
  old_payload->ray_flags = record.ray_flags;
  old_payload->cull_mask = record.cull_mask;
  old_payload->sbt_record_offset = record.sbt_record_offset;
  old_payload->sbt_record_stride = record.sbt_record_stride;
  old_payload->miss_index = record.miss_index;
  return kStatusOk;
}

status_kind encode_committed_projection(
    const typed_stack::committed_hit_projection_v0 &hit,
    committed_c_v1 *record) {
  if (record == NULL || hit.valid > 1 || hit.geometry_type > 2 ||
      hit.attribute_word_count > 4 || hit.attribute_location > 2 ||
      hit.attribute_format > 2 || (hit.policy_flags & ~1u) != 0 ||
      hit.reserved_zero0[0] != 0 || hit.reserved_zero0[1] != 0 ||
      hit.reserved_zero1 != 0) {
    return kStatusInvalidArgument;
  }
  *record = committed_c_v1();
  if (hit.valid == 0) return kStatusOk;
  if (hit.geometry_type == 0 || !std::isfinite(hit.hit_t) ||
      hit.instance_metadata_ref == 0) {
    return kStatusInvalidControl;
  }
  record->valid_fields = 1u | 2u |
                         (hit.attribute_word_count != 0 ? 4u : 0u);
  record->hit_kind = hit.hit_kind;
  record->hit_t = hit.hit_t;
  record->primitive_index = hit.primitive_index;
  record->geometry_index = hit.geometry_index;
  record->instance_index = hit.instance_index;
  record->instance_custom_index = hit.instance_custom_index;
  record->instance_sbt_contribution = hit.instance_sbt_contribution;
  record->instance_metadata_base = hit.instance_metadata_ref;
  std::memcpy(record->attributes, hit.inline_attributes,
              sizeof(record->attributes));
  record->geometry_type = hit.geometry_type;
  record->attribute_word_count = hit.attribute_word_count;
  record->attribute_location = hit.attribute_location;
  record->attribute_format = hit.attribute_format;
  record->policy_flags = hit.policy_flags;
  return kStatusOk;
}

status_kind decode_committed_projection(
    const committed_c_v1 &record,
    typed_stack::committed_hit_projection_v0 *hit) {
  if (hit == NULL || (record.valid_fields & ~7u) != 0)
    return kStatusInvalidArgument;
  *hit = typed_stack::committed_hit_projection_v0();
  if ((record.valid_fields & 1u) == 0) {
    return record.valid_fields == 0 ? kStatusOk : kStatusInvalidControl;
  }
  if ((record.valid_fields & 2u) == 0 ||
      ((record.valid_fields & 4u) != 0) !=
          (record.attribute_word_count != 0) ||
      record.hit_kind > 255 || record.geometry_type < 1 ||
      record.geometry_type > 2 || record.attribute_word_count > 4 ||
      record.attribute_location > 2 || record.attribute_format > 2 ||
      (record.policy_flags & ~1u) != 0 ||
      !std::isfinite(record.hit_t) || record.instance_metadata_base == 0) {
    return kStatusInvalidControl;
  }
  hit->valid = 1;
  hit->geometry_type = record.geometry_type;
  hit->hit_kind = static_cast<uint8_t>(record.hit_kind);
  hit->attribute_word_count = record.attribute_word_count;
  hit->attribute_location = record.attribute_location;
  hit->attribute_format = record.attribute_format;
  hit->hit_t = record.hit_t;
  hit->policy_flags = record.policy_flags;
  hit->instance_metadata_ref = record.instance_metadata_base;
  hit->primitive_index = record.primitive_index;
  hit->geometry_index = record.geometry_index;
  hit->instance_index = record.instance_index;
  hit->instance_custom_index = record.instance_custom_index;
  hit->instance_sbt_contribution = record.instance_sbt_contribution;
  std::memcpy(hit->inline_attributes, record.attributes,
              sizeof(hit->inline_attributes));
  return kStatusOk;
}

}  // namespace context_480
}  // namespace v05
}  // namespace rtcore
