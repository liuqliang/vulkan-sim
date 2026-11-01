#include "rtcore_v05_context_480_bridge.h"

#include "rtcore_v05_canonical_ray.h"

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
  for (unsigned axis = 0; axis < 3; ++axis) {
    record->inverse_direction[axis] =
        canonical_ray::inverse_direction(record->direction[axis]);
  }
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
  if (hit == NULL || !valid_committed_control(record.valid_fields))
    return kStatusInvalidArgument;
  *hit = typed_stack::committed_hit_projection_v0();
  if ((record.valid_fields & 1u) == 0) {
    return (record.valid_fields & kCommittedFieldsMask) == 0 ? kStatusOk : kStatusInvalidControl;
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

status_kind encode_primitive_pause(
    const primitive_semantic::semantic_plan_v0 &semantic,
    checkpoint_t_v1 *checkpoint, event_e_v1 *event) {
  namespace primitive = typed_primitive;
  if (checkpoint == NULL || event == NULL || semantic.valid != 1 ||
      semantic.retained_candidate_valid != 1 ||
      semantic.primitive_resume_valid > 1) return kStatusInvalidArgument;
  const bool any_hit = semantic.route_kind ==
      primitive_semantic::kRouteAnyHitBoundary;
  const bool intersection = semantic.route_kind ==
      primitive_semantic::kRouteIntersectionBoundary;
  if (!any_hit && !intersection) return kStatusInvalidControl;
  const primitive::primitive_identity_policy_facts_v0 &identity =
      semantic.retained_candidate.identity_and_policy;
  if (identity.instance_metadata_ref == 0 ||
      identity.geometry_type != (any_hit ? primitive::kGeometryTypeTriangle
                                        : primitive::kGeometryTypeProcedural) ||
      (identity.geometry_policy_flags & ~uint8_t{1}) != 0 ||
      (identity.effective_policy_flags & ~uint8_t{1}) != 0 ||
      (identity.instance_policy_flags &
       ~primitive::kSupportedInstancePolicyMask) != 0 ||
      ((identity.instance_policy_flags & primitive::kInstanceForceOpaque) &&
       (identity.instance_policy_flags & primitive::kInstanceForceNoOpaque)) ||
      (identity.instance_sbt_contribution & 0xff000000u) != 0)
    return kStatusInvalidControl;
  if ((semantic.primitive_resume.remaining_slot_mask == 0) !=
          (semantic.primitive_resume.leaf_fetch_address == 0) ||
      (semantic.primitive_resume.remaining_slot_mask != 0 &&
       semantic.primitive_resume_valid == 0) ||
      (semantic.primitive_resume.leaf_fetch_address & 0x3fu) != 0)
    return kStatusInvalidControl;
  if (any_hit && semantic.intersection_boundary_valid != 0)
    return kStatusInvalidControl;
  if (intersection && semantic.intersection_boundary_valid != 1)
    return kStatusInvalidControl;

  event_e_v1 next_event = {};
  next_event.event_kind = any_hit ? 1u : 2u;
  next_event.valid_fields = any_hit ? 0x1fu : 0x16u;
  next_event.primitive_index = identity.primitive_index;
  next_event.geometry_index = identity.geometry_index;
  next_event.instance_index = identity.instance_index;
  next_event.instance_custom_index = identity.instance_custom_index;
  next_event.instance_sbt_contribution = identity.instance_sbt_contribution;
  next_event.instance_metadata_base = identity.instance_metadata_ref;
  next_event.instance_policy = identity.instance_policy_flags |
      (static_cast<uint32_t>(identity.effective_policy_flags) << 8);
  next_event.geometry_flags = identity.geometry_type |
      (static_cast<uint32_t>(identity.geometry_policy_flags) << 8);
  checkpoint_t_v1 next_checkpoint = *checkpoint;
  next_checkpoint.resume_kind = any_hit ? 1u : 2u;
  next_checkpoint.primitive_leaf_base =
      semantic.primitive_resume.leaf_fetch_address;
  next_checkpoint.primitive_remaining_mask =
      semantic.primitive_resume.remaining_slot_mask;
  if (semantic.primitive_resume.remaining_slot_mask != 0) {
    next_checkpoint.state_flags |= 0x20u;
  } else {
    next_checkpoint.state_flags &= ~uint8_t{0x20};
  }
  if (any_hit) {
    const primitive::triangle_hit_facts_v0 &hit =
        semantic.retained_candidate.triangle_hit;
    if (hit.hit_kind != primitive::kHitKindFrontFacing &&
        hit.hit_kind != primitive::kHitKindBackFacing)
      return kStatusInvalidControl;
    std::memcpy(&next_event.candidate_t, &hit.hit_t_bits, 4);
    if (!std::isfinite(next_event.candidate_t))
      return kStatusInvalidControl;
    next_event.attributes[0] = hit.bary_vertex1_bits;
    next_event.attributes[1] = hit.bary_vertex2_bits;
    next_event.geometry_flags |= static_cast<uint32_t>(hit.hit_kind) << 16;
  } else {
    float boundary_bound = 0;
    std::memcpy(&boundary_bound,
                &semantic.intersection_boundary.boundary_ray_tmax_bits, 4);
    uint32_t checkpoint_bound_bits = 0;
    std::memcpy(&checkpoint_bound_bits, &next_checkpoint.current_t_max, 4);
    if (!std::isfinite(boundary_bound) ||
        semantic.intersection_boundary.reserved_zero != 0 ||
        checkpoint_bound_bits !=
            semantic.intersection_boundary.boundary_ray_tmax_bits)
      return kStatusInvalidControl;
  }
  *checkpoint = next_checkpoint;
  *event = next_event;
  return kStatusOk;
}

status_kind encode_pause_checkpoint(
    const pause_checkpoint_source_v1 &source,
    const primitive_semantic::semantic_plan_v0 &semantic,
    checkpoint_t_v1 *checkpoint, event_e_v1 *event,
    bool retain_resident_stack) {
  namespace private139 = private_state_139;
  namespace stack = short_stack;
  if (checkpoint == NULL || event == NULL ||
      private_state_352::validate_request_control(source.control) !=
          private_state_352::kStatusOk ||
      source.control.stack_count > stack::kLogicalCapacity ||
      source.control.stack_top_ptr >= stack::kLogicalCapacity ||
      source.primitive.decode_context.device_base == 0 ||
      source.primitive.current_committed_hit.valid > 1 ||
      !std::isfinite(source.primitive.ray.t_max))
    return kStatusInvalidControl;
  uint8_t expected_mask = 0;
  for (unsigned logical = 0; logical < source.control.stack_count;
       ++logical) {
    const unsigned physical =
        (source.control.stack_top_ptr + logical) % stack::kLogicalCapacity;
    expected_mask |= uint8_t{1} << physical;
  }
  if (expected_mask != source.control.entry_valid_mask)
    return kStatusInvalidControl;
  private139::row_v1 frontier = {};
  if (!retain_resident_stack && private139::decode_row(source.private139,
                             source.control.entry_valid_mask,
                             &frontier) != private139::kStatusOk)
    return kStatusInvalidControl;
  checkpoint_t_v1 next = {};
  next.stack_count = source.control.stack_count;
  next.stack_top = source.control.stack_top_ptr;
  next.entry_valid_mask = source.control.entry_valid_mask;
  next.state_flags = source.control.lost |
      (source.control.active_domain << 1) |
      (source.control.cross_as << 2) |
      (source.control.current_target_valid << 3) |
      (source.control.pending_parent_resume_valid << 4) |
      (source.primitive.current_committed_hit.valid << 6) |
      (source.primitive.current_instance.instance_metadata_ref != 0
           ? uint8_t{0x80} : uint8_t{0});
  next.instance_policy =
      source.primitive.current_instance.instance_policy_flags;
  next.selected_slot_class = source.control.selected_slot_class;
  const typed_stack::mutable_ray_state_v0 &ray = source.primitive.ray;
  std::memcpy(next.origin, ray.origin, sizeof(next.origin));
  std::memcpy(next.direction, ray.direction, sizeof(next.direction));
  std::memcpy(next.inverse_direction, ray.inverse_direction,
              sizeof(next.inverse_direction));
  next.t_min = ray.t_min;
  next.current_t_max = ray.t_max;
  next.active_as_base = source.primitive.decode_context.device_base;
  if ((next.state_flags & 0x80u) != 0) {
    const typed_stack::instance_shader_projection_v0 &instance =
        source.primitive.current_instance;
    next.instance_metadata_base = instance.instance_metadata_ref;
    next.instance_index = instance.instance_index;
    next.instance_custom_index = instance.instance_custom_index;
    next.instance_sbt_contribution = instance.instance_sbt_contribution;
  }
  if (!retain_resident_stack)
    std::memcpy(next.frontier_entries, source.private139.frontier,
                sizeof(next.frontier_entries));
  if ((next.state_flags & 0x08u) != 0) {
    std::memcpy(next.selected_entry, source.selected_entry,
                sizeof(next.selected_entry));
  }
  if ((next.state_flags & 0x10u) != 0) {
    std::memcpy(next.pending_parent_entry, source.pending_parent_entry,
                sizeof(next.pending_parent_entry));
  }
  event_e_v1 next_event = {};
  const status_kind pause_status =
      encode_primitive_pause(semantic, &next, &next_event);
  if (pause_status != kStatusOk) return pause_status;
  transaction_plan_v1 plan = {};
  const status_kind plan_status = retain_resident_stack
      ? make_resident_t_write_transactions(0, 0, next, &plan)
      : make_write_transactions(0, 0, kT, &next, sizeof(next), &plan);
  if (plan_status != kStatusOk ||
      plan.count == 0 || plan.count > kMaxRegionTransactions)
    return kStatusInvalidControl;
  *checkpoint = next;
  *event = next_event;
  return kStatusOk;
}

status_kind decode_primitive_pause(
    const checkpoint_t_v1 &checkpoint, const event_e_v1 &event,
    private_state_384::operand_materializer::software_boundary_v1 *boundary) {
  namespace primitive = typed_primitive;
  namespace operand_plan = private_state_384::operand_plan;
  if (boundary == NULL) return kStatusInvalidArgument;
  const bool any_hit = event.event_kind == 1u;
  const bool intersection = event.event_kind == 2u;
  if ((!any_hit && !intersection) ||
      event.valid_fields != (any_hit ? 0x1fu : 0x16u) ||
      checkpoint.resume_kind != (any_hit ? 1u : 2u) ||
      (event.instance_policy & ~0xffffu) != 0 ||
      (event.geometry_flags & ~0xffffffu) != 0 ||
      event.instance_metadata_base == 0 ||
      (event.instance_sbt_contribution & 0xff000000u) != 0 ||
      (event.geometry_flags & 0xffu) !=
          (any_hit ? primitive::kGeometryTypeTriangle
                   : primitive::kGeometryTypeProcedural) ||
      (((event.geometry_flags >> 8) & 0xffu) & ~1u) != 0 ||
      ((event.instance_policy >> 8) & ~1u) != 0 ||
      ((event.instance_policy & 0xffu) &
       ~primitive::kSupportedInstancePolicyMask) != 0 ||
      (((event.instance_policy & 0xffu) &
        primitive::kInstanceForceOpaque) &&
       ((event.instance_policy & 0xffu) &
        primitive::kInstanceForceNoOpaque)) ||
      (checkpoint.primitive_remaining_mask == 0) !=
          (checkpoint.primitive_leaf_base == 0) ||
      (checkpoint.primitive_leaf_base & 0x3fu) != 0 ||
      ((checkpoint.state_flags & 0x20u) != 0) !=
          (checkpoint.primitive_remaining_mask != 0))
    return kStatusInvalidControl;
  private_state_384::operand_materializer::software_boundary_v1 decoded = {};
  decoded.reason = any_hit
      ? operand_plan::kCompletionReasonAnyHitRequired
      : operand_plan::kCompletionReasonIntersectionRequired;
  primitive::primitive_identity_policy_facts_v0 &identity =
      decoded.identity_and_policy;
  identity.instance_metadata_ref = event.instance_metadata_base;
  identity.primitive_index = event.primitive_index;
  identity.geometry_index = event.geometry_index;
  identity.instance_index = event.instance_index;
  identity.instance_custom_index = event.instance_custom_index;
  identity.instance_sbt_contribution = event.instance_sbt_contribution;
  identity.geometry_type = event.geometry_flags & 0xffu;
  identity.geometry_policy_flags = (event.geometry_flags >> 8) & 0xffu;
  identity.instance_policy_flags = event.instance_policy & 0xffu;
  identity.effective_policy_flags = (event.instance_policy >> 8) & 0xffu;
  decoded.primitive_resume.leaf_fetch_address =
      checkpoint.primitive_leaf_base;
  decoded.primitive_resume.remaining_slot_mask =
      checkpoint.primitive_remaining_mask;
  if (any_hit) {
    if (!std::isfinite(event.candidate_t) ||
        ((event.geometry_flags >> 16) != primitive::kHitKindFrontFacing &&
         (event.geometry_flags >> 16) != primitive::kHitKindBackFacing) ||
        event.attributes[2] != 0 || event.attributes[3] != 0)
      return kStatusInvalidControl;
    primitive::triangle_hit_facts_v0 &hit =
        decoded.reason_facts.triangle_hit;
    std::memcpy(&hit.hit_t_bits, &event.candidate_t, 4);
    hit.bary_vertex1_bits = event.attributes[0];
    hit.bary_vertex2_bits = event.attributes[1];
    hit.hit_kind = (event.geometry_flags >> 16) & 0xffu;
  } else {
    if (!std::isfinite(checkpoint.current_t_max) || event.candidate_t != 0 ||
        event.attributes[0] != 0 || event.attributes[1] != 0 ||
        event.attributes[2] != 0 || event.attributes[3] != 0 ||
        (event.geometry_flags >> 16) != 0)
      return kStatusInvalidControl;
    std::memcpy(&decoded.reason_facts.intersection.boundary_ray_tmax_bits,
                &checkpoint.current_t_max, 4);
  }
  *boundary = decoded;
  return kStatusOk;
}

status_kind encode_shader_return(const shader_return_v1 &source,
                                 return_r_v1 *record) {
  if (record == NULL || source.bound_valid > 1 ||
      source.committed_valid > 1 || source.committed_changed > 1 ||
      (source.committed_valid != 0 && source.bound_valid == 0) ||
      (source.committed_changed != 0 &&
       source.committed_valid == 0) ||
      (source.bound_valid != 0 && !std::isfinite(source.current_t_max)))
    return kStatusInvalidControl;
  *record = return_r_v1();
  record->valid_fields = source.bound_valid |
      (static_cast<uint32_t>(source.committed_valid) << 1) |
      (static_cast<uint32_t>(source.committed_changed) << 2);
  if (source.bound_valid != 0) record->current_t_max = source.current_t_max;
  return kStatusOk;
}

status_kind make_compat_resubmit_identity_sector(
    const event_e_v1 &event, uint8_t bytes[32]) {
  if (bytes == NULL) return kStatusInvalidArgument;
  checkpoint_t_v1 checkpoint = {};
  checkpoint.resume_kind = event.event_kind == 1 ? 1 :
                           event.event_kind == 2 ? 2 : 0;
  private_state_384::operand_materializer::software_boundary_v1 boundary = {};
  const status_kind status =
      decode_primitive_pause(checkpoint, event, &boundary);
  if (status != kStatusOk) return status;
  const typed_primitive::primitive_identity_policy_facts_v0 &identity =
      boundary.identity_and_policy;
  std::memset(bytes, 0, 32);
  std::memcpy(bytes + 0, &identity.instance_metadata_ref, 8);
  std::memcpy(bytes + 8, &identity.primitive_index, 4);
  std::memcpy(bytes + 12, &identity.geometry_index, 4);
  std::memcpy(bytes + 16, &identity.instance_index, 4);
  std::memcpy(bytes + 20, &identity.instance_custom_index, 4);
  std::memcpy(bytes + 24, &identity.instance_sbt_contribution, 4);
  bytes[28] = identity.geometry_type;
  bytes[29] = identity.geometry_policy_flags;
  bytes[30] = identity.instance_policy_flags;
  bytes[31] = identity.effective_policy_flags;
  return kStatusOk;
}

status_kind make_compat_resubmit_resume_sector(
    const checkpoint_t_v1 &checkpoint, const event_e_v1 &event,
    uint8_t bytes[32]) {
  if (bytes == NULL) return kStatusInvalidArgument;
  private_state_384::operand_materializer::software_boundary_v1 boundary = {};
  const status_kind status =
      decode_primitive_pause(checkpoint, event, &boundary);
  if (status != kStatusOk) return status;
  std::memset(bytes, 0, 32);
  if (event.event_kind == 1u) {
    const typed_primitive::triangle_hit_facts_v0 &hit =
        boundary.reason_facts.triangle_hit;
    std::memcpy(bytes + 0, &hit.hit_t_bits, 4);
    std::memcpy(bytes + 4, &hit.bary_vertex1_bits, 4);
    std::memcpy(bytes + 8, &hit.bary_vertex2_bits, 4);
    bytes[12] = hit.hit_kind;
  } else {
    std::memcpy(bytes + 0,
                &boundary.reason_facts.intersection.boundary_ray_tmax_bits,
                4);
  }
  std::memcpy(bytes + 16, &boundary.primitive_resume.leaf_fetch_address, 8);
  std::memcpy(bytes + 24, &boundary.primitive_resume.remaining_slot_mask, 8);
  return kStatusOk;
}

status_kind make_compat_resubmit_hot_sector(
    const checkpoint_t_v1 &checkpoint, const uint8_t c_head[32],
    uint8_t bytes[32]) {
  if (c_head == NULL || bytes == NULL) return kStatusInvalidArgument;
  uint32_t valid_fields = 0;
  float hit_t = 0.0f;
  std::memcpy(&valid_fields, c_head, 4);
  std::memcpy(&hit_t, c_head + 8, 4);
  const bool committed = (valid_fields & 1u) != 0;
  if (!valid_committed_control(valid_fields) ||
      committed != ((checkpoint.state_flags & 0x40u) != 0) ||
      (committed && !std::isfinite(hit_t)))
    return kStatusInvalidControl;
  std::memset(bytes, 0, 32);
  if ((checkpoint.state_flags & 0x80u) != 0) {
    if (checkpoint.instance_metadata_base == 0 ||
        (checkpoint.instance_sbt_contribution & 0xff000000u) != 0)
      return kStatusInvalidControl;
    std::memcpy(bytes + 0, &checkpoint.instance_metadata_base, 8);
    std::memcpy(bytes + 8, &checkpoint.instance_index, 4);
    std::memcpy(bytes + 12, &checkpoint.instance_custom_index, 4);
    std::memcpy(bytes + 16, &checkpoint.instance_sbt_contribution, 4);
  }
  bytes[24] = committed ? 1u : 0u;
  if (committed) std::memcpy(bytes + 28, &hit_t, 4);
  return kStatusOk;
}

status_kind decode_shader_return(const return_r_v1 &record,
                                 shader_return_v1 *result) {
  if (result == NULL) return kStatusInvalidArgument;
  for (unsigned i = 0; i < sizeof(record.reserved_zero); ++i) {
    if (record.reserved_zero[i] != 0) return kStatusInvalidReserved;
  }
  uint32_t bound_bits = 0;
  std::memcpy(&bound_bits, &record.current_t_max, sizeof(bound_bits));
  if ((record.valid_fields & ~7u) != 0 ||
      ((record.valid_fields & 2u) != 0 &&
       (record.valid_fields & 1u) == 0) ||
      ((record.valid_fields & 4u) != 0 &&
       (record.valid_fields & 2u) == 0) ||
      ((record.valid_fields & 1u) != 0 &&
       !std::isfinite(record.current_t_max)) ||
      ((record.valid_fields & 1u) == 0 && bound_bits != 0))
    return kStatusInvalidControl;
  *result = shader_return_v1();
  result->bound_valid = (record.valid_fields & 1u) != 0;
  result->committed_valid = (record.valid_fields & 2u) != 0;
  result->committed_changed = (record.valid_fields & 4u) != 0;
  result->current_t_max = record.current_t_max;
  return kStatusOk;
}

}  // namespace context_480
}  // namespace v05
}  // namespace rtcore
