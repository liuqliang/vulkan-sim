#include "rtcore_v05_private139_sram_payload.h"

#include <cstring>

namespace rtcore {
namespace v05 {
namespace private139_sram_payload {
namespace {

uint8_t *group_bytes(private_state::image_v1 *image, unsigned group) {
  switch (group) {
    case private_state::kGroupRay: return image->ray;
    case private_state::kGroupAs: return image->active_as;
    case private_state::kGroupInstance: return image->instance;
    case private_state::kGroupFrontier: return image->frontier;
    default: return NULL;
  }
}

const uint8_t *group_bytes(const private_state::image_v1 &image,
                           unsigned group) {
  return group_bytes(const_cast<private_state::image_v1 *>(&image), group);
}

bool owner_matches(const service_v1 &service,
                   const timing::operation_slot_v1 &slot) {
  const uint32_t index = slot.request_index;
  return service.array != NULL && index < private_state::kRequestCapacity &&
         service.array->valid[index] == 1 &&
         service.array->owner[index] == slot.owner &&
         service.array->epoch[index] == slot.epoch;
}

uint16_t fields_in_fragment(timing::layout_kind layout, unsigned group,
                            unsigned fragment, uint16_t mask) {
  if (group != private_state::kGroupFrontier ||
      layout == timing::kLayoutB0)
    return mask;
  if (layout == timing::kLayoutF10N)
    return mask & (uint16_t{1} << fragment);
  return mask & (uint16_t{3} << (fragment * 2));
}

void copy_fields(unsigned group, uint16_t mask, const uint8_t *source,
                 uint8_t *destination) {
  static const uint8_t ray_widths[] = {12, 12, 12, 4, 4, 4, 1, 1, 1};
  static const uint8_t instance_widths[] = {8, 4, 4, 4};
  unsigned field_count = 0;
  const uint8_t *widths = NULL;
  if (group == private_state::kGroupRay) {
    field_count = 9;
    widths = ray_widths;
  } else if (group == private_state::kGroupAs) {
    field_count = 1;
  } else if (group == private_state::kGroupInstance) {
    field_count = 4;
    widths = instance_widths;
  } else if (group == private_state::kGroupFrontier) {
    field_count = 6;
  }
  unsigned offset = 0;
  for (unsigned field = 0; field < field_count; ++field) {
    const unsigned width = group == private_state::kGroupAs ? 8 :
                           group == private_state::kGroupFrontier ? 10 :
                           widths[field];
    if ((mask & (uint16_t{1} << field)) != 0)
      std::memcpy(destination + offset, source + offset, width);
    offset += width;
  }
}

}  // namespace

status_kind initialize(service_v1 *service,
                       private_state::array_v1 *array,
                       timing::layout_kind layout) {
  if (service == NULL || array == NULL) return kStatusInvalidArgument;
  std::memset(service, 0, sizeof(*service));
  service->array = array;
  return timing::initialize(&service->timing_model, layout) ==
                 timing::kStatusOk ? kStatusOk : kStatusTimingRejected;
}

status_kind reserve(service_v1 *service, uint32_t request_index,
                    uint64_t owner, uint64_t epoch,
                    const fields::plan_v1 &plan, uint8_t *slot_id) {
  if (service == NULL || service->array == NULL || slot_id == NULL ||
      request_index >= private_state::kRequestCapacity)
    return kStatusInvalidArgument;
  if (service->array->valid[request_index] != 1 ||
      service->array->owner[request_index] != owner ||
      service->array->epoch[request_index] != epoch)
    return kStatusOwnerMismatch;
  const timing::status_kind status = timing::reserve(
      &service->timing_model, request_index, owner, epoch, plan, slot_id);
  if (status == timing::kStatusNoSlot) return kStatusNoSlot;
  if (status == timing::kStatusRequestBusy) return kStatusRequestBusy;
  if (status != timing::kStatusOk) return kStatusTimingRejected;
  service->operands[*slot_id] = {};
  service->staged_writes[*slot_id] = {};
  std::memset(service->staged_masks[*slot_id], 0,
              sizeof(service->staged_masks[*slot_id]));
  return kStatusOk;
}

status_kind step(service_v1 *service, uint64_t cycle) {
  if (service == NULL || service->array == NULL)
    return kStatusInvalidArgument;
  uint8_t ready_before[timing::kOperationSlots]
                      [private_state::kGroupCount] = {};
  for (unsigned slot = 0; slot < timing::kOperationSlots; ++slot)
    for (unsigned group = 0; group < private_state::kGroupCount; ++group)
      ready_before[slot][group] =
          service->timing_model.slots[slot].ready[group];
  const timing::status_kind timing_status =
      timing::step(&service->timing_model, cycle);
  if (timing_status == timing::kStatusInvalidCycle)
    return kStatusInvalidCycle;
  if (timing_status != timing::kStatusOk) return kStatusTimingRejected;
  for (unsigned slot_id = 0; slot_id < timing::kOperationSlots; ++slot_id) {
    const timing::operation_slot_v1 &slot =
        service->timing_model.slots[slot_id];
    if (!slot.active || slot.committing) continue;
    for (unsigned group = 0; group < private_state::kGroupCount; ++group) {
      const uint8_t completed =
          slot.ready[group] & ~ready_before[slot_id][group];
      if (completed == 0) continue;
      if (!owner_matches(*service, slot)) return kStatusOwnerMismatch;
      uint8_t row[private_state::kFrontierBytes] = {};
      const private_state::group_kind kind =
          static_cast<private_state::group_kind>(group);
      if (private_state::read_group(
              *service->array, slot.request_index, slot.owner, slot.epoch,
              kind, row, sizeof(row)) != private_state::kStatusOk)
        return kStatusOwnerMismatch;
      for (unsigned fragment = 0; fragment != 6; ++fragment) {
        if ((completed & (uint8_t{1} << fragment)) == 0) continue;
        const uint16_t mask = fields_in_fragment(
            service->timing_model.layout, group, fragment,
            slot.field_masks[group]);
        copy_fields(group, mask, row,
                    group_bytes(&service->operands[slot_id], group));
        service->response_bytes[group] += fields::field_bytes(kind, mask);
      }
    }
  }
  return kStatusOk;
}

status_kind read_operand_group(const service_v1 &service, uint8_t slot_id,
                               private_state::group_kind group,
                               uint8_t *bytes, size_t byte_capacity) {
  if (slot_id >= timing::kOperationSlots ||
      group >= private_state::kGroupCount || bytes == NULL ||
      byte_capacity < private_state::group_bytes(group))
    return kStatusInvalidArgument;
  const timing::operation_slot_v1 &slot =
      service.timing_model.slots[slot_id];
  if (!timing::operands_ready(service.timing_model, slot_id) ||
      slot.field_masks[group] == 0)
    return kStatusNotReady;
  std::memcpy(bytes, group_bytes(service.operands[slot_id], group),
              private_state::group_bytes(group));
  return kStatusOk;
}

status_kind stage_write_group(service_v1 *service, uint8_t slot_id,
                              private_state::group_kind group,
                              uint16_t field_mask, const uint8_t *bytes,
                              size_t byte_count) {
  if (service == NULL || slot_id >= timing::kOperationSlots ||
      group >= private_state::kGroupCount || field_mask == 0 ||
      bytes == NULL || byte_count != private_state::group_bytes(group))
    return kStatusInvalidArgument;
  const timing::operation_slot_v1 &slot =
      service->timing_model.slots[slot_id];
  if (!timing::operands_ready(service->timing_model, slot_id))
    return kStatusNotReady;
  if (!owner_matches(*service, slot)) return kStatusOwnerMismatch;
  if ((field_mask & ~slot.write_ceiling[group]) != 0 ||
      service->staged_masks[slot_id][group] != 0)
    return kStatusInvalidWrite;
  std::memcpy(group_bytes(&service->staged_writes[slot_id], group), bytes,
              byte_count);
  service->staged_masks[slot_id][group] = field_mask;
  return kStatusOk;
}

status_kind begin_commit(service_v1 *service, uint8_t slot_id) {
  if (service == NULL || slot_id >= timing::kOperationSlots)
    return kStatusInvalidArgument;
  const timing::status_kind status = timing::begin_commit(
      &service->timing_model, slot_id, service->staged_masks[slot_id]);
  if (status == timing::kStatusNotReady) return kStatusNotReady;
  if (status == timing::kStatusInvalidWrite) return kStatusInvalidWrite;
  return status == timing::kStatusOk ? kStatusOk : kStatusTimingRejected;
}

bool commit_ready(const service_v1 &service, uint8_t slot_id) {
  return timing::commit_ready(service.timing_model, slot_id);
}

status_kind release(service_v1 *service, uint8_t slot_id) {
  if (service == NULL || service->array == NULL ||
      slot_id >= timing::kOperationSlots)
    return kStatusInvalidArgument;
  const timing::operation_slot_v1 slot =
      service->timing_model.slots[slot_id];
  if (!timing::commit_ready(service->timing_model, slot_id))
    return kStatusNotReady;
  if (!owner_matches(*service, slot)) return kStatusOwnerMismatch;
  private_state::image_v1 merged = {};
  for (unsigned group = 0; group < private_state::kGroupCount; ++group) {
    if (service->staged_masks[slot_id][group] == 0) continue;
    const private_state::group_kind kind =
        static_cast<private_state::group_kind>(group);
    if (private_state::read_group(
            *service->array, slot.request_index, slot.owner, slot.epoch,
            kind, group_bytes(&merged, group),
            private_state::group_bytes(kind)) != private_state::kStatusOk)
      return kStatusOwnerMismatch;
    copy_fields(group, service->staged_masks[slot_id][group],
                group_bytes(service->staged_writes[slot_id], group),
                group_bytes(&merged, group));
  }
  // The owner is held by the active operation until the final write ACK.
  // No other operation on this request can observe intermediate group writes.
  for (unsigned group = 0; group < private_state::kGroupCount; ++group) {
    if (service->staged_masks[slot_id][group] == 0) continue;
    const private_state::group_kind kind =
        static_cast<private_state::group_kind>(group);
    if (private_state::write_group(
            service->array, slot.request_index, slot.owner, slot.epoch,
            kind, group_bytes(merged, group),
            private_state::group_bytes(kind)) != private_state::kStatusOk)
      return kStatusInvalidWrite;
  }
  if (timing::release(&service->timing_model, slot_id) != timing::kStatusOk)
    return kStatusTimingRejected;
  service->operands[slot_id] = {};
  service->staged_writes[slot_id] = {};
  std::memset(service->staged_masks[slot_id], 0,
              sizeof(service->staged_masks[slot_id]));
  return kStatusOk;
}

}  // namespace private139_sram_payload
}  // namespace v05
}  // namespace rtcore
