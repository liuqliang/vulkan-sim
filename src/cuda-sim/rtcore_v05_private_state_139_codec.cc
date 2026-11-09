#include "rtcore_v05_private_state_139_codec.h"

#include <cstring>

namespace rtcore {
namespace v05 {
namespace private_state_139 {
namespace {

void store_u32(uint8_t *destination, uint32_t value) {
  for (unsigned i = 0; i != 4; ++i)
    destination[i] = static_cast<uint8_t>(value >> (8 * i));
}

uint32_t load_u32(const uint8_t *source) {
  uint32_t value = 0;
  for (unsigned i = 0; i != 4; ++i)
    value |= uint32_t{source[i]} << (8 * i);
  return value;
}

void store_u64(uint8_t *destination, uint64_t value) {
  for (unsigned i = 0; i != 8; ++i)
    destination[i] = static_cast<uint8_t>(value >> (8 * i));
}

uint64_t load_u64(const uint8_t *source) {
  uint64_t value = 0;
  for (unsigned i = 0; i != 8; ++i)
    value |= uint64_t{source[i]} << (8 * i);
  return value;
}

bool valid_frontier_mask(uint8_t mask) {
  return (mask & ~uint8_t{0x3f}) == 0;
}

void encode_frontier_bytes(const frontier_entry_v1 &entry, uint8_t *bytes) {
  store_u32(bytes, entry.block_index);
  store_u32(bytes + 4, entry.near_t_bits);
  bytes[8] = entry.payload_kind;
  bytes[9] = entry.control;
}

frontier_entry_v1 decode_frontier_bytes(const uint8_t *bytes) {
  frontier_entry_v1 entry = {};
  entry.block_index = load_u32(bytes);
  entry.near_t_bits = load_u32(bytes + 4);
  entry.payload_kind = bytes[8];
  entry.control = bytes[9];
  return entry;
}

uint8_t *group_pointer(array_v1 *array, uint32_t index, group_kind group) {
  switch (group) {
    case kGroupRay: return array->ray[index];
    case kGroupAs: return array->active_as[index];
    case kGroupInstance: return array->instance[index];
    case kGroupFrontier: return array->frontier[index];
    default: return NULL;
  }
}

const uint8_t *group_pointer(const array_v1 *array, uint32_t index,
                             group_kind group) {
  return group_pointer(const_cast<array_v1 *>(array), index, group);
}

status_kind check_owner(const array_v1 *array, uint32_t index,
                        uint64_t owner, uint64_t epoch) {
  if (array == NULL || index >= kRequestCapacity || owner == 0 || epoch == 0)
    return kStatusInvalidArgument;
  return array->valid[index] && array->owner[index] == owner &&
                 array->epoch[index] == epoch
             ? kStatusOk
             : kStatusOwnerMismatch;
}

}  // namespace

size_t group_bytes(group_kind group) {
  switch (group) {
    case kGroupRay: return kRayBytes;
    case kGroupAs: return kAsBytes;
    case kGroupInstance: return kInstanceBytes;
    case kGroupFrontier: return kFrontierBytes;
    default: return 0;
  }
}

status_kind encode_row(const row_v1 &row, uint8_t frontier_valid_mask,
                       image_v1 *image) {
  if (image == NULL) return kStatusInvalidArgument;
  if (!valid_frontier_mask(frontier_valid_mask)) return kStatusInvalidMask;
  if ((row.ray.hot_valid & ~uint8_t{0x03}) != 0)
    return kStatusInvalidHotValid;
  image_v1 next = {};
  uint8_t *ray = next.ray;
  for (unsigned i = 0; i != 3; ++i) {
    store_u32(ray + 4 * i, row.ray.origin_bits[i]);
    store_u32(ray + 12 + 4 * i, row.ray.direction_bits[i]);
    store_u32(ray + 24 + 4 * i, row.ray.inverse_direction_bits[i]);
  }
  store_u32(ray + 36, row.ray.t_min_bits);
  store_u32(ray + 40, row.ray.current_t_max_bits);
  store_u32(ray + 44, row.ray.ray_flags);
  ray[48] = row.ray.cull_mask;
  ray[49] = row.ray.instance_policy;
  ray[50] = row.ray.hot_valid;
  store_u64(next.active_as, row.active_as.device_base);
  store_u64(next.instance, row.instance.metadata_address);
  store_u32(next.instance + 8, row.instance.instance_index);
  store_u32(next.instance + 12, row.instance.custom_index);
  store_u32(next.instance + 16, row.instance.sbt_contribution);
  for (unsigned i = 0; i != short_stack::kLogicalCapacity; ++i) {
    if ((frontier_valid_mask & (uint8_t{1} << i)) == 0) continue;
    // The actual AS extent is checked at the AS/Builder boundary by
    // compress_frontier_entry. This also checks kind/control/near_t.
    short_stack::entry_v0 expanded = {};
    const status_kind status = expand_frontier_entry(
        row.frontier[i], kMaximumAsBytes, &expanded);
    if (status != kStatusOk) return status;
    encode_frontier_bytes(row.frontier[i],
                          next.frontier + i * kFrontierEntryBytes);
  }
  *image = next;
  return kStatusOk;
}

status_kind decode_row(const image_v1 &image, uint8_t frontier_valid_mask,
                       row_v1 *row) {
  if (row == NULL) return kStatusInvalidArgument;
  if (!valid_frontier_mask(frontier_valid_mask)) return kStatusInvalidMask;
  if ((image.ray[50] & ~uint8_t{0x03}) != 0)
    return kStatusInvalidHotValid;
  row_v1 next = {};
  const uint8_t *ray = image.ray;
  for (unsigned i = 0; i != 3; ++i) {
    next.ray.origin_bits[i] = load_u32(ray + 4 * i);
    next.ray.direction_bits[i] = load_u32(ray + 12 + 4 * i);
    next.ray.inverse_direction_bits[i] = load_u32(ray + 24 + 4 * i);
  }
  next.ray.t_min_bits = load_u32(ray + 36);
  next.ray.current_t_max_bits = load_u32(ray + 40);
  next.ray.ray_flags = load_u32(ray + 44);
  next.ray.cull_mask = ray[48];
  next.ray.instance_policy = ray[49];
  next.ray.hot_valid = ray[50];
  next.active_as.device_base = load_u64(image.active_as);
  next.instance.metadata_address = load_u64(image.instance);
  next.instance.instance_index = load_u32(image.instance + 8);
  next.instance.custom_index = load_u32(image.instance + 12);
  next.instance.sbt_contribution = load_u32(image.instance + 16);
  for (unsigned i = 0; i != short_stack::kLogicalCapacity; ++i) {
    if ((frontier_valid_mask & (uint8_t{1} << i)) == 0) continue;
    next.frontier[i] = decode_frontier_bytes(
        image.frontier + i * kFrontierEntryBytes);
    short_stack::entry_v0 expanded = {};
    const status_kind status = expand_frontier_entry(
        next.frontier[i], kMaximumAsBytes, &expanded);
    if (status != kStatusOk) return status;
  }
  *row = next;
  return kStatusOk;
}

status_kind compress_frontier_entry(const short_stack::entry_v0 &source,
                                    uint64_t as_size_bytes,
                                    frontier_entry_v1 *entry) {
  if (entry == NULL) return kStatusInvalidArgument;
  if (!short_stack::validate_entry(source)) return kStatusInvalidFrontier;
  if (as_size_bytes == 0 || as_size_bytes > kMaximumAsBytes ||
      source.payload_offset >= as_size_bytes ||
      source.payload_byte_count > as_size_bytes - source.payload_offset ||
      (source.payload_offset >> 6) > UINT32_MAX)
    return kStatusAsRange;
  frontier_entry_v1 next = {};
  next.block_index = static_cast<uint32_t>(source.payload_offset >> 6);
  next.near_t_bits = source.near_t_bits;
  next.payload_kind = source.payload_kind;
  next.control = source.control;
  *entry = next;
  return kStatusOk;
}

status_kind expand_frontier_entry(const frontier_entry_v1 &entry,
                                  uint64_t as_size_bytes,
                                  short_stack::entry_v0 *target) {
  if (target == NULL) return kStatusInvalidArgument;
  if (as_size_bytes == 0 || as_size_bytes > kMaximumAsBytes)
    return kStatusAsRange;
  short_stack::entry_v0 next = {};
  next.payload_offset = uint64_t{entry.block_index} << 6;
  next.near_t_bits = entry.near_t_bits;
  next.payload_kind = entry.payload_kind;
  next.control = entry.control;
  // Kind -> byte count remains the checked existing typed-BVH mapping.
  switch (entry.payload_kind) {
    case typed_node::kInternalPayloadKind:
    case typed_node::kProceduralPayloadKind:
    case typed_node::kQuadPayloadKind:
      next.payload_byte_count = 64;
      break;
    case typed_node::kInstancePayloadKind:
      next.payload_byte_count = 128;
      break;
    default: return kStatusInvalidFrontier;
  }
  if (!short_stack::validate_entry(next)) return kStatusInvalidFrontier;
  if (next.payload_offset >= as_size_bytes ||
      next.payload_byte_count > as_size_bytes - next.payload_offset)
    return kStatusAsRange;
  *target = next;
  return kStatusOk;
}

status_kind install(array_v1 *array, uint32_t request_index, uint64_t owner,
                    uint64_t epoch, const image_v1 &image,
                    uint8_t frontier_valid_mask) {
  if (array == NULL || request_index >= kRequestCapacity || owner == 0 ||
      epoch == 0) return kStatusInvalidArgument;
  if (array->valid[request_index]) return kStatusSlotOccupied;
  if (epoch <= array->epoch[request_index]) return kStatusEpochReuse;
  row_v1 checked_row = {};
  const status_kind checked = decode_row(image, frontier_valid_mask,
                                         &checked_row);
  if (checked != kStatusOk) return checked;
  std::memcpy(array->ray[request_index], image.ray, kRayBytes);
  std::memcpy(array->active_as[request_index], image.active_as, kAsBytes);
  std::memcpy(array->instance[request_index], image.instance, kInstanceBytes);
  std::memcpy(array->frontier[request_index], image.frontier, kFrontierBytes);
  array->owner[request_index] = owner;
  array->epoch[request_index] = epoch;
  array->valid[request_index] = 1;
  array->control[request_index].prepared_valid = 0;
  array->prepared[request_index] = prepared_ray_v1();
  if (array->control_bindings_enabled && !array->unified_control_sram) {
    array->control[request_index].as_base = checked_row.active_as.device_base;
    array->control[request_index].hot_valid = checked_row.ray.hot_valid;
    array->ray[request_index][50] = 0; // ABI hole, no physical valid-bit copy.
  }
  return kStatusOk;
}

status_kind capture_control(array_v1 *array, uint32_t request_index,
                            uint64_t owner, uint64_t epoch,
                            const image_v1 &image, bool hot_write, bool as_write) {
  const status_kind checked = check_owner(array, request_index, owner, epoch);
  if (checked != kStatusOk) return checked;
  if (!array->control_bindings_enabled) return kStatusInvalidArgument;
  if (hot_write && (image.ray[50] & ~uint8_t{3})) return kStatusInvalidHotValid;
  if (array->unified_control_sram) return kStatusOk; // real write edge owns AS/hot
  control_binding_v1 next = array->control[request_index];
  if (hot_write) next.hot_valid = image.ray[50];
  if (as_write) {
    next.as_base = 0;
    for (unsigned i = 0; i < kAsBytes; ++i)
      next.as_base |= uint64_t(image.active_as[i]) << (8 * i);
  }
  array->control[request_index] = next;
  return kStatusOk;
}

status_kind read_control(const array_v1 &array, uint32_t request_index,
                         uint64_t owner, uint64_t epoch,
                         control_binding_v1 *binding) {
  const status_kind checked = check_owner(&array, request_index, owner, epoch);
  if (checked != kStatusOk) return checked;
  if (!array.control_bindings_enabled || !binding) return kStatusInvalidArgument;
  *binding = array.control[request_index];
  if (array.unified_control_sram) {
    binding->as_base = 0;
    for (unsigned i=0;i<kAsBytes;++i)
      binding->as_base |= uint64_t(array.active_as[request_index][i]) << (8*i);
    binding->hot_valid = array.ray[request_index][50];
  }
  return kStatusOk;
}

status_kind release(array_v1 *array, uint32_t request_index, uint64_t owner,
                    uint64_t epoch) {
  const status_kind checked = check_owner(array, request_index, owner, epoch);
  if (checked != kStatusOk) return checked;
  array->control[request_index] = control_binding_v1();
  array->valid[request_index] = 0;
  array->owner[request_index] = 0;
  return kStatusOk;
}

status_kind read_group(const array_v1 &array, uint32_t request_index,
                       uint64_t owner, uint64_t epoch, group_kind group,
                       uint8_t *bytes, size_t byte_capacity) {
  const status_kind checked = check_owner(&array, request_index, owner, epoch);
  if (checked != kStatusOk) return checked;
  const size_t count = group_bytes(group);
  if (bytes == NULL || count == 0 || byte_capacity < count)
    return kStatusInvalidArgument;
  std::memcpy(bytes, group_pointer(&array, request_index, group), count);
  // Compatibility view combines real SRAM operands and Control wires. Byte50
  // is not sourced from SRAM in the baseline Control-binding topology; the
  // unified-SRAM candidate restores the physical byte and bypasses this view.
  if (array.control_bindings_enabled && !array.unified_control_sram && group == kGroupRay)
    bytes[50] = array.control[request_index].hot_valid;
  return kStatusOk;
}

status_kind write_group(array_v1 *array, uint32_t request_index,
                        uint64_t owner, uint64_t epoch, group_kind group,
                        const uint8_t *bytes, size_t byte_count,
                        uint16_t ray_field_mask,
                        const prepared_ray_v1 *prepared) {
  const status_kind checked = check_owner(array, request_index, owner, epoch);
  if (checked != kStatusOk) return checked;
  const size_t count = group_bytes(group);
  if (bytes == NULL || count == 0 || byte_count != count)
    return kStatusInvalidArgument;
  if (group == kGroupRay && (bytes[50] & ~uint8_t{0x03}) != 0)
    return kStatusInvalidHotValid;
  if (group == kGroupRay && (ray_field_mask & ~uint16_t{0x1ff}))
    return kStatusInvalidMask;
  if (prepared && (!array->prepared_enabled || group != kGroupRay ||
                   (ray_field_mask & 7u) != 7u))
    return kStatusInvalidMask;
  std::memcpy(group_pointer(array, request_index, group), bytes, count);
  if (array->control_bindings_enabled && !array->unified_control_sram && group == kGroupRay)
    array->ray[request_index][50] = 0;
  if (array->prepared_enabled && group == kGroupRay && (ray_field_mask & 7u)) {
    array->control[request_index].prepared_valid = prepared != nullptr;
    if (prepared) array->prepared[request_index] = *prepared;
  }
  return kStatusOk;
}

status_kind read_prepared(const array_v1 &array, uint32_t request_index,
                         uint64_t owner, uint64_t epoch,
                         prepared_ray_v1 *prepared) {
  const status_kind checked = check_owner(&array, request_index, owner, epoch);
  if (checked != kStatusOk) return checked;
  if (!prepared) return kStatusInvalidArgument;
  if (!array.prepared_enabled || !array.control[request_index].prepared_valid)
    return kStatusPreparationNotReady;
  *prepared = array.prepared[request_index];
  return kStatusOk;
}

status_kind invalidate_prepared(array_v1 *array, uint32_t request_index,
                               uint64_t owner, uint64_t epoch) {
  const status_kind checked = check_owner(array, request_index, owner, epoch);
  if (checked != kStatusOk) return checked;
  array->control[request_index].prepared_valid = 0;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusInvalidMask: return "invalid_mask";
    case kStatusInvalidHotValid: return "invalid_hot_valid";
    case kStatusInvalidFrontier: return "invalid_frontier";
    case kStatusAsRange: return "as_range";
    case kStatusSlotOccupied: return "slot_occupied";
    case kStatusOwnerMismatch: return "owner_mismatch";
    case kStatusEpochReuse: return "epoch_reuse";
    case kStatusPreparationNotReady: return "preparation_not_ready";
  }
  return "unknown";
}

}  // namespace private_state_139
}  // namespace v05
}  // namespace rtcore
