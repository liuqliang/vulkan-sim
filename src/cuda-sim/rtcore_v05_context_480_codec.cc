#include "rtcore_v05_context_480_codec.h"

#include <cstring>

namespace rtcore {
namespace v05 {
namespace context_480 {
namespace {

bool little_endian() {
  const uint16_t value = 1;
  return *reinterpret_cast<const uint8_t *>(&value) == 1;
}

bool zero_bytes(const void *source, size_t bytes) {
  const uint8_t *p = static_cast<const uint8_t *>(source);
  for (size_t i = 0; i < bytes; ++i) {
    if (p[i] != 0) return false;
  }
  return true;
}

bool region_bounds(region_kind region, uint16_t *offset, uint16_t *bytes) {
  if (offset == NULL || bytes == NULL) return false;
  switch (region) {
    case kB: *offset = kBOffset; *bytes = 96; return true;
    case kC: *offset = kCOffset; *bytes = 64; return true;
    case kT: *offset = kTOffset; *bytes = 192; return true;
    case kE: *offset = kEOffset; *bytes = 64; return true;
    case kR: *offset = kROffset; *bytes = 32; return true;
    default: return false;
  }
}

void add_bytes(access_plan_v1 *plan, uint16_t first, uint16_t bytes) {
  for (uint16_t byte = first; byte < first + bytes; ++byte) {
    const uint16_t sector = byte / kSectorBytes;
    const uint32_t bit = uint32_t{1} << (byte % kSectorBytes);
    if ((plan->byte_masks[sector] & bit) == 0) {
      if (plan->byte_masks[sector] == 0) ++plan->sector_count;
      plan->byte_masks[sector] |= bit;
      ++plan->useful_bytes;
    }
  }
}

status_kind controls_from_record(region_kind region, const void *record,
                                 uint32_t *valid_fields,
                                 uint8_t *state_flags,
                                 uint8_t *entry_valid_mask) {
  *valid_fields = 0;
  *state_flags = 0;
  *entry_valid_mask = 0;
  switch (region) {
    case kB: {
      const input_b_v1 &b = *static_cast<const input_b_v1 *>(record);
      return zero_bytes(b.reserved_zero0, sizeof(b.reserved_zero0)) &&
                     zero_bytes(b.reserved_zero1, sizeof(b.reserved_zero1))
                 ? kStatusOk : kStatusInvalidReserved;
    }
    case kC: {
      const committed_c_v1 &c =
          *static_cast<const committed_c_v1 *>(record);
      if (!valid_committed_control(c.valid_fields)) return kStatusInvalidControl;
      *valid_fields = c.valid_fields;
      if ((c.valid_fields & 1u) != 0) {
        return c.geometry_type >= 1 && c.geometry_type <= 2 &&
                       c.attribute_word_count <= 4 &&
                       c.attribute_location <= 2 &&
                       c.attribute_format <= 2 &&
                       (c.policy_flags & ~1u) == 0
                   ? kStatusOk : kStatusInvalidControl;
      }
      return c.geometry_type == 0 && c.attribute_word_count == 0 &&
                     c.attribute_location == 0 &&
                     c.attribute_format == 0 && c.policy_flags == 0
                 ? kStatusOk : kStatusInvalidControl;
    }
    case kT: {
      const checkpoint_t_v1 &t =
          *static_cast<const checkpoint_t_v1 *>(record);
      *state_flags = t.state_flags;
      *entry_valid_mask = t.entry_valid_mask;
      if (t.stack_count > 6 || t.stack_top > 5 ||
          t.reserved_zero0 != 0 ||
          !zero_bytes(t.reserved_zero1, sizeof(t.reserved_zero1)) ||
          !zero_bytes(t.reserved_zero2, sizeof(t.reserved_zero2)) ||
          !zero_bytes(t.reserved_zero3, sizeof(t.reserved_zero3))) {
        return kStatusInvalidControl;
      }
      return kStatusOk;
    }
    case kE: {
      const event_e_v1 &e = *static_cast<const event_e_v1 *>(record);
      *valid_fields = e.valid_fields;
      return e.event_kind >= 1 && e.event_kind <= 6
                 ? kStatusOk : kStatusInvalidControl;
    }
    case kR: {
      const return_r_v1 &r = *static_cast<const return_r_v1 *>(record);
      *valid_fields = r.valid_fields;
      return zero_bytes(r.reserved_zero, sizeof(r.reserved_zero))
                 ? kStatusOk : kStatusInvalidReserved;
    }
    default: return kStatusInvalidArgument;
  }
}

}  // namespace

uint64_t lane_address(uint64_t task_base, uint8_t lane) {
  return lane < kLaneCount
             ? task_base + warp_prefix() + static_cast<uint64_t>(lane) * lane_stride()
             : 0;
}

status_kind make_read_plan(region_kind region, uint32_t valid_fields,
                           uint8_t state_flags, uint8_t entry_valid_mask,
                           access_plan_v1 *plan) {
  if (plan == NULL) return kStatusInvalidArgument;
  *plan = access_plan_v1();
  switch (region) {
    case kB:
      if (valid_fields || state_flags || entry_valid_mask)
        return kStatusInvalidControl;
      add_bytes(plan, kBOffset, 38);
      add_bytes(plan, kBOffset + 40, 48);
      break;
    case kC:
      if (!valid_committed_control(valid_fields) || state_flags || entry_valid_mask)
        return kStatusInvalidControl;
      add_bytes(plan, kCOffset, 4);
      if (valid_fields & 1u) add_bytes(plan, kCOffset + 4, 16);
      if (valid_fields & 2u) add_bytes(plan, kCOffset + 20, 20);
      if (valid_fields & 4u) add_bytes(plan, kCOffset + 40, 16);
      if (valid_fields & 1u) add_bytes(plan, kCOffset + 56, 8);
      break;
    case kT:
      if (valid_fields || (entry_valid_mask & ~0x3fu))
        return kStatusInvalidControl;
      add_bytes(plan, kTOffset, 8);
      add_bytes(plan, kTOffset + 8, 44);
      add_bytes(plan, kTOffset + 56, 8);
      if (state_flags & 0x80u) add_bytes(plan, kTOffset + 64, 20);
      for (uint8_t entry = 0; entry < 6; ++entry) {
        if (entry_valid_mask & (1u << entry))
          add_bytes(plan, kTOffset + 88 + entry * 10, 10);
      }
      if (state_flags & 0x08u) add_bytes(plan, kTOffset + 148, 10);
      if (state_flags & 0x10u) add_bytes(plan, kTOffset + 158, 10);
      if (state_flags & 0x20u) add_bytes(plan, kTOffset + 168, 16);
      break;
    case kE:
      if ((valid_fields & ~0x1fu) || state_flags || entry_valid_mask)
        return kStatusInvalidControl;
      add_bytes(plan, kEOffset, 8);
      if (valid_fields & 1u) add_bytes(plan, kEOffset + 8, 4);
      if (valid_fields & 2u) add_bytes(plan, kEOffset + 12, 8);
      if (valid_fields & 4u) add_bytes(plan, kEOffset + 20, 20);
      if (valid_fields & 0x10u) add_bytes(plan, kEOffset + 40, 8);
      if (valid_fields & 8u) add_bytes(plan, kEOffset + 48, 16);
      break;
    case kR:
      if ((valid_fields & ~7u) || state_flags || entry_valid_mask)
        return kStatusInvalidControl;
      add_bytes(plan, kROffset + 4, 4);
      if (valid_fields & 1u) add_bytes(plan, kROffset, 4);
      break;
    default: return kStatusInvalidArgument;
  }
  return kStatusOk;
}

status_kind make_write_plan(region_kind region, uint32_t valid_fields,
                            uint8_t state_flags, uint8_t entry_valid_mask,
                            access_plan_v1 *plan) {
  return make_read_plan(region, valid_fields, state_flags,
                        entry_valid_mask, plan);
}

status_kind write_region(task_image_v1 *image, uint8_t lane,
                         region_kind region, const void *record,
                         size_t record_bytes) {
  uint16_t offset = 0, bytes = 0;
  if (image == NULL || record == NULL || lane >= kLaneCount ||
      !region_bounds(region, &offset, &bytes) || record_bytes != bytes)
    return kStatusInvalidArgument;
  if (!little_endian()) return kStatusUnsupportedEndian;
  uint32_t valid_fields = 0;
  uint8_t state_flags = 0, entry_valid_mask = 0;
  status_kind status = controls_from_record(region, record, &valid_fields,
                                            &state_flags, &entry_valid_mask);
  if (status != kStatusOk) return status;
  access_plan_v1 plan = {};
  status = make_write_plan(region, valid_fields, state_flags,
                           entry_valid_mask, &plan);
  if (status != kStatusOk) return status;
  const uint16_t lane_offset = kWarpBytes + lane * kLaneBytes;
  const uint8_t *source = static_cast<const uint8_t *>(record);
  for (uint16_t byte = offset; byte < offset + bytes; ++byte) {
    if (plan.byte_masks[byte / kSectorBytes] &
        (uint32_t{1} << (byte % kSectorBytes))) {
      image->bytes[lane_offset + byte] = source[byte - offset];
    }
  }
  return kStatusOk;
}

status_kind read_region(const task_image_v1 &image, uint8_t lane,
                        region_kind region, void *record,
                        size_t record_bytes) {
  uint16_t offset = 0, bytes = 0;
  if (record == NULL || lane >= kLaneCount ||
      !region_bounds(region, &offset, &bytes) || record_bytes != bytes)
    return kStatusInvalidArgument;
  if (!little_endian()) return kStatusUnsupportedEndian;
  const uint16_t lane_offset = kWarpBytes + lane * kLaneBytes;
  const uint8_t *source = image.bytes + lane_offset + offset;
  uint32_t valid_fields = 0;
  uint8_t state_flags = 0, entry_valid_mask = 0;
  if (region == kC || region == kE || region == kR) {
    const uint16_t control_offset = region == kC ? 0 :
                                    region == kE ? 4 : 4;
    std::memcpy(&valid_fields, source + control_offset, 4);
  } else if (region == kT) {
    entry_valid_mask = source[2];
    state_flags = source[3];
  }
  access_plan_v1 plan = {};
  status_kind status = make_read_plan(region, valid_fields, state_flags,
                                      entry_valid_mask, &plan);
  if (status != kStatusOk) return status;
  std::memset(record, 0, bytes);
  uint8_t *destination = static_cast<uint8_t *>(record);
  for (uint16_t byte = offset; byte < offset + bytes; ++byte) {
    if (plan.byte_masks[byte / kSectorBytes] &
        (uint32_t{1} << (byte % kSectorBytes))) {
      destination[byte - offset] = source[byte - offset];
    }
  }
  return controls_from_record(region, record, &valid_fields, &state_flags,
                              &entry_valid_mask);
}

static status_kind transactions_from_access_plan(
    uint64_t task_base, uint8_t lane, const access_plan_v1 &access,
    uint16_t region_offset, const uint8_t *record,
    transaction_plan_v1 *output) {
  if (output == NULL || lane >= kLaneCount || task_base % task_alignment() != 0 ||
      task_base > UINT64_MAX - task_stride()) {
    return kStatusInvalidArgument;
  }
  *output = transaction_plan_v1();
  const uint64_t lane_base = lane_address(task_base, lane);
  for (uint16_t sector = 0; sector < kSectorCount; ++sector) {
    const uint32_t mask = access.byte_masks[sector];
    if (mask == 0) continue;
    if (output->count >= kMaxRegionTransactions) {
      *output = transaction_plan_v1();
      return kStatusInvalidControl;
    }
    sector_transaction_v1 &transaction =
        output->transactions[output->count++];
    transaction.aligned_32b_address =
        lane_base + static_cast<uint64_t>(sector) * kSectorBytes;
    transaction.byte_mask = mask;
    if (record != NULL) {
      for (uint8_t byte = 0; byte < kSectorBytes; ++byte) {
        if ((mask & (uint32_t{1} << byte)) == 0) continue;
        const uint16_t lane_byte = sector * kSectorBytes + byte;
        transaction.payload[byte] = record[lane_byte - region_offset];
      }
    }
  }
  output->useful_bytes = access.useful_bytes;
  return output->count == access.sector_count ? kStatusOk
                                               : kStatusInvalidControl;
}

status_kind make_read_transactions(uint64_t task_base, uint8_t lane,
                                   region_kind region,
                                   uint32_t valid_fields,
                                   uint8_t state_flags,
                                   uint8_t entry_valid_mask,
                                   transaction_plan_v1 *output) {
  uint16_t offset = 0, bytes = 0;
  if (output == NULL || !region_bounds(region, &offset, &bytes))
    return kStatusInvalidArgument;
  if (!little_endian()) return kStatusUnsupportedEndian;
  access_plan_v1 access = {};
  const status_kind status = make_read_plan(
      region, valid_fields, state_flags, entry_valid_mask, &access);
  if (status != kStatusOk) return status;
  return transactions_from_access_plan(task_base, lane, access, offset,
                                       NULL, output);
}

status_kind make_write_transactions(uint64_t task_base, uint8_t lane,
                                    region_kind region, const void *record,
                                    size_t record_bytes,
                                    transaction_plan_v1 *output) {
  uint16_t offset = 0, bytes = 0;
  if (output == NULL || record == NULL ||
      !region_bounds(region, &offset, &bytes) || record_bytes != bytes)
    return kStatusInvalidArgument;
  if (!little_endian()) return kStatusUnsupportedEndian;
  uint32_t valid_fields = 0;
  uint8_t state_flags = 0, entry_valid_mask = 0;
  const status_kind control = controls_from_record(
      region, record, &valid_fields, &state_flags, &entry_valid_mask);
  if (control != kStatusOk) return control;
  access_plan_v1 access = {};
  const status_kind status = make_write_plan(
      region, valid_fields, state_flags, entry_valid_mask, &access);
  if (status != kStatusOk) return status;
  return transactions_from_access_plan(
      task_base, lane, access, offset,
      static_cast<const uint8_t *>(record), output);
}

static void retain_resident_t_fields(access_plan_v1 *plan) {
  static const uint32_t masks[6] = {
      0xffffffffu, 0xff0fffffu, 0x000fffffu, 0u, 0xfff00000u, 0x00ffffffu};
  plan->sector_count = 0; plan->useful_bytes = 0;
  for (unsigned sector = 0; sector < 6; ++sector) {
    auto &mask = plan->byte_masks[kTOffset / 32 + sector];
    mask &= masks[sector];
    plan->sector_count += mask != 0;
    plan->useful_bytes += __builtin_popcount(mask);
  }
}

status_kind make_resident_t_read_transactions(uint64_t task_base, uint8_t lane,
                                             transaction_plan_v1 *output) {
  if (!output) return kStatusInvalidArgument;
  if (!little_endian()) return kStatusUnsupportedEndian;
  access_plan_v1 access = {};
  // Fixed union; this is an access plan, not fabricated request Control.
  const auto status = make_read_plan(kT, 0, 0xff, 0x3f, &access);
  if (status != kStatusOk) return status;
  retain_resident_t_fields(&access);
  return transactions_from_access_plan(task_base, lane, access, kTOffset, NULL, output);
}

status_kind make_resident_t_write_transactions(uint64_t task_base, uint8_t lane,
                                              const checkpoint_t_v1 &record,
                                              transaction_plan_v1 *output) {
  if (!output) return kStatusInvalidArgument;
  if (!little_endian()) return kStatusUnsupportedEndian;
  uint32_t fields = 0; uint8_t flags = 0, entries = 0;
  const auto control = controls_from_record(kT, &record, &fields, &flags, &entries);
  if (control != kStatusOk) return control;
  access_plan_v1 access = {};
  const auto status = make_write_plan(kT, fields, flags, entries, &access);
  if (status != kStatusOk) return status;
  retain_resident_t_fields(&access);
  return transactions_from_access_plan(task_base, lane, access, kTOffset,
      reinterpret_cast<const uint8_t *>(&record), output);
}

}  // namespace context_480
}  // namespace v05
}  // namespace rtcore
