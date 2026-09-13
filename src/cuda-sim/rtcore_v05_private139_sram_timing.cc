#include "rtcore_v05_private139_sram_timing.h"

#include <cstring>

namespace rtcore {
namespace v05 {
namespace private139_sram_timing {
namespace {

static const unsigned kPortCapacity =
    private_state::kGroupCount * 16 * 6;

uint8_t fragment_mask(layout_kind layout, unsigned group,
                      uint16_t fields) {
  if (fields == 0) return 0;
  if (group != private_state::kGroupFrontier || layout == kLayoutB0)
    return 1;
  if (layout == kLayoutF10N) return static_cast<uint8_t>(fields);
  uint8_t result = 0;
  for (unsigned fragment = 0; fragment != 3; ++fragment)
    if ((fields & (uint16_t{3} << (2 * fragment))) != 0)
      result |= uint8_t{1} << fragment;
  return result;
}

unsigned port_id(const model_v1 &model, const operation_slot_v1 &slot,
                 unsigned group, unsigned fragment) {
  const unsigned bank = slot.request_index % model.banks[group];
  const unsigned independent_slice =
      group == private_state::kGroupFrontier &&
              model.layout == kLayoutF20P
          ? fragment
          : 0;
  return group * 96 + bank * 6 + independent_slice;
}

uint16_t fragment_fields(layout_kind layout, unsigned group,
                         unsigned fragment, uint16_t fields) {
  if (group != private_state::kGroupFrontier || layout == kLayoutB0)
    return fields;
  if (layout == kLayoutF10N)
    return fields & (uint16_t{1} << fragment);
  return fields & (uint16_t{3} << (2 * fragment));
}

uint16_t physical_bytes(layout_kind layout, unsigned group) {
  if (group == private_state::kGroupFrontier) {
    if (layout == kLayoutF20N || layout == kLayoutF20P) return 20;
    if (layout == kLayoutF10N) return 10;
  }
  return static_cast<uint16_t>(private_state::group_bytes(
      static_cast<private_state::group_kind>(group)));
}

bool all_ready(const operation_slot_v1 &slot) {
  for (unsigned group = 0; group != private_state::kGroupCount; ++group)
    if (slot.ready[group] != slot.required[group]) return false;
  return true;
}

unsigned free_inflight(const model_v1 &model) {
  for (unsigned i = 0; i != kInFlightCapacity; ++i)
    if (!model.inflight[i].valid) return i;
  return kInFlightCapacity;
}

}  // namespace

status_kind initialize(model_v1 *model, layout_kind layout) {
  if (model == NULL || layout > kLayoutF10N) return kStatusInvalidArgument;
  std::memset(model, 0, sizeof(*model));
  model->layout = layout;
  model->banks[private_state::kGroupRay] = 4;
  model->banks[private_state::kGroupAs] = 4;
  model->banks[private_state::kGroupInstance] = 2;
  model->banks[private_state::kGroupFrontier] = 8;
  model->read_latency = 2;
  model->write_latency = 1;
  model->response_ports = 4;
  model->initialized = 1;
  return kStatusOk;
}

status_kind reserve(model_v1 *model, uint32_t request_index,
                    uint64_t owner, uint64_t epoch,
                    const fields::plan_v1 &plan, uint8_t *slot_id) {
  if (model == NULL || !model->initialized || slot_id == NULL ||
      request_index >= private_state::kRequestCapacity || owner == 0 ||
      epoch == 0) return kStatusInvalidArgument;
  for (unsigned i = 0; i != kOperationSlots; ++i)
    if (model->slots[i].active &&
        model->slots[i].request_index == request_index)
      return kStatusRequestBusy;
  unsigned free = kOperationSlots;
  for (unsigned i = 0; i != kOperationSlots; ++i)
    if (!model->slots[i].active) { free = i; break; }
  if (free == kOperationSlots) return kStatusNoSlot;
  operation_slot_v1 next = {};
  next.active = 1;
  next.age = model->next_age + 1;
  next.owner = owner;
  next.epoch = epoch;
  next.request_index = request_index;
  for (unsigned group = 0; group != private_state::kGroupCount; ++group) {
    if ((plan.private_reads[group] & ~fields::full_field_mask(
             static_cast<private_state::group_kind>(group))) != 0 ||
        (plan.write_ceiling[group] & ~fields::full_field_mask(
             static_cast<private_state::group_kind>(group))) != 0)
      return kStatusInvalidArgument;
    next.field_masks[group] = plan.private_reads[group];
    next.write_ceiling[group] = plan.write_ceiling[group];
    next.required[group] = fragment_mask(model->layout, group,
                                         plan.private_reads[group]);
  }
  for (unsigned group = 0; group != private_state::kGroupCount; ++group)
    model->counters.demand[group] +=
        __builtin_popcount(next.required[group]);
  model->next_age = next.age;
  model->slots[free] = next;
  *slot_id = static_cast<uint8_t>(free);
  return kStatusOk;
}

bool operands_ready(const model_v1 &model, uint8_t slot_id) {
  return slot_id < kOperationSlots && model.slots[slot_id].active &&
         !model.slots[slot_id].committing && all_ready(model.slots[slot_id]);
}

status_kind begin_commit(model_v1 *model, uint8_t slot_id,
                         const uint16_t write_masks[private_state::kGroupCount]) {
  if (model == NULL || !model->initialized || slot_id >= kOperationSlots ||
      write_masks == NULL || !model->slots[slot_id].active)
    return kStatusInvalidArgument;
  if (!operands_ready(*model, slot_id)) return kStatusNotReady;
  operation_slot_v1 &slot = model->slots[slot_id];
  for (unsigned group = 0; group != private_state::kGroupCount; ++group)
    if ((write_masks[group] & ~slot.write_ceiling[group]) != 0)
      return kStatusInvalidWrite;
  slot.committing = 1;
  for (unsigned group = 0; group != private_state::kGroupCount; ++group) {
    slot.field_masks[group] = write_masks[group];
    slot.required[group] = fragment_mask(model->layout, group,
                                         write_masks[group]);
    slot.issued[group] = 0;
    slot.ready[group] = 0;
    model->counters.demand[group] +=
        __builtin_popcount(slot.required[group]);
  }
  return kStatusOk;
}

bool commit_ready(const model_v1 &model, uint8_t slot_id) {
  return slot_id < kOperationSlots && model.slots[slot_id].active &&
         model.slots[slot_id].committing && all_ready(model.slots[slot_id]);
}

status_kind release(model_v1 *model, uint8_t slot_id) {
  if (model == NULL || !model->initialized || slot_id >= kOperationSlots ||
      !model->slots[slot_id].active) return kStatusInvalidArgument;
  if (!commit_ready(*model, slot_id)) return kStatusNotReady;
  model->slots[slot_id] = {};
  return kStatusOk;
}

status_kind step(model_v1 *model, uint64_t cycle) {
  if (model == NULL || !model->initialized) return kStatusInvalidArgument;
  if ((!model->cycle_started && cycle != 0) ||
      (model->cycle_started && cycle != model->last_cycle + 1))
    return kStatusInvalidCycle;
  model->cycle_started = 1;
  model->last_cycle = cycle;
  unsigned responses = 0;
  bool response_waiting = false;
  for (unsigned i = 0; i != kInFlightCapacity; ++i) {
    inflight_v1 &flight = model->inflight[i];
    if (!flight.valid || flight.due_cycle > cycle) continue;
    if (responses == model->response_ports) {
      response_waiting = true;
      continue;
    }
    operation_slot_v1 &slot = model->slots[flight.slot];
    if (!slot.active) return kStatusInvalidArgument;
    slot.ready[flight.group] |= uint8_t{1} << flight.fragment;
    flight.valid = 0;
    ++responses;
  }
  if (response_waiting) ++model->counters.response_port_full_cycles;

  // Choose the oldest pending access independently for every physical port.
  // A blocked old access occupies only its own bank; younger accesses to
  // other banks can pass it. All group grants remain finite and explicit.
  int winner[kPortCapacity];
  for (unsigned port = 0; port != kPortCapacity; ++port) winner[port] = -1;
  for (unsigned s = 0; s != kOperationSlots; ++s) {
    const operation_slot_v1 &slot = model->slots[s];
    if (!slot.active) continue;
    for (unsigned g = 0; g != private_state::kGroupCount; ++g) {
      const uint8_t pending = slot.required[g] & ~slot.issued[g];
      for (unsigned f = 0; f != 6; ++f) {
        if ((pending & (uint8_t{1} << f)) == 0) continue;
        const unsigned port = port_id(*model, slot, g, f);
        const int old = winner[port];
        const int candidate = static_cast<int>(s * 32 + g * 8 + f);
        if (old == -1 || slot.age < model->slots[old / 32].age) {
          if (old != -1) ++model->counters.bank_conflicts[g];
          winner[port] = candidate;
        } else {
          ++model->counters.bank_conflicts[g];
        }
      }
    }
  }
  for (unsigned port = 0; port != kPortCapacity; ++port) {
    if (winner[port] == -1) continue;
    const unsigned flight_index = free_inflight(*model);
    if (flight_index == kInFlightCapacity) {
      ++model->counters.inflight_full_cycles;
      break;
    }
    const unsigned encoded = static_cast<unsigned>(winner[port]);
    const unsigned s = encoded / 32;
    const unsigned g = (encoded % 32) / 8;
    const unsigned f = encoded % 8;
    operation_slot_v1 &slot = model->slots[s];
    slot.issued[g] |= uint8_t{1} << f;
    inflight_v1 &flight = model->inflight[flight_index];
    flight.valid = 1;
    flight.slot = static_cast<uint8_t>(s);
    flight.group = static_cast<uint8_t>(g);
    flight.fragment = static_cast<uint8_t>(f);
    flight.due_cycle = cycle +
        (slot.committing ? model->write_latency : model->read_latency);
    ++model->counters.grants[g];
    model->counters.useful_bytes[g] += fields::field_bytes(
        static_cast<private_state::group_kind>(g),
        fragment_fields(model->layout, g, f, slot.field_masks[g]));
    model->counters.activated_bytes[g] += physical_bytes(model->layout, g);
  }
  return kStatusOk;
}

}  // namespace private139_sram_timing
}  // namespace v05
}  // namespace rtcore
