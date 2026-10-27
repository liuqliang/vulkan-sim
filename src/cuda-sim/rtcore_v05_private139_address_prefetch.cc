#include "rtcore_v05_private139_address_prefetch.h"

#include <climits>
#include <cstring>

namespace rtcore {
namespace v05 {
namespace private139_address_prefetch {
namespace {

bool valid_bank_count(uint8_t count) {
  return count == 1 || count == 2 || count == 4 || count == 8;
}

bool valid_target(uint8_t target) {
  return target == request_control::kTargetNode ||
         target == request_control::kTargetPrimitive ||
         target == request_control::kTargetInstance ||
         target == request_control::kTargetProcedural;
}

bool target_matches_payload(uint8_t target, uint8_t payload_kind) {
  if (target == request_control::kTargetNode)
    return payload_kind == typed_node::kInternalPayloadKind;
  if (target == request_control::kTargetInstance)
    return payload_kind == typed_node::kInstancePayloadKind;
  if (target == request_control::kTargetProcedural)
    return payload_kind == typed_node::kProceduralPayloadKind;
  if (target == request_control::kTargetPrimitive)
    return payload_kind == typed_node::kProceduralPayloadKind ||
           payload_kind == typed_node::kQuadPayloadKind;
  return false;
}

bool valid_common_nomination(const model_v1 &model,
                             const nomination_v1 &nomination) {
  return model.initialized == 1 && nomination.owner != 0 &&
         nomination.private_epoch != 0 &&
         nomination.request_mutation_epoch != 0 && nomination.age != 0 &&
         nomination.request_index < private_state::kRequestCapacity &&
         valid_target(nomination.target) &&
         nomination.selected_entry_valid == 0 &&
         nomination.reserved_zero[0] == 0;
}

bool private_owner_matches(const private_state::array_v1 &array,
                           const nomination_v1 &nomination) {
  const uint32_t request_index = nomination.request_index;
  return request_index < private_state::kRequestCapacity &&
         array.valid[request_index] == 1 &&
         array.owner[request_index] == nomination.owner &&
         array.epoch[request_index] == nomination.private_epoch;
}

status_kind form_address(const private_state::array_v1 &array,
                         const nomination_v1 &nomination,
                         address_ready_v1 *ready) {
  if (!private_owner_matches(array, nomination)) return kStatusOwnerMismatch;
  private_state::image_v1 image = {};
  if (array.control_bindings_enabled) {
    private_state::control_binding_v1 binding = {};
    if (private_state::read_control(array, nomination.request_index,
            nomination.owner, nomination.private_epoch, &binding) != private_state::kStatusOk)
      return kStatusOwnerMismatch;
    for (unsigned i = 0; i < private_state::kAsBytes; ++i)
      image.active_as[i] = uint8_t(binding.as_base >> (8 * i));
    image.ray[50] = binding.hot_valid;
  } else {
  if (private_state::read_group(
          array, nomination.request_index, nomination.owner,
          nomination.private_epoch, private_state::kGroupAs,
          image.active_as, sizeof(image.active_as)) != private_state::kStatusOk ||
      private_state::read_group(
          array, nomination.request_index, nomination.owner,
          nomination.private_epoch, private_state::kGroupRay,
          image.ray, sizeof(image.ray)) != private_state::kStatusOk)
    return kStatusOwnerMismatch;
  }
  if (private_state::read_group(
          array, nomination.request_index, nomination.owner,
          nomination.private_epoch, private_state::kGroupFrontier,
          image.frontier, sizeof(image.frontier)) != private_state::kStatusOk)
    return kStatusOwnerMismatch;

  private_state::row_v1 row = {};
  const uint8_t frontier_mask = static_cast<uint8_t>(
      uint8_t{1} << nomination.selected_frontier_index);
  if (private_state::decode_row(image, frontier_mask, &row) !=
      private_state::kStatusOk)
    return kStatusInvalidFrontier;

  short_stack::entry_v0 selected = {};
  if (private_state::expand_frontier_entry(
          row.frontier[nomination.selected_frontier_index],
          private_state::kMaximumAsBytes, &selected) !=
          private_state::kStatusOk)
      return kStatusInvalidFrontier;
  if (!short_stack::validate_entry(selected)) return kStatusInvalidFrontier;
  if (short_stack::control_kind(selected.control) !=
      short_stack::kEntryDirectTarget)
    return kStatusInvalidFrontier;
  if (!target_matches_payload(nomination.target, selected.payload_kind))
    return kStatusInvalidTarget;
  if (row.active_as.device_base > UINT64_MAX - selected.payload_offset)
    return kStatusAddressOverflow;
  const uint64_t address = row.active_as.device_base + selected.payload_offset;
  if (address == 0 || (address & uint64_t{0x3f}) != 0)
    return kStatusInvalidFrontier;

  address_ready_v1 next = {};
  next.owner = nomination.owner;
  next.private_epoch = nomination.private_epoch;
  next.request_mutation_epoch = nomination.request_mutation_epoch;
  next.age = nomination.age;
  next.bvh_address = address;
  next.request_index = nomination.request_index;
  next.transaction_bytes = selected.payload_byte_count;
  next.target = nomination.target;
  next.selected_frontier_index = nomination.selected_frontier_index;
  next.payload_kind = selected.payload_kind;
  next.committed_hot_valid = row.ray.hot_valid & 1u;
  *ready = next;
  return kStatusOk;
}

}  // namespace

status_kind initialize(model_v1 *model, uint8_t bank_count,
                       uint8_t read_latency) {
  if (model == NULL || !valid_bank_count(bank_count) || read_latency == 0)
    return kStatusInvalidArgument;
  std::memset(model, 0, sizeof(*model));
  model->bank_count = bank_count;
  model->read_latency = read_latency;
  model->initialized = 1;
  return kStatusOk;
}

uint8_t bank_for_request(const model_v1 &model, uint32_t request_index) {
  return model.initialized == 1 && model.bank_count != 0 &&
                 request_index < private_state::kRequestCapacity
             ? static_cast<uint8_t>(request_index % model.bank_count)
             : 0xffu;
}

status_kind issue_nonroot(model_v1 *model,
                          const private_state::array_v1 &array,
                          const nomination_v1 &nomination,
                          uint64_t cycle) {
  if (model == NULL || !valid_common_nomination(*model, nomination) ||
      nomination.selected_frontier_index >= short_stack::kLogicalCapacity)
    return kStatusInvalidArgument;
  ++model->counters.eligible;
  ++model->counters.attempts;
  if (!private_owner_matches(array, nomination)) return kStatusOwnerMismatch;
  const uint8_t bank = bank_for_request(*model, nomination.request_index);
  if (bank >= model->bank_count) return kStatusInvalidArgument;
  bank_register_v1 &slot = model->banks[bank];
  if (slot.state != kRegisterFree) {
    ++model->counters.register_full;
    return kStatusBankBusy;
  }
  slot = bank_register_v1();
  slot.state = kRegisterInflight;
  slot.nomination = nomination;
  slot.due_cycle = cycle + model->read_latency;
  ++model->counters.grants;
  model->counters.useful_private_bytes +=
      (array.control_bindings_enabled ? 0u : private_state::kAsBytes + 1u) +
      private_state::kFrontierEntryBytes;
  return kStatusOk;
}

status_kind publish_bootstrap(model_v1 *model,
                              const nomination_v1 &nomination,
                              uint64_t bvh_address,
                              uint8_t payload_kind,
                              uint16_t transaction_bytes) {
  const bool context_b = nomination.target == request_control::kTargetInstance &&
      payload_kind == typed_node::kInstancePayloadKind && transaction_bytes == 64;
  if (model == NULL || !valid_common_nomination(*model, nomination) ||
      nomination.selected_frontier_index != kNoFrontierIndex ||
      bvh_address == 0 || (bvh_address & uint64_t{context_b ? 0x1fu : 0x3fu}) != 0 ||
      !target_matches_payload(nomination.target, payload_kind) ||
      ((!context_b && (transaction_bytes != 64 ||
        payload_kind == typed_node::kInstancePayloadKind)) &&
       (transaction_bytes != 128 ||
        payload_kind != typed_node::kInstancePayloadKind)))
    return kStatusInvalidArgument;
  const uint8_t bank = bank_for_request(*model, nomination.request_index);
  if (bank >= model->bank_count) return kStatusInvalidArgument;
  bank_register_v1 &slot = model->banks[bank];
  if (slot.state != kRegisterFree) {
    ++model->counters.register_full;
    return kStatusBankBusy;
  }
  address_ready_v1 next = {};
  next.owner = nomination.owner;
  next.private_epoch = nomination.private_epoch;
  next.request_mutation_epoch = nomination.request_mutation_epoch;
  next.age = nomination.age;
  next.bvh_address = bvh_address;
  next.request_index = nomination.request_index;
  next.transaction_bytes = transaction_bytes;
  next.target = nomination.target;
  next.selected_frontier_index = nomination.selected_frontier_index;
  next.payload_kind = payload_kind;
  next.committed_hot_valid = 0;
  slot = bank_register_v1();
  slot.state = kRegisterAddressReady;
  slot.ready = next;
  ++model->counters.bootstrap_publishes;
  return kStatusOk;
}

status_kind publish_successor(model_v1 *model,
                             const private_state::array_v1 &array,
                             const nomination_v1 &nomination,
                             const short_stack::entry_v0 &entry) {
  if (model == NULL || !valid_common_nomination(*model, nomination) ||
      !array.control_bindings_enabled ||
      nomination.selected_frontier_index >= short_stack::kLogicalCapacity ||
      !short_stack::validate_entry(entry) ||
      short_stack::control_kind(entry.control) != short_stack::kEntryDirectTarget ||
      !target_matches_payload(nomination.target, entry.payload_kind))
    return kStatusInvalidArgument;
  private_state::control_binding_v1 binding = {};
  if (private_state::read_control(array, nomination.request_index,
          nomination.owner, nomination.private_epoch, &binding) != private_state::kStatusOk)
    return kStatusOwnerMismatch;
  if (binding.as_base > UINT64_MAX - entry.payload_offset)
    return kStatusAddressOverflow;
  const uint64_t address = binding.as_base + entry.payload_offset;
  if (address == 0 || (address & UINT64_C(63)) != 0)
    return kStatusInvalidFrontier;
  const uint8_t bank = bank_for_request(*model, nomination.request_index);
  bank_register_v1 &slot = model->banks[bank];
  if (slot.state != kRegisterFree) {
    ++model->counters.register_full;
    return kStatusBankBusy;
  }
  address_ready_v1 ready = {};
  ready.owner = nomination.owner;
  ready.private_epoch = nomination.private_epoch;
  ready.request_mutation_epoch = nomination.request_mutation_epoch;
  ready.age = nomination.age;
  ready.bvh_address = address;
  ready.request_index = nomination.request_index;
  ready.transaction_bytes = entry.payload_byte_count;
  ready.target = nomination.target;
  ready.selected_frontier_index = nomination.selected_frontier_index;
  ready.payload_kind = entry.payload_kind;
  ready.committed_hot_valid = binding.hot_valid & 1u;
  slot = bank_register_v1();
  slot.state = kRegisterAddressReady;
  slot.ready = ready;
  ++model->counters.successor_publishes;
  return kStatusOk;
}

status_kind step(model_v1 *model, const private_state::array_v1 &array,
                 uint64_t cycle) {
  if (model == NULL || model->initialized != 1)
    return kStatusInvalidArgument;
  if (model->cycle_started != 0 && cycle != model->last_cycle + 1)
    return kStatusInvalidCycle;
  model->cycle_started = 1;
  model->last_cycle = cycle;
  uint8_t inflight = 0;
  uint8_t ready_count = 0;
  for (uint8_t bank = 0; bank < model->bank_count; ++bank) {
    bank_register_v1 &slot = model->banks[bank];
    if (slot.state != kRegisterFree) {
      ++model->counters.register_full_cycles;
      ++model->counters.register_full_cycles_by_bank[bank];
    }
    if (slot.state == kRegisterInflight) {
      ++inflight;
      if (inflight > model->counters.max_inflight_registers)
        model->counters.max_inflight_registers = inflight;
      ++model->counters.register_inflight_cycles;
      ++model->counters.register_inflight_cycles_by_bank[bank];
    } else if (slot.state == kRegisterAddressReady) {
      ++ready_count;
      ++model->counters.address_ready_wait_cycles;
      ++model->counters.address_ready_wait_cycles_by_bank[bank];
    }
    if (slot.state != kRegisterInflight || slot.due_cycle > cycle) continue;
    address_ready_v1 ready = {};
    const status_kind status = form_address(array, slot.nomination, &ready);
    if (status == kStatusOwnerMismatch) {
      slot = bank_register_v1();
      ++model->counters.owner_stale_drops;
      continue;
    }
    if (status != kStatusOk) return status;
    slot.ready = ready;
    slot.state = kRegisterAddressReady;
    --inflight;
    ++ready_count;
    ++model->counters.returns;
  }
  if (ready_count > model->counters.max_address_ready_registers)
    model->counters.max_address_ready_registers = ready_count;
  return kStatusOk;
}

status_kind peek_ready(const model_v1 &model, uint8_t bank,
                       address_ready_v1 *ready) {
  if (ready == NULL || model.initialized != 1 || bank >= model.bank_count)
    return kStatusInvalidArgument;
  if (model.banks[bank].state != kRegisterAddressReady)
    return kStatusNotReady;
  *ready = model.banks[bank].ready;
  return kStatusOk;
}

status_kind grant_ready(model_v1 *model, uint8_t bank,
                        uint64_t current_request_mutation_epoch,
                        address_ready_v1 *ready) {
  if (model == NULL || ready == NULL || model->initialized != 1 ||
      bank >= model->bank_count || current_request_mutation_epoch == 0)
    return kStatusInvalidArgument;
  bank_register_v1 &slot = model->banks[bank];
  if (slot.state != kRegisterAddressReady) return kStatusNotReady;
  if (slot.ready.request_mutation_epoch != current_request_mutation_epoch) {
    slot = bank_register_v1();
    ++model->counters.mutation_stale_drops;
    return kStatusStale;
  }
  *ready = slot.ready;
  slot = bank_register_v1();
  ++model->counters.scheduler_grants;
  return kStatusOk;
}

status_kind transfer_ready(model_v1 *model, uint8_t bank,
                           uint64_t current_request_mutation_epoch,
                           address_ready_v1 *ready) {
  if (model == NULL || ready == NULL || model->initialized != 1 ||
      bank >= model->bank_count || current_request_mutation_epoch == 0)
    return kStatusInvalidArgument;
  bank_register_v1 &slot = model->banks[bank];
  if (slot.state != kRegisterAddressReady) return kStatusNotReady;
  if (slot.ready.request_mutation_epoch != current_request_mutation_epoch) {
    slot = bank_register_v1();
    ++model->counters.mutation_stale_drops;
    return kStatusStale;
  }
  *ready = slot.ready;
  slot = bank_register_v1();
  ++model->counters.local_latch_transfers;
  return kStatusOk;
}

status_kind note_latched_scheduler_grant(model_v1 *model,
                                         const address_ready_v1 &ready) {
  if (model == NULL || model->initialized != 1 || ready.owner == 0 ||
      ready.request_mutation_epoch == 0 || ready.bvh_address == 0 ||
      ready.request_index >= private_state::kRequestCapacity ||
      !valid_target(ready.target))
    return kStatusInvalidArgument;
  ++model->counters.scheduler_grants;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusBankBusy: return "bank_busy";
    case kStatusNotReady: return "not_ready";
    case kStatusOwnerMismatch: return "owner_mismatch";
    case kStatusStale: return "stale";
    case kStatusInvalidFrontier: return "invalid_frontier";
    case kStatusInvalidTarget: return "invalid_target";
    case kStatusAddressOverflow: return "address_overflow";
    case kStatusInvalidCycle: return "invalid_cycle";
    default: return "unknown";
  }
}

}  // namespace private139_address_prefetch
}  // namespace v05
}  // namespace rtcore
