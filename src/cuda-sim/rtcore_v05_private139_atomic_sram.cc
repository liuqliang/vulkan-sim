#include "rtcore_simulator_profile.h"
#include "rtcore_v05_storage_path_gate.h"
#include "rtcore_v05_private139_atomic_sram.h"

#include <cstring>
#include <limits>

#include "rtcore_v05_request_control.h"

namespace rtcore {
namespace v05 {
namespace private139_atomic_sram {
namespace {

bool valid_bank_count(uint8_t count) {
  return count == 1 || count == 2 || count == 4 || count == 8;
}

bool valid_target(uint8_t target) {
  return target >= request_control::kTargetNode &&
         target <= kTargetCheckpoint;
}

uint8_t client_for_target(uint8_t target) {
  return valid_target(target) ? target : kClientCount;
}

void note_fire(model_v1 *model, uint8_t bank, uint8_t client) {
  if (model == NULL || bank >= model->bank_count ||
      client >= kClientCount || model->current_fire_count >= kMaximumBanks)
    return;
  ++model->current_fire_count;
  model->current_fire_mask = static_cast<uint8_t>(
      model->current_fire_mask | (uint8_t{1} << client));
  model->bank_last_client[bank] = client;
}

void note_bank_conflict(model_v1 *model, uint8_t bank, uint8_t loser) {
  if (model == NULL || bank >= model->bank_count || loser >= kClientCount)
    return;
  const uint8_t winner = model->bank_last_client[bank];
  if (winner < kClientCount)
    ++model->counters.bank_conflict_winner_loser[winner][loser];
}

bool reserved_zero(const uint8_t *bytes, unsigned count) {
  for (unsigned index = 0; index < count; ++index)
    if (bytes[index] != 0) return false;
  return true;
}

int free_inflight(const model_v1 &model) {
  for (unsigned index = 0; index < kMaximumInflightReads; ++index)
    if (model.inflight[index].valid == 0) return static_cast<int>(index);
  return -1;
}

int free_write(const model_v1 &model) {
  for (unsigned index = 0; index < kMaximumInflightWrites; ++index)
    if (model.writes[index].valid == 0) return static_cast<int>(index);
  return -1;
}

bool same_operation(const read_tag_v1 &tag,
                    const read_request_v1 &request) {
  return tag.valid == 1 && tag.owner == request.owner &&
         tag.private_epoch == request.private_epoch &&
         tag.request_index == request.request_index &&
         tag.operation_seq == request.operation_seq;
}

bool same_tag(const read_tag_v1 &left, const read_tag_v1 &right) {
  return left.valid == 1 && right.valid == 1 &&
         left.owner == right.owner &&
         left.private_epoch == right.private_epoch &&
         left.reservation_id == right.reservation_id &&
         left.request_index == right.request_index &&
         left.operation_seq == right.operation_seq &&
         left.slot_generation == right.slot_generation &&
         left.attempt == right.attempt && left.bank == right.bank &&
         left.unit_id == right.unit_id && left.target == right.target &&
         left.fire_cycle == right.fire_cycle &&
         left.due_cycle == right.due_cycle;
}

bool same_write(const write_tag_v1 &tag,
                const write_request_v1 &request) {
  return tag.valid == 1 && tag.owner == request.owner &&
         tag.private_epoch == request.private_epoch &&
         tag.request_index == request.request_index &&
         tag.operation_seq == request.operation_seq;
}

bool same_write_tag(const write_tag_v1 &left,
                    const write_tag_v1 &right) {
  return left.valid == 1 && right.valid == 1 &&
         left.owner == right.owner &&
         left.private_epoch == right.private_epoch &&
         left.commit_epoch == right.commit_epoch &&
         left.request_index == right.request_index &&
         left.operation_seq == right.operation_seq &&
         left.bank == right.bank && left.fire_cycle == right.fire_cycle &&
         left.due_cycle == right.due_cycle;
}

uint16_t useful_bytes(const read_request_v1 &request) {
  unsigned total = 0;
  for (unsigned group = 0; group < private_state::kGroupCount; ++group) {
    const private_state::group_kind kind =
        static_cast<private_state::group_kind>(group);
    if ((request.field_masks[group] & ~fields::full_field_mask(kind)) != 0)
      return 0;
    total += fields::field_bytes(kind, request.field_masks[group]);
  }
  return total == 0 || total > std::numeric_limits<uint16_t>::max()
             ? 0
             : static_cast<uint16_t>(total);
}

uint16_t useful_bytes(const write_request_v1 &request) {
  unsigned total = 0;
  for (unsigned group = 0; group < private_state::kGroupCount; ++group) {
    const private_state::group_kind kind =
        static_cast<private_state::group_kind>(group);
    if ((request.field_masks[group] & ~fields::full_field_mask(kind)) != 0)
      return 0;
    total += fields::field_bytes(kind, request.field_masks[group]);
  }
  return total == 0 || total > std::numeric_limits<uint16_t>::max()
             ? 0
             : static_cast<uint16_t>(total);
}

}  // namespace

status_kind initialize(model_v1 *model, uint8_t bank_count,
                       uint8_t read_latency) {
  if (model == NULL || !valid_bank_count(bank_count) || read_latency == 0)
    return kStatusInvalidArgument;
  *model = model_v1();
  model->replay_events_enabled = !rtcore::simulator_profile::backend_requires_cycle_service() && rtcore::replay_events::mode() !=
      rtcore::replay_events::off && storage_path_gate::context480_private139_bringup_active();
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

bool bank_available(const model_v1 &model, uint32_t request_index,
                    uint64_t cycle) {
  const uint8_t bank = bank_for_request(model, request_index);
  return bank < model.bank_count &&
         (model.bank_last_read_valid[bank] == 0 ||
          model.bank_last_read_cycle[bank] != cycle);
}

status_kind note_address_read(model_v1 *model, uint32_t request_index,
                              uint64_t cycle) {
  if (model == NULL || model->initialized != 1)
    return kStatusInvalidArgument;
  const uint8_t bank = bank_for_request(*model, request_index);
  if (bank >= model->bank_count) return kStatusInvalidArgument;
  ++model->counters.address_eligible;
  ++model->counters.address_attempts;
  if (!bank_available(*model, request_index, cycle)) {
    ++model->counters.bank_conflicts;
    ++model->counters.address_bank_conflicts;
    note_bank_conflict(model, bank, kClientAddress);
    return kStatusBankConflict;
  }
  model->bank_last_read_valid[bank] = 1;
  model->bank_last_read_cycle[bank] = cycle;
  ++model->counters.address_grants;
  note_fire(model, bank, kClientAddress);
  return kStatusOk;
}

status_kind note_context_access(model_v1 *model,uint32_t row,uint64_t cycle,bool write) {
  if(!model || !model->initialized || row>=private_state::kRequestCapacity)return kStatusInvalidArgument;
  const auto bank=bank_for_request(*model,row);
  if(!bank_available(*model,row,cycle)) {
    ++model->counters.context_bank_conflicts;
    note_bank_conflict(model,bank,write?kClientWrite:kClientAddress);
    return kStatusBankConflict;
  }
  model->bank_last_read_valid[bank]=1;model->bank_last_read_cycle[bank]=cycle;
  if(write)++model->counters.context_writes;else ++model->counters.context_reads;
  note_fire(model,bank,write?kClientWrite:kClientAddress);
  return kStatusOk;
}

void note_address_write_priority(model_v1 *model) {
  if (model == NULL || model->initialized != 1) return;
  ++model->counters.address_eligible;
  ++model->counters.address_blocked_write_priority;
}

void note_preissue_block(model_v1 *model, uint8_t target,
                         preissue_block_kind reason) {
  if (model == NULL || model->initialized != 1 || !valid_target(target) ||
      reason <= kPreissueBlockInvalid || reason >= kPreissueBlockCount)
    return;
  ++model->counters.read_eligible_by_target[target];
  ++model->counters.preissue_blocked[target][reason];
}

status_kind issue_read(model_v1 *model, const read_request_v1 &request,
                       uint64_t cycle, read_tag_v1 *tag) {
  if (model == NULL || tag == NULL || model->initialized != 1 ||
      request.owner == 0 || request.private_epoch == 0 ||
      request.reservation_id == 0 || request.age == 0 ||
      request.operation_seq == 0 || request.slot_generation == 0 ||
      request.request_index >= private_state::kRequestCapacity ||
      !valid_target(request.target) || request.unit_id == kInvalidUnit ||
      request.attempt == 0 ||
      !reserved_zero(request.reserved_zero, sizeof(request.reserved_zero)))
    return kStatusInvalidArgument;
  const uint16_t bytes = useful_bytes(request);
  if (bytes == 0) return kStatusInvalidArgument;
  ++model->counters.eligible;
  ++model->counters.attempts;
  ++model->counters.read_eligible_by_target[request.target];
  ++model->counters.read_attempts_by_target[request.target];
  for (unsigned index = 0; index < kMaximumInflightReads; ++index) {
    const read_tag_v1 &flight = model->inflight[index];
    if (same_operation(flight, request)) {
      ++model->counters.request_busy;
      ++model->counters.read_request_busy_by_target[request.target];
      return kStatusRequestBusy;
    }
    if (flight.valid == 1 &&
        flight.due_cycle == cycle + model->read_latency &&
        flight.target == request.target &&
        flight.unit_id == request.unit_id) {
      ++model->counters.return_lane_conflicts;
      ++model->counters.read_return_conflicts_by_target[request.target];
      ++model->counters.preissue_blocked
          [request.target][kPreissueBlockReturnLane];
      return kStatusReturnLaneConflict;
    }
  }
  for (unsigned index = 0; index < kMaximumInflightWrites; ++index) {
    const write_tag_v1 &write = model->writes[index];
    if (write.valid == 1 && write.owner == request.owner &&
        write.private_epoch == request.private_epoch &&
        write.request_index == request.request_index) {
      ++model->counters.request_busy;
      ++model->counters.read_request_busy_by_target[request.target];
      ++model->counters.preissue_blocked
          [request.target][kPreissueBlockWritePriority];
      return kStatusRequestBusy;
    }
  }
  const uint8_t bank = bank_for_request(*model, request.request_index);
  if (bank >= model->bank_count) return kStatusInvalidArgument;
  if (!bank_available(*model, request.request_index, cycle)) {
    ++model->counters.bank_conflicts;
    ++model->counters.read_bank_conflicts_by_target[request.target];
    if (model->bank_last_client[bank] == kClientWrite)
      ++model->counters.preissue_blocked
          [request.target][kPreissueBlockWritePriority];
    note_bank_conflict(model, bank, client_for_target(request.target));
    return kStatusBankConflict;
  }
  const int free = free_inflight(*model);
  if (free < 0) {
    ++model->counters.inflight_full;
    ++model->counters.read_inflight_full_by_target[request.target];
    return kStatusInflightFull;
  }
  read_tag_v1 next = {};
  next.owner = request.owner;
  next.private_epoch = request.private_epoch;
  next.reservation_id = request.reservation_id;
  next.age = request.age;
  next.fire_cycle = cycle;
  next.due_cycle = cycle + model->read_latency;
  next.request_index = request.request_index;
  next.operation_seq = request.operation_seq;
  next.slot_generation = request.slot_generation;
  std::memcpy(next.field_masks, request.field_masks,
              sizeof(next.field_masks));
  next.useful_bytes = bytes;
  next.target = request.target;
  next.unit_id = request.unit_id;
  next.bank = bank;
  next.attempt = request.attempt;
  next.valid = 1;
  model->inflight[free] = next;
  if (model->replay_events_enabled) model->replay_reads.insert(free, next.due_cycle);
  model->bank_last_read_valid[bank] = 1;
  model->bank_last_read_cycle[bank] = cycle;
  ++model->counters.grants;
  ++model->counters.read_grants_by_target[request.target];
  model->counters.useful_bytes += bytes;
  note_fire(model, bank, client_for_target(request.target));
  *tag = next;
  return kStatusOk;
}

status_kind issue_write(model_v1 *model, const write_request_v1 &request,
                        uint64_t cycle, write_tag_v1 *tag) {
  if (model == NULL || tag == NULL || model->initialized != 1 ||
      request.owner == 0 || request.private_epoch == 0 ||
      request.commit_epoch == 0 || request.age == 0 ||
      request.operation_seq == 0 ||
      request.request_index >= private_state::kRequestCapacity ||
      !reserved_zero(request.reserved_zero, sizeof(request.reserved_zero)))
    return kStatusInvalidArgument;
  const uint16_t bytes = useful_bytes(request);
  for (unsigned group=0;group<private_state::kGroupCount;++group)
    if ((request.field_masks[group] & ~fields::full_field_mask(
            static_cast<private_state::group_kind>(group))) != 0) return kStatusInvalidArgument;
  if (bytes == 0 && !request.cold_write) return kStatusInvalidArgument;
  ++model->counters.write_eligible;
  ++model->counters.write_attempts;
  for (unsigned index = 0; index < kMaximumInflightWrites; ++index) {
    if (same_write(model->writes[index], request)) {
      ++model->counters.write_request_busy;
      return kStatusRequestBusy;
    }
  }
  for (unsigned index = 0; index < kMaximumInflightReads; ++index) {
    const read_tag_v1 &read = model->inflight[index];
    if (read.valid == 1 && read.owner == request.owner &&
        read.private_epoch == request.private_epoch &&
        read.request_index == request.request_index) {
      ++model->counters.write_request_busy;
      return kStatusRequestBusy;
    }
  }
  const uint8_t bank = bank_for_request(*model, request.request_index);
  if (bank >= model->bank_count) return kStatusInvalidArgument;
  if (!bank_available(*model, request.request_index, cycle)) {
    ++model->counters.write_bank_conflicts;
    note_bank_conflict(model, bank, kClientWrite);
    return kStatusBankConflict;
  }
  const int free = free_write(*model);
  if (free < 0) {
    ++model->counters.write_inflight_full;
    return kStatusInflightFull;
  }
  write_tag_v1 next = {};
  next.owner = request.owner;
  next.private_epoch = request.private_epoch;
  next.commit_epoch = request.commit_epoch;
  next.age = request.age;
  next.fire_cycle = cycle;
  next.due_cycle = cycle + model->read_latency;
  next.request_index = request.request_index;
  next.operation_seq = request.operation_seq;
  std::memcpy(next.field_masks, request.field_masks,
              sizeof(next.field_masks));
  next.useful_bytes = bytes;
  next.bank = bank;
  next.valid = 1;
  model->writes[free] = next;
  if (model->replay_events_enabled) model->replay_writes.insert(free, next.due_cycle);
  model->bank_last_read_valid[bank] = 1;
  model->bank_last_read_cycle[bank] = cycle;
  ++model->counters.write_grants;
  model->counters.write_useful_bytes += bytes;
  note_fire(model, bank, kClientWrite);
  *tag = next;
  return kStatusOk;
}

status_kind step(model_v1 *model, uint64_t cycle) {
  if (model == NULL || model->initialized != 1)
    return kStatusInvalidArgument;
  if (model->cycle_started != 0) {
    if (cycle == model->last_cycle) return kStatusOk;
    if (cycle != model->last_cycle + 1) return kStatusInvalidCycle;
    if (model->current_fire_count >= kFireHistogramBins)
      return kStatusInvalidArgument;
    ++model->counters.fire_count_histogram[model->current_fire_count];
    ++model->counters.fire_combination_histogram[
        model->current_fire_mask];
    ++model->counters.observed_cycles;
  }
  model->cycle_started = 1;
  model->last_cycle = cycle;
  model->current_fire_count = 0;
  model->current_fire_mask = 0;
  return kStatusOk;
}

bool peek_due(const model_v1 &model, uint64_t after_age,
              read_tag_v1 *tag) {
  if (tag == NULL || model.initialized != 1 ||
      model.cycle_started != 1)
    return false;
  const read_tag_v1 *best = NULL;
  uint64_t replay_mask = rtcore::replay_events::selected_mask(
      model.replay_events_enabled, model.replay_reads.advance(model.last_cycle), kMaximumInflightReads,
      [&](unsigned i) { return model.inflight[i].valid == 1 && model.inflight[i].due_cycle <= model.last_cycle; });
  while (replay_mask) {
    const unsigned index = rtcore::replay_events::take_first(replay_mask);
    const read_tag_v1 &flight = model.inflight[index];
    if (flight.valid != 1 || flight.due_cycle > model.last_cycle ||
        flight.age <= after_age ||
        (best != NULL && flight.age >= best->age))
      continue;
    best = &flight;
  }
  if (best == NULL) return false;
  *tag = *best;
  return true;
}

status_kind complete(model_v1 *model, const read_tag_v1 &tag,
                     completion_kind completion_kind) {
  if (model == NULL || model->initialized != 1 || tag.valid != 1 ||
      completion_kind > kCompletionStale)
    return kStatusInvalidArgument;
  for (unsigned index = 0; index < kMaximumInflightReads; ++index) {
    read_tag_v1 &flight = model->inflight[index];
    if (!same_tag(flight, tag)) continue;
    if (model->cycle_started != 1 || flight.due_cycle > model->last_cycle)
      return kStatusNotReady;
    ++model->counters.returns;
    ++model->counters.read_returns_by_target[flight.target];
    if (completion_kind == kCompletionAccepted) {
      ++model->counters.response_accepted;
      ++model->counters.read_accepted_by_target[flight.target];
      model->counters.accepted_bytes += flight.useful_bytes;
    } else if (completion_kind == kCompletionLateReject) {
      ++model->counters.late_rejects;
      ++model->counters.read_late_rejects_by_target[flight.target];
      model->counters.discarded_bytes += flight.useful_bytes;
    } else {
      ++model->counters.stale_drops;
      ++model->counters.read_stale_by_target[flight.target];
      model->counters.discarded_bytes += flight.useful_bytes;
    }
    if (model->replay_events_enabled) model->replay_reads.erase(index);
    flight = read_tag_v1();
    return kStatusOk;
  }
  return kStatusStale;
}

bool peek_due_write(const model_v1 &model, uint64_t after_age,
                    write_tag_v1 *tag) {
  if (tag == NULL || model.initialized != 1 ||
      model.cycle_started != 1)
    return false;
  const write_tag_v1 *best = NULL;
  uint64_t replay_mask = rtcore::replay_events::selected_mask(
      model.replay_events_enabled, model.replay_writes.advance(model.last_cycle), kMaximumInflightWrites,
      [&](unsigned i) { return model.writes[i].valid == 1 && model.writes[i].due_cycle <= model.last_cycle; });
  while (replay_mask) {
    const unsigned index = rtcore::replay_events::take_first(replay_mask);
    const write_tag_v1 &flight = model.writes[index];
    if (flight.valid != 1 || flight.due_cycle > model.last_cycle ||
        flight.age <= after_age ||
        (best != NULL && flight.age >= best->age))
      continue;
    best = &flight;
  }
  if (best == NULL) return false;
  *tag = *best;
  return true;
}

status_kind complete_write(model_v1 *model, const write_tag_v1 &tag) {
  if (model == NULL || model->initialized != 1 || tag.valid != 1)
    return kStatusInvalidArgument;
  for (unsigned index = 0; index < kMaximumInflightWrites; ++index) {
    write_tag_v1 &flight = model->writes[index];
    if (!same_write_tag(flight, tag)) continue;
    if (model->cycle_started != 1 || flight.due_cycle > model->last_cycle)
      return kStatusNotReady;
    ++model->counters.write_returns;
    ++model->counters.write_acks;
    if (model->replay_events_enabled) model->replay_writes.erase(index);
    flight = write_tag_v1();
    return kStatusOk;
  }
  return kStatusStale;
}

uint8_t inflight_count(const model_v1 &model) {
  if (model.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(model.replay_reads.live);

  uint8_t count = 0;
  for (unsigned index = 0; index < kMaximumInflightReads; ++index)
    count += model.inflight[index].valid == 1;
  return count;
}

uint8_t inflight_write_count(const model_v1 &model) {
  if (model.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(model.replay_writes.live);

  uint8_t count = 0;
  for (unsigned index = 0; index < kMaximumInflightWrites; ++index)
    count += model.writes[index].valid == 1;
  return count;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusBankConflict: return "bank_conflict";
    case kStatusReturnLaneConflict: return "return_lane_conflict";
    case kStatusInflightFull: return "inflight_full";
    case kStatusRequestBusy: return "request_busy";
    case kStatusNotReady: return "not_ready";
    case kStatusStale: return "stale";
    case kStatusInvalidCycle: return "invalid_cycle";
  }
  return "unknown";
}

}  // namespace private139_atomic_sram
}  // namespace v05
}  // namespace rtcore
