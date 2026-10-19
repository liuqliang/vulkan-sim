#include "rtcore_simulator_profile.h"
#include "rtcore_v05_storage_path_gate.h"
#include "rtcore_replay_activity.h"
#include "rtcore_v05_complex_stack_timing.h"

#include <cstring>
#include <algorithm>
#include <limits>

namespace rtcore {
namespace v05 {
namespace complex_stack_timing {
namespace {
void replay_changed(state_v1 *state, unsigned index) {
  if (state->backend_events_enabled) ++state->replay_revision;
  if (!state->replay_events_enabled) return;
  ++state->replay_revision;
  const auto &e = state->operations[index];
  const uint64_t bit = uint64_t{1} << index;
  auto set = [bit](uint64_t &mask, bool yes) { mask = yes ? mask | bit : mask & ~bit; };
  set(state->replay_live, e.valid != 0);
  set(state->replay_reserved, e.valid && e.phase == kPhaseReserved);
  set(state->replay_operands, e.valid && e.phase == kPhaseReserved && e.operands_ready);
  const bool input_changed = bool(state->replay_input & bit) != bool(e.valid && e.private139_input_reserved);
  set(state->replay_input, e.valid && e.private139_input_reserved);
  if (input_changed) {
    state->replay_input_next_due = UINT64_MAX;
    uint64_t input = state->replay_input;
    while (input) {
      const auto &entry = state->operations[rtcore::replay_events::take_first(input)];
      state->replay_input_next_due = std::min(state->replay_input_next_due, entry.private139_due_cycle);
    }
  }
  set(state->replay_ready, e.valid && e.phase == kPhaseResultReady);
  bool issued = e.valid && e.phase == kPhaseIssued;
  bool indexed = (state->replay_issued.live & bit) != 0;
  if (indexed && !issued) state->replay_issued.erase(index);
  if (!indexed && issued) state->replay_issued.insert(index, e.result_ready_cycle);
}


bool config_valid(const config_v1 &config) {
  const bool split_valid = config.input_capacity == 0 ? config.result_capacity == 0 && config.input_width == 0 :
      (config.input_width >= 1 && config.input_width <= 4 && config.input_capacity <= 8 && config.result_capacity != 0 && config.result_capacity <= 8 &&
       config.operation_capacity == config.input_capacity + config.result_capacity &&
       config.unit_count == 1 && config.issue_width == 1 && config.pipeline_capacity == 1 &&
       config.latency == 1 && config.initiation_interval == 1 && !config.rtl_operation_timing);
  return split_valid && config.operation_capacity != 0 &&
         config.operation_capacity <= kMaxOperations &&
         config.unit_count != 0 && config.unit_count <= kMaxUnits &&
         config.latency != 0 && config.initiation_interval != 0 &&
         config.issue_width != 0 &&
         config.issue_width <= config.unit_count &&
         config.pipeline_capacity != 0 &&
         (config.rtl_operation_timing || config.pipeline_capacity <= config.unit_count) &&
         config.rtl_operation_timing <= 1 &&
         config.pipeline_capacity <= config.operation_capacity &&
         config.reserved_zero[0] == 0 && config.reserved_zero[1] == 0;
}

int find_operation(const state_v1 &state, uint64_t reservation_id) {
  for (unsigned index = 0; index < state.config.operation_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state.operations[index].valid != 0 &&
        state.operations[index].reservation_id == reservation_id) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int find_free_operation(const state_v1 &state, uint64_t cycle) {
  const unsigned limit = state.config.input_capacity ? state.config.input_capacity : state.config.operation_capacity;
  for (unsigned index = 0; index < limit; ++index) {
    if (state.operations[index].valid == 0 &&
        (!state.config.input_capacity || cycle >= state.reusable_after[index])) return static_cast<int>(index);
  }
  return -1;
}

int find_available_unit(const state_v1 &state, uint64_t service_cycle,
                        uint8_t used_mask) {
  for (unsigned unit = 0; unit < state.config.unit_count; ++unit) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    bool private139_reserved = false;
    for (unsigned index = 0; index < state.config.operation_capacity;
         ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      const operation_v1 &operation = state.operations[index];
      if (operation.valid == 1 &&
          operation.private139_input_reserved == 1 &&
          operation.unit_index == unit) {
        private139_reserved = true;
        break;
      }
    }
    if ((used_mask & (uint8_t{1} << unit)) == 0 &&
        !private139_reserved &&
        state.unit_next_issue_cycle[unit] <= service_cycle) {
      return static_cast<int>(unit);
    }
  }
  return -1;
}

bool kind_has_credit(const state_v1 &state, uint8_t kind) {
  if (!state.config.rtl_operation_timing || kind == kOperationNodeMultiChild) return true;
  for (unsigned i = 0; i < state.config.operation_capacity; ++i) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const operation_v1 &e = state.operations[i];
    if (e.valid && e.operation_kind == kind &&
        (e.phase == kPhaseIssued || e.phase == kPhaseResultReady ||
         e.private139_input_reserved)) return false;
  }
  return true;
}

int find_oldest_ready_reserved(const state_v1 &state) {
  int selected = -1;
  uint64_t oldest = std::numeric_limits<uint64_t>::max();
  uint64_t replay_mask_0 = rtcore::replay_events::selected_mask(
      state.replay_events_enabled, state.replay_operands & ~state.replay_input, state.config.operation_capacity,
      [&](unsigned i) { const auto &e=state.operations[i]; return e.valid && e.phase == kPhaseReserved && e.operands_ready && !e.private139_input_reserved; });
  while (replay_mask_0) {
    const unsigned index=rtcore::replay_events::take_first(replay_mask_0);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const operation_v1 &operation = state.operations[index];
    if (operation.valid == 0 || operation.phase != kPhaseReserved ||
        operation.operands_ready == 0 ||
        operation.private139_input_reserved != 0 ||
        !kind_has_credit(state, operation.operation_kind)) {
      continue;
    }
    if (operation.reservation_age < oldest) {
      selected = static_cast<int>(index);
      oldest = operation.reservation_age;
    }
  }
  return selected;
}

uint8_t private139_reservation_count(const state_v1 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_input);
  uint8_t count = 0;
  for (unsigned index = 0; index < state.config.operation_capacity; ++index)
    count = static_cast<uint8_t>(
        count + (state.operations[index].valid == 1 &&
                  state.operations[index].private139_input_reserved == 1));
  return count;
}

operation_receipt_v1 make_receipt(const operation_v1 &operation) {
  operation_receipt_v1 receipt = {};
  receipt.reservation_id = operation.reservation_id;
  receipt.reservation_age = operation.reservation_age;
  receipt.issue_cycle = operation.issue_cycle;
  receipt.result_ready_cycle = operation.result_ready_cycle;
  receipt.operation_kind = operation.operation_kind;
  receipt.phase = operation.phase;
  receipt.valid = operation.valid;
  return receipt;
}

void note_queue_full(state_v1 *state, uint64_t service_cycle) {
  if (state->last_queue_full_cycle_valid == 0 ||
      state->last_queue_full_cycle != service_cycle) {
    ++state->total_queue_full_cycles;
    state->last_queue_full_cycle = service_cycle;
    state->last_queue_full_cycle_valid = 1;
  }
}

void note_result_not_ready(state_v1 *state, operation_kind operation,
                           uint64_t service_cycle) {
  ++state->total_result_not_ready_attempts_by_kind[operation];
  if (state->last_result_not_ready_cycle_valid_by_kind[operation] == 0 ||
      state->last_result_not_ready_cycle_by_kind[operation] != service_cycle) {
    ++state->total_result_not_ready_cycles_by_kind[operation];
    state->last_result_not_ready_cycle_by_kind[operation] = service_cycle;
    state->last_result_not_ready_cycle_valid_by_kind[operation] = 1;
  }
}

void mature_split(state_v1 *state, unsigned input, uint64_t cycle) {
  operation_v1 &op = state->operations[input];
  if (!op.valid || op.phase != kPhaseIssued || op.result_ready_cycle > cycle) return;
  if(state->backend_events_enabled)state->backend_issued.erase(input);
  const unsigned output = state->config.input_capacity + op.result_slot;
  state->operations[output] = op;
  state->operations[output].phase = kPhaseResultReady;
  op = operation_v1();
  state->reusable_after[input] = cycle + 1;
  replay_changed(state, input);
  replay_changed(state, output);
  if(state->observed_input_handoffs==UINT64_MAX) state->observed_flow_invalid=1;
  else ++state->observed_input_handoffs;
}

status_kind service_split(state_v1 *state, uint64_t cycle, cycle_result_v1 *result, uint32_t external_ready) {
  uint64_t due=state->backend_events_enabled ? state->backend_issued.select(cycle,state->config.input_capacity,
      [&](unsigned i){const auto &op=state->operations[i];return op.valid && op.phase==kPhaseIssued && op.result_ready_cycle<=cycle;}) : replay_events::full_mask(state->config.input_capacity);
  while(due) {
    const unsigned i=replay_events::take_first(due);
    if (state->operations[i].valid && state->operations[i].phase == kPhaseIssued &&
        state->operations[i].result_ready_cycle <= cycle) {
      mature_split(state, i, cycle);
      ++result->matured_count;
    }
  }
  int output = -1;
  for (unsigned i = 0; i < state->config.result_capacity; ++i)
    if (!(state->result_reserved_mask & (1u << i)) &&
        cycle >= state->reusable_after[state->config.input_capacity + i]) { output = i; break; }
  int selected = -1;
  unsigned unready = 0;
  for (unsigned n = 0; n < state->config.input_capacity; ++n) {
    const unsigned i = (state->input_rr + n) % state->config.input_capacity;
    const auto &op = state->operations[i];
    if (!op.valid || op.phase != kPhaseReserved) continue;
    if (!op.operands_ready || op.private139_input_reserved || !(external_ready & (uint32_t{1} << i))) { ++unready; continue; }
    ++result->ready_waiting_operations;
    if (selected < 0) selected = i;
  }
  if (selected >= 0 && output >= 0 && state->unit_next_issue_cycle[0] <= cycle) {
    auto &op = state->operations[selected];
    op.phase = kPhaseIssued; op.unit_index = 0; op.result_slot = output;
    op.issue_cycle = cycle; op.result_ready_cycle = cycle + 1;
    if(state->backend_events_enabled)state->backend_issued.insert(selected,op.result_ready_cycle);
    state->result_reserved_mask |= uint8_t{1} << output;
    state->unit_next_issue_cycle[0] = cycle + 1;
    state->input_rr = (selected + 1) % state->config.input_capacity;
    replay_changed(state, selected);
    result->issued[result->issued_count++] = make_receipt(op);
    --result->ready_waiting_operations;
    ++state->total_issued; ++state->total_issued_by_kind[op.operation_kind];
  }
  result->reserved_operations = reserved_operation_count(*state);
  result->active_pipeline_operations = active_pipeline_count(*state);
  result->result_ready_operations = result_ready_count(*state);
  if (result->active_pipeline_operations > state->max_active_pipeline_operations)
    state->max_active_pipeline_operations = result->active_pipeline_operations;
  if (!result->issued_count && selected >= 0) {
    result->unit_or_ii_busy = 1; ++state->total_unit_or_ii_busy_cycles;
  } else if (!result->issued_count && unready && !result->active_pipeline_operations) {
    result->no_ready_operation = 1; ++state->total_no_ready_operation_cycles;
  }
  state->last_service_cycle = cycle; state->last_service_cycle_valid = 1;
  ++state->total_service_cycles;
  return kStatusOk;
}

}  // namespace

void account_result_not_ready(state_v1 *state, operation_kind operation,
                              uint64_t service_cycle) {
  note_result_not_ready(state, operation, service_cycle);
}

config_v1 production_config() {
  config_v1 config = {};
  config.operation_capacity = 8;
  config.unit_count = 1;
  config.latency = 2;
  config.initiation_interval = 2;
  config.issue_width = 1;
  config.pipeline_capacity = 1;
  return config;
}

config_v1 split_config() {
  config_v1 c = {};
  c.input_width = 1; c.input_capacity = 4; c.result_capacity = 2; c.operation_capacity = 6;
  c.unit_count = c.latency = c.initiation_interval = c.issue_width = c.pipeline_capacity = 1;
  return c;
}

status_kind initialize(state_v1 *state, const config_v1 &config) {
  if (state == NULL) return kStatusInvalidArgument;
  if (!config_valid(config)) return kStatusInvalidConfiguration;
  *state = state_v1();
  state->config = config;
  state->backend_events_enabled=config.input_capacity && backend_v1::events::mode()!=replay_events::off;
  state->replay_events_enabled = !rtcore::simulator_profile::backend_requires_cycle_service() && rtcore::replay_events::mode() != rtcore::replay_events::off &&
      storage_path_gate::context480_private139_bringup_active() && !config.input_capacity;
  state->next_reservation_age = 1;
  state->initialized = 1;
  return kStatusOk;
}

bool input_available(const state_v1 &state, uint64_t cycle) {
  return state.initialized && find_free_operation(state,cycle)>=0 &&
      (!state.config.input_capacity || !state.input_cycle_valid ||
       (cycle >= state.last_input_cycle && (cycle != state.last_input_cycle || state.input_used < state.config.input_width)));
}

status_kind reserve_operation(state_v1 *state, uint64_t reservation_id,
                              operation_kind operation,
                              bool operands_ready,
                              uint64_t service_cycle) {
  if (state == NULL || state->initialized != 1 || reservation_id == 0 ||
      operation <= kOperationInvalid || operation >= kOperationCount) {
    return kStatusInvalidArgument;
  }
  if (!state->config.input_capacity && operation == kOperationShaderResume) return kStatusInvalidArgument;
  if (state->config.input_capacity && operation != kOperationFrontierControl && operation != kOperationShaderResume)
    return kStatusInvalidArgument; // Dedicated post belongs to its producer.
  if (find_operation(*state, reservation_id) >= 0) {
    return kStatusDuplicateReservation;
  }
  const int free_index = find_free_operation(*state, service_cycle);
  if (free_index < 0) {
    note_operation_capacity_backpressure(state, operation, service_cycle);
    return kStatusOperationCapacity;
  }
  if (state->config.input_capacity) {
    if (state->input_cycle_valid && service_cycle < state->last_input_cycle) return kStatusCycleRegression;
    if (state->input_cycle_valid && service_cycle == state->last_input_cycle &&
        state->input_used >= state->config.input_width) {
      ++state->total_input_bandwidth_refusals;
      return kStatusInputBandwidth;
    }
    if (!state->input_cycle_valid || service_cycle != state->last_input_cycle) {
      state->input_cycle_valid = 1; state->last_input_cycle = service_cycle; state->input_used = 0;
    }
    ++state->input_used;
  }
  operation_v1 &entry = state->operations[free_index];
  entry = operation_v1();
  entry.reservation_id = reservation_id;
  entry.reservation_age = state->next_reservation_age++;
  entry.operation_kind = operation;
  entry.phase = kPhaseReserved;
  entry.operands_ready = operands_ready ? 1 : 0;
  entry.valid = 1;
  replay_changed(state, free_index);
  ++state->total_reserved;
  const uint8_t reserved = reserved_operation_count(*state);
  if (reserved > state->max_reserved_operations) {
    state->max_reserved_operations = reserved;
  }
  return kStatusOk;
}

status_kind mark_operands_ready(state_v1 *state, uint64_t reservation_id) {
  if (state == NULL || state->initialized != 1 || reservation_id == 0) {
    return kStatusInvalidArgument;
  }
  const int index = find_operation(*state, reservation_id);
  if (index < 0) return kStatusReservationNotFound;
  operation_v1 &entry = state->operations[index];
  if (entry.phase != kPhaseReserved) return kStatusInvalidArgument;
  if (entry.operands_ready != 0) return kStatusOperandsAlreadyReady;
  entry.operands_ready = 1;
  replay_changed(state, index);
  return kStatusOk;
}

bool reserve_private139_input(state_v1 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint8_t attempt, uint8_t *unit_id) {
  if (state == NULL || unit_id == NULL || state->initialized != 1 ||
      reservation_id == 0 || operation_seq == 0 || due_cycle == 0 ||
      attempt == 0)
    return false;
  const int index = find_operation(*state, reservation_id);
  if (index < 0) return false;
  operation_v1 &operation = state->operations[index];
  if (state->config.input_capacity) {
    if (operation.phase != kPhaseReserved || operation.operands_ready || operation.private139_input_reserved)
      return false;
    operation.private139_due_cycle = due_cycle;
    operation.private139_input_reserved = 1;
    operation.private139_attempt = attempt;
    operation.unit_index = index; // H: input landing slot on this interface.
    *unit_id = index;
    return true;
  }
  if (!kind_has_credit(*state, operation.operation_kind) ||
      operation.phase != kPhaseReserved || operation.operands_ready != 0 ||
      operation.private139_input_reserved != 0 ||
      active_pipeline_count(*state) + private139_reservation_count(*state) >=
          state->config.pipeline_capacity)
    return false;
  uint8_t reserved_units = 0;
  for (unsigned other = 0; other < state->config.operation_capacity;
       ++other) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const operation_v1 &entry = state->operations[other];
    if (entry.valid == 1 && entry.private139_input_reserved == 1 &&
        entry.private139_due_cycle == due_cycle)
      reserved_units = static_cast<uint8_t>(
          reserved_units | (uint8_t{1} << entry.unit_index));
  }
  const int selected = find_available_unit(*state, due_cycle, reserved_units);
  if (selected < 0) return false;
  operation.private139_due_cycle = due_cycle;
  operation.private139_input_reserved = 1;
  operation.private139_input_accepted = 0;
  operation.private139_attempt = attempt;
  operation.unit_index = static_cast<uint8_t>(selected);
  replay_changed(state, index);
  *unit_id = operation.unit_index;
  return true;
}

bool accept_private139_input(state_v1 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t attempt, uint8_t unit_id,
                             uint64_t service_cycle) {
  if (state == NULL || state->initialized != 1 || operation_seq == 0 ||
      due_cycle != service_cycle)
    return false;
  const int index = find_operation(*state, reservation_id);
  if (index < 0) return false;
  operation_v1 &operation = state->operations[index];
  if (state->config.input_capacity) {
    if (operation.phase != kPhaseReserved || operation.operands_ready ||
        !operation.private139_input_reserved || operation.private139_due_cycle != due_cycle ||
        operation.private139_attempt != attempt || operation.unit_index != unit_id || unit_id != index)
      return false;
    operation.private139_input_reserved = 0;
    operation.private139_due_cycle = 0;
    operation.operands_ready = 1;
    return true;
  }
  if (operation.phase != kPhaseReserved || operation.operands_ready != 0 ||
      operation.private139_input_reserved != 1 ||
      operation.private139_input_accepted != 0 ||
      operation.private139_due_cycle != due_cycle ||
      operation.private139_attempt != attempt ||
      operation.unit_index != unit_id ||
      unit_id >= state->config.unit_count ||
      state->unit_next_issue_cycle[unit_id] > service_cycle ||
      active_pipeline_count(*state) >= state->config.pipeline_capacity)
    return false;
  operation.operands_ready = 1;
  operation.private139_input_accepted = 1;
  replay_changed(state, index);
  return true;
}

bool cancel_private139_input(state_v1 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t attempt, uint8_t unit_id) {
  if (state == NULL || state->initialized != 1 || operation_seq == 0)
    return false;
  const int index = find_operation(*state, reservation_id);
  if (index < 0) return false;
  operation_v1 &operation = state->operations[index];
  if (operation.phase != kPhaseReserved ||
      operation.private139_input_reserved != 1 ||
      operation.private139_input_accepted != 0 ||
      operation.private139_due_cycle != due_cycle ||
      operation.private139_attempt != attempt ||
      operation.unit_index != unit_id)
    return false;
  operation.private139_due_cycle = 0;
  operation.private139_input_reserved = 0;
  operation.private139_attempt = 0;
  operation.unit_index = 0;
  replay_changed(state, index);
  return true;
}

status_kind service_cycle(state_v1 *state, uint64_t service_cycle,
                          cycle_result_v1 *result, uint32_t external_operand_ready_mask) {
  if (state == NULL || result == NULL || state->initialized != 1) {
    return kStatusInvalidArgument;
  }
  if (state->last_service_cycle_valid != 0 &&
      service_cycle <= state->last_service_cycle) {
    return kStatusCycleRegression;
  }
  *result = cycle_result_v1();
  if (state->config.input_capacity) return service_split(state, service_cycle, result, external_operand_ready_mask);
  if (external_operand_ready_mask != UINT32_MAX) return kStatusInvalidArgument;

  uint64_t replay_mask_0 = rtcore::replay_events::selected_mask(
      state->replay_events_enabled, state->replay_issued.advance(service_cycle), state->config.operation_capacity,
      [&](unsigned i) { const auto &e=state->operations[i]; return e.valid && e.phase == kPhaseIssued && e.result_ready_cycle <= service_cycle; });
  while (replay_mask_0) {
    const unsigned index=rtcore::replay_events::take_first(replay_mask_0);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    operation_v1 &entry = state->operations[index];
    rtcore::replay_activity::visit(entry.valid != 0,
        entry.valid != 0 && (entry.phase != kPhaseIssued ||
                            entry.result_ready_cycle <= service_cycle));
    if (entry.valid != 0 && entry.phase == kPhaseIssued &&
        entry.result_ready_cycle <= service_cycle) {
      entry.phase = kPhaseResultReady;
      replay_changed(state, index);
      ++result->matured_count;
      rtcore::replay_activity::add(rtcore::replay_activity::captured);
    }
  }

  uint8_t used_units = 0;
  uint64_t input_events = rtcore::replay_events::selected_mask(
      state->replay_events_enabled, state->replay_input, state->config.operation_capacity,
      [&](unsigned i) { const auto &e=state->operations[i]; return e.valid && e.phase == kPhaseReserved && e.private139_input_reserved; });
  if (state->replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on &&
      state->replay_input_next_due > service_cycle) input_events=0;
  while (input_events && result->issued_count < state->config.issue_width) {
    const unsigned index = rtcore::replay_events::take_first(input_events);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    operation_v1 &entry = state->operations[index];
    if (entry.valid == 0 || entry.phase != kPhaseReserved ||
        entry.private139_input_reserved == 0)
      continue;
    if (entry.private139_due_cycle < service_cycle ||
        (entry.private139_due_cycle == service_cycle &&
         entry.private139_input_accepted == 0))
      return kStatusInvalidArgument;
    if (entry.private139_due_cycle != service_cycle) continue;
    const uint8_t unit_bit =
        static_cast<uint8_t>(uint8_t{1} << entry.unit_index);
    if (entry.operands_ready != 1 ||
        entry.unit_index >= state->config.unit_count ||
        (used_units & unit_bit) != 0 ||
        active_pipeline_count(*state) >= state->config.pipeline_capacity ||
        state->unit_next_issue_cycle[entry.unit_index] > service_cycle)
      return kStatusInvalidArgument;
    entry.phase = kPhaseIssued;
    entry.issue_cycle = service_cycle;
    entry.result_ready_cycle = service_cycle + (state->config.rtl_operation_timing &&
        entry.operation_kind != kOperationNodeMultiChild ? 1 : state->config.latency);
    state->unit_next_issue_cycle[entry.unit_index] =
        service_cycle + (state->config.rtl_operation_timing &&
        entry.operation_kind != kOperationNodeMultiChild ? 2 : state->config.initiation_interval);
    entry.private139_input_reserved = 0;
    entry.private139_input_accepted = 0;
    entry.private139_due_cycle = 0;
    used_units = static_cast<uint8_t>(used_units | unit_bit);
    replay_changed(state, index);
    result->issued[result->issued_count++] = make_receipt(entry);
    rtcore::replay_activity::add(rtcore::replay_activity::issued);
    ++state->total_issued;
    ++state->total_issued_by_kind[entry.operation_kind];
  }
  for (unsigned issued = 0; issued < state->config.issue_width; ++issued) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (result->issued_count >= state->config.issue_width) break;
    // A Private139 request reserves the execution lane at its fixed return
    // cycle.  Keep ordinary ready operations from consuming that promised
    // pipeline capacity in the cycle between SRAM issue and return.
    if (active_pipeline_count(*state) +
            private139_reservation_count(*state) >=
        state->config.pipeline_capacity) {
      break;
    }
    const int operation_index = find_oldest_ready_reserved(*state);
    if (operation_index < 0) break;
    const int unit_index =
        find_available_unit(*state, service_cycle, used_units);
    if (unit_index < 0) break;
    operation_v1 &entry = state->operations[operation_index];
    entry.phase = kPhaseIssued;
    entry.unit_index = static_cast<uint8_t>(unit_index);
    entry.issue_cycle = service_cycle;
    entry.result_ready_cycle = service_cycle + (state->config.rtl_operation_timing &&
        entry.operation_kind != kOperationNodeMultiChild ? 1 : state->config.latency);
    state->unit_next_issue_cycle[unit_index] =
        service_cycle + (state->config.rtl_operation_timing &&
        entry.operation_kind != kOperationNodeMultiChild ? 2 : state->config.initiation_interval);
    used_units = static_cast<uint8_t>(
        used_units | (uint8_t{1} << unit_index));
    replay_changed(state, operation_index);
    result->issued[result->issued_count++] = make_receipt(entry);
    rtcore::replay_activity::add(rtcore::replay_activity::issued);
    ++state->total_issued;
    ++state->total_issued_by_kind[entry.operation_kind];
  }

  result->reserved_operations = reserved_operation_count(*state);
  result->active_pipeline_operations = active_pipeline_count(*state);
  if (result->active_pipeline_operations >
      state->max_active_pipeline_operations) {
    state->max_active_pipeline_operations =
        result->active_pipeline_operations;
  }
  result->result_ready_operations = result_ready_count(*state);
  uint8_t ready_waiting = 0;
  uint8_t unready_waiting = 0;
  if (state->replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on) {
    ready_waiting = __builtin_popcountll(state->replay_operands);
    unready_waiting = __builtin_popcountll(state->replay_reserved & ~state->replay_operands);
  } else {
  uint64_t replay_reserved_mask = rtcore::replay_events::selected_mask(
      state->replay_events_enabled, state->replay_reserved, state->config.operation_capacity,
      [&](unsigned i) { const auto &e=state->operations[i]; return e.valid && e.phase == kPhaseReserved; });
  while (replay_reserved_mask) {
    const unsigned index=rtcore::replay_events::take_first(replay_reserved_mask);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const operation_v1 &entry = state->operations[index];
    if (entry.valid == 0 || entry.phase != kPhaseReserved) continue;
    if (entry.operands_ready != 0) {
      ++ready_waiting;
    } else {
      ++unready_waiting;
    }
  }
  }
  result->ready_waiting_operations = ready_waiting;
  if (result->issued_count == 0 && ready_waiting == 0 &&
      unready_waiting != 0 && result->active_pipeline_operations == 0) {
    result->no_ready_operation = 1;
    ++state->total_no_ready_operation_cycles;
  }
  if (result->issued_count == 0 && ready_waiting != 0) {
    result->unit_or_ii_busy = 1;
    ++state->total_unit_or_ii_busy_cycles;
  }

  state->last_service_cycle = service_cycle;
  state->last_service_cycle_valid = 1;
  ++state->total_service_cycles;
  return kStatusOk;
}

status_kind result_ready(const state_v1 &state, uint64_t reservation_id,
                         operation_receipt_v1 *receipt) {
  if (state.initialized != 1 || reservation_id == 0 || receipt == NULL) {
    return kStatusInvalidArgument;
  }
  *receipt = operation_receipt_v1();
  const int index = find_operation(state, reservation_id);
  if (index < 0) return kStatusReservationNotFound;
  if (state.operations[index].phase != kPhaseResultReady) {
    return kStatusResultNotReady;
  }
  *receipt = make_receipt(state.operations[index]);
  return kStatusOk;
}

status_kind promote_result_ready(state_v1 *state, uint64_t reservation_id,
                                 uint64_t service_cycle,
                                 operation_receipt_v1 *receipt) {
  if (state == NULL || state->initialized != 1 || reservation_id == 0 ||
      receipt == NULL) {
    return kStatusInvalidArgument;
  }
  *receipt = operation_receipt_v1();
  const int index = find_operation(*state, reservation_id);
  if (index < 0) return kStatusReservationNotFound;
  if (state->config.input_capacity && state->operations[index].phase == kPhaseIssued &&
      state->operations[index].result_ready_cycle <= service_cycle) {
    mature_split(state, index, service_cycle);
    return result_ready(*state, reservation_id, receipt);
  }
  operation_v1 &entry = state->operations[index];
  if (entry.phase == kPhaseIssued &&
      entry.result_ready_cycle <= service_cycle) {
    entry.phase = kPhaseResultReady;
      replay_changed(state, index);
  }
  if (entry.phase != kPhaseResultReady) {
    note_result_not_ready(
        state, static_cast<operation_kind>(entry.operation_kind),
        service_cycle);
    return kStatusResultNotReady;
  }
  *receipt = make_receipt(entry);
  return kStatusOk;
}

const final_payload_v1 *final_payload(const state_v1 &state, uint64_t id) {
  if (!state.initialized || !state.config.input_capacity) return nullptr;
  const int i = find_operation(state, id);
  if (i < 0 || state.operations[i].phase != kPhaseResultReady ||
      state.operations[i].result_slot >= state.config.result_capacity) return nullptr;
  return &state.final_payloads[state.operations[i].result_slot];
}

bool store_final_result(state_v1 *state, uint64_t id,
    const private_state_139::image_v1 *image, const uint8_t (*fragments)[32],
    uint8_t count, uint64_t cycle) {
  if (!state || count > kMaxFinalFragments || (count && !fragments)) return false;
  const auto *view = final_payload(*state, id);
  if (!view || view->forwarded || cycle < state->operations[find_operation(*state,id)].result_ready_cycle)
    return false;
  auto &p = state->final_payloads[state->operations[find_operation(*state,id)].result_slot];
  if (image) { p.private_result = *image; p.private_valid = 1; ++state->total_private_stored; }
  for (unsigned i = 0; i < count; ++i) std::memcpy(p.memory_result[i], fragments[i], 32);
  p.memory_pending_mask = (uint32_t{1} << count) - 1;
  p.forwarded = 1; p.forwarded_cycle = cycle;
  state->total_memory_stored += count; ++state->total_payload_forwarded;
  return true;
}
const private_state_139::image_v1 *private_result(const state_v1 &state, uint64_t id) {
  const auto *p = final_payload(state,id);
  return p && p->forwarded && p->private_valid ? &p->private_result : nullptr;
}
bool capture_private_result(state_v1 *state, uint64_t id) {
  if (!state || !private_result(*state,id)) return false;
  auto &p = state->final_payloads[state->operations[find_operation(*state,id)].result_slot];
  p.private_result = private_state_139::image_v1(); p.private_valid = 0;
  ++state->total_private_captured; return true;
}
const uint8_t *memory_result(const state_v1 &state, uint64_t id, uint8_t fragment) {
  const auto *p = final_payload(state,id);
  return p && p->forwarded && fragment < kMaxFinalFragments &&
      (p->memory_pending_mask & (uint32_t{1} << fragment)) ? p->memory_result[fragment] : nullptr;
}
bool capture_memory_result(state_v1 *state, uint64_t id, uint8_t fragment) {
  if (!state || !memory_result(*state,id,fragment)) return false;
  auto &p = state->final_payloads[state->operations[find_operation(*state,id)].result_slot];
  std::memset(p.memory_result[fragment],0,32);
  p.memory_pending_mask &= ~(uint32_t{1} << fragment);
  ++state->total_memory_captured; return true;
}

status_kind accept_result(state_v1 *state, uint64_t reservation_id, uint64_t service_cycle) {
  if (state == NULL || state->initialized != 1 || reservation_id == 0) {
    return kStatusInvalidArgument;
  }
  const int index = find_operation(*state, reservation_id);
  if (index < 0) return kStatusReservationNotFound;
  if (state->operations[index].phase != kPhaseResultReady) {
    return kStatusResultNotReady;
  }
  if (state->config.input_capacity) {
    if (service_cycle == UINT64_MAX) service_cycle = state->last_service_cycle;
    if (service_cycle < state->operations[index].result_ready_cycle) return kStatusCycleRegression;
    auto &payload = state->final_payloads[state->operations[index].result_slot];
    if (payload.private_valid || payload.memory_pending_mask) return kStatusResultNotReady;
    if (payload.forwarded && service_cycle < payload.forwarded_cycle) return kStatusCycleRegression;
    payload = final_payload_v1();
    state->result_reserved_mask &= ~(uint8_t{1} << state->operations[index].result_slot);
    state->reusable_after[index] = service_cycle + 1;
  }
  state->operations[index] = operation_v1();
  replay_changed(state, index);
  ++state->total_result_accepted;
  ++state->total_retired;
  return kStatusOk;
}

void note_operation_capacity_backpressure(state_v1 *state,
                                          operation_kind operation,
                                          uint64_t service_cycle) {
  if (state == NULL || state->initialized != 1 ||
      operation <= kOperationInvalid || operation >= kOperationCount) {
    return;
  }
  note_queue_full(state, service_cycle);
  ++state->total_capacity_backpressure_attempts_by_kind[operation];
  if (state->last_capacity_backpressure_cycle_valid_by_kind[operation] == 0 ||
      state->last_capacity_backpressure_cycle_by_kind[operation] !=
          service_cycle) {
    ++state->total_capacity_backpressure_cycles_by_kind[operation];
    state->last_capacity_backpressure_cycle_by_kind[operation] =
        service_cycle;
    state->last_capacity_backpressure_cycle_valid_by_kind[operation] = 1;
  }
}

void note_result_commit_backpressure(state_v1 *state,
                                     uint64_t service_cycle) {
  if (state == NULL || state->initialized != 1) return;
  if (state->last_result_backpressure_cycle_valid == 0 ||
      state->last_result_backpressure_cycle != service_cycle) {
    ++state->total_result_commit_backpressure_cycles;
    state->last_result_backpressure_cycle = service_cycle;
    state->last_result_backpressure_cycle_valid = 1;
  }
}

uint8_t reserved_operation_count(const state_v1 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_live);
  uint8_t count = 0;
  if (state.initialized != 1) return count;
  for (unsigned index = 0; index < state.config.operation_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    count = static_cast<uint8_t>(
        count + (state.operations[index].valid != 0));
  }
  return count;
}

uint8_t active_pipeline_count(const state_v1 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_issued.live | state.replay_ready);
  uint8_t count = 0;
  if (state.initialized != 1) return count;
  for (unsigned index = 0; index < state.config.operation_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const operation_v1 &entry = state.operations[index];
    count = static_cast<uint8_t>(
        count + (entry.valid != 0 &&
                 (entry.phase == kPhaseIssued ||
                  (!state.config.input_capacity && entry.phase == kPhaseResultReady))));
  }
  return count;
}

uint8_t result_ready_count(const state_v1 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_ready);
  uint8_t count = 0;
  if (state.initialized != 1) return count;
  for (unsigned index = 0; index < state.config.operation_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const operation_v1 &entry = state.operations[index];
    count = static_cast<uint8_t>(
        count + (entry.valid != 0 && entry.phase == kPhaseResultReady));
  }
  return count;
}

const char *operation_name(operation_kind operation) {
  switch (operation) {
    case kOperationNodeMultiChild: return "node_multi_child";
    case kOperationInstanceEnter: return "instance_enter";
    case kOperationFrontierControl: return "frontier_control";
    case kOperationShaderResume: return "shader_resume";
    default: return "invalid";
  }
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusInvalidConfiguration: return "invalid_configuration";
    case kStatusCycleRegression: return "cycle_regression";
    case kStatusOperationCapacity: return "operation_capacity";
    case kStatusInputBandwidth: return "input_bandwidth";
    case kStatusDuplicateReservation: return "duplicate_reservation";
    case kStatusReservationNotFound: return "reservation_not_found";
    case kStatusOperandsAlreadyReady: return "operands_already_ready";
    case kStatusResultNotReady: return "result_not_ready";
  }
  return "unknown";
}

}  // namespace complex_stack_timing
}  // namespace v05
}  // namespace rtcore
