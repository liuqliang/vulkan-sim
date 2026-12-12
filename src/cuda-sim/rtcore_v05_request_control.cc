#include "rtcore_v05_request_control.h"
#include "rtcore_simulator_profile.h"

#include <cstring>
#include <cassert>

namespace rtcore {
namespace v05 {
namespace request_control {
namespace {

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool owner_valid(const owner_key_v1 &owner) {
  return owner.request_identity != 0 && owner.request_generation != 0 &&
         owner.request_control_index < kEntryCount &&
         owner.resident_warp_slot < 32 && owner.lane_id < 32;
}

bool owners_equal(const owner_key_v1 &left, const owner_key_v1 &right) {
  return owner_valid(left) && owner_valid(right) &&
         left.owner_hw_sid == right.owner_hw_sid &&
         left.request_identity == right.request_identity &&
         left.request_generation == right.request_generation &&
         left.request_control_index == right.request_control_index &&
         left.resident_warp_slot == right.resident_warp_slot &&
         left.lane_id == right.lane_id;
}

bool target_valid(target_kind target) {
  return target >= kTargetNode && target <= kTargetProcedural;
}

bool priority_valid(const entry_priority_v1 &priority) {
  return priority.valid == 1 &&
         bytes_are_zero(priority.reserved_zero,
                        sizeof(priority.reserved_zero));
}

bool priority_precedes(const entry_priority_v1 &left,
                       const entry_priority_v1 &right) {
  if (left.primary != right.primary) return left.primary < right.primary;
  if (left.secondary != right.secondary)
    return left.secondary < right.secondary;
  return left.tertiary < right.tertiary;
}

bool entry_ready_for(const entry_state_v1 &entry, target_kind target, bool split, bool instance_return_enabled, bool instance_initialize_enabled) {
  if(rtcore::simulator_profile::control_sram_prepare_enabled())
    return entry.live && entry.control.lifecycle_state==private_state::kLifecycleReady && entry.physical_destination==target;
  return entry.live == 1 &&
         entry.control.lifecycle_state == private_state::kLifecycleReady &&
         entry.control.current_target_valid == 1 &&
         physical_target(entry, split, instance_return_enabled, instance_initialize_enabled) == target &&
         (((target == kTargetFrontierControl ||
            (instance_return_enabled && is_instance_return(entry.control)) ||
            (instance_initialize_enabled && is_instance_initialize(entry))) &&
           entry.ready_entry_valid <= 1) ||
          (target != kTargetFrontierControl &&
           entry.ready_entry_valid == 1));
}

// Observe the entry before/after each successful functional mutation. No table
// scan, arbiter call, resource reservation or new hardware field is involved.
void observe_population(engine_state_v1 *state, const entry_state_v1 &entry,
                        bool add) {
  if (!entry.live) return;
  const unsigned phase = entry.control.lifecycle_state;
  assert(phase > 0 && phase < 7);
  auto &population = state->observed_phase_count[phase];
  if (add) { assert(population < kEntryCount); ++population; }
  else { assert(population); --population; }
  if (add) {
    const unsigned index=entry.owner.request_control_index;
    const bool owned=phase!=private_state::kLifecycleTerminal;
    if (owned!=bool(state->observed_nonterminal[index])) {
      auto &flow=owned ? state->observed_nonterminal_entries : state->observed_nonterminal_exits;
      if(flow==UINT64_MAX) state->observed_flow_overflow=1;
      else ++flow;
      state->observed_nonterminal[index]=owned;
    }
  }
  const target_kind target = physical_target(entry, state->split_leaf_targets, state->instance_return_enabled, state->instance_initialize_enabled);
  if (!target_valid(target) || !entry_ready_for(entry, target, state->split_leaf_targets, state->instance_return_enabled, state->instance_initialize_enabled)) return;
  auto &ready = state->observed_ready_count[target - 1];
  if (add) { assert(ready < kEntryCount); ++ready; }
  else { assert(ready); --ready; }
}

bool entry_state_valid(const entry_state_v1 &entry, bool instance_initialize_enabled) {
  if (entry.live != 1 || entry.mutation_epoch == 0 ||
      !owner_valid(entry.owner) ||
      entry.owner.request_control_index >= kEntryCount ||
      private_state::validate_request_control(entry.control) !=
          private_state::kStatusOk ||
      entry.control.request_identity != entry.owner.request_identity ||
      entry.control.request_generation != entry.owner.request_generation ||
      entry.ready_entry_valid > 1 || entry.prepared_ray_valid > 1) {
    return false;
  }
  if (entry.control.current_target_valid == 0) {
    return entry.ready_entry_valid == 0 ||
        ((entry.control.lifecycle_state == private_state::kLifecyclePaused ||
          entry.control.lifecycle_state == private_state::kLifecycleOperandWait) &&
         entry.control.stack_count && short_stack::validate_entry(entry.ready_entry));
  }
  if ((instance_initialize_enabled && is_instance_initialize(entry)) ||
      entry.control.selected_slot_class == private_state::kSlotClassFrontierControl) {
    return true;
  }
  if (entry.ready_entry_valid != 1 ||
      !short_stack::validate_entry(entry.ready_entry)) {
    return false;
  }
  return classify_entry(entry.ready_entry) ==
         static_cast<target_kind>(entry.control.selected_slot_class);
}

void make_candidate(const entry_state_v1 &entry, uint8_t bank, uint8_t row,
                    target_kind target, candidate_v1 *candidate) {
  *candidate = candidate_v1();
  candidate->valid = 1;
  candidate->bank = bank;
  candidate->row = row;
  candidate->target = target;
  candidate->work_mode=entry.work_mode;
  candidate->entry_index = index_for_bank_row(bank, row);
  candidate->expected_entry_mutation_epoch = entry.mutation_epoch;
  candidate->owner = entry.owner;
  candidate->control = entry.control;
  candidate->selected_entry = entry.ready_entry;
  candidate->selected_entry_valid = entry.ready_entry_valid;
}

void make_post_pop(const candidate_v1 &candidate,
                   private_state::request_control_v1 *control,
                   uint8_t *physical_index, uint8_t *bootstrap) {
  *control = candidate.control;
  *physical_index = candidate.control.current_target_physical_index;
  *bootstrap = candidate.control.current_target_from_bootstrap;
  if (candidate.control.current_target_from_bootstrap == 0) {
    const uint8_t index = candidate.control.current_target_physical_index;
    control->entry_valid_mask = static_cast<uint8_t>(
        control->entry_valid_mask & ~(uint8_t{1} << index));
    --control->stack_count;
    control->stack_top_ptr = control->stack_count == 0
                                 ? 0
                                 : static_cast<uint8_t>(
                                       (index + 1) %
                                       short_stack::kLogicalCapacity);
  }
  control->producer_operation_seq = 0;
  control->lifecycle_state = private_state::kLifecycleOperandWait;
  control->selected_slot_class = private_state::kSlotClassInvalid;
  control->current_target_from_bootstrap = 0;
  control->current_target_physical_index = 0;
  control->current_target_valid = 0;
}

void make_frontier_control_operand_wait(
    const candidate_v1 &candidate,
    private_state::request_control_v1 *control,
    uint8_t *physical_index, uint8_t *bootstrap) {
  *control = candidate.control;
  *physical_index = candidate.control.current_target_physical_index;
  *bootstrap = candidate.control.current_target_from_bootstrap;
  // FrontierControl is the control-plane view of the current frontier.  Its
  // reservation must not consume the protected return/replay entry.  The
  // selected postprocessing result alone mutates count/top/mask. This also
  // applies to Return dispatched to the candidate Instance domain unit.
  control->producer_operation_seq = 0;
  control->lifecycle_state = private_state::kLifecycleOperandWait;
  control->selected_slot_class = private_state::kSlotClassInvalid;
  control->current_target_from_bootstrap = 0;
  control->current_target_physical_index = 0;
  control->current_target_valid = 0;
}

status_kind accept_candidate_internal(
    engine_state_v1 *state, const candidate_v1 &candidate,
    const resource_acceptance_v1 &resources,
    uint32_t producer_operation_seq, bool advance_row_rr,
    reservation_receipt_v1 *receipt) {
  if (receipt == NULL || state == NULL || state->initialized != 1 ||
      candidate.valid != 1 || candidate.entry_index >= kEntryCount ||
      candidate.bank >= kBankCount || candidate.row >= kRowsPerBank ||
      !target_valid(static_cast<target_kind>(candidate.target)) ||
      candidate.entry_index !=
          index_for_bank_row(candidate.bank, candidate.row) ||
      producer_operation_seq == 0 ||
      resources.operation_slot_accepted > 1 ||
      resources.operand_credit_accepted > 1 ||
      resources.memory_credit_accepted > 1 ||
      !bytes_are_zero(resources.reserved_zero,
                      sizeof(resources.reserved_zero))) {
    return kStatusInvalidArgument;
  }
  *receipt = reservation_receipt_v1();
  entry_state_v1 &entry = state->entries[candidate.entry_index];
  if (!entry_state_valid(entry, state->instance_initialize_enabled) ||
      entry.mutation_epoch != candidate.expected_entry_mutation_epoch ||
      !owners_equal(entry.owner, candidate.owner) ||
      std::memcmp(&entry.control, &candidate.control,
                  sizeof(entry.control)) != 0 ||
      entry.ready_entry_valid != candidate.selected_entry_valid ||
      std::memcmp(&entry.ready_entry, &candidate.selected_entry,
                  sizeof(entry.ready_entry)) != 0) {
    return kStatusCandidateChanged;
  }
  if (!entry_ready_for(
          entry, static_cast<target_kind>(candidate.target), state->split_leaf_targets, state->instance_return_enabled, state->instance_initialize_enabled)) {
    return kStatusInvalidTarget;
  }
  if (resources.operation_slot_accepted == 0 ||
      resources.operand_credit_accepted == 0 ||
      resources.memory_credit_accepted == 0) {
    return kStatusResourceBackpressure;
  }
  reservation_receipt_v1 prepared = {};
  prepared.valid = 1;
  prepared.selected_slot_class = candidate.control.selected_slot_class;
  prepared.entry_index = candidate.entry_index;
  prepared.producer_operation_seq = producer_operation_seq;
  prepared.owner = candidate.owner;
  prepared.pre_control = candidate.control;
  prepared.selected_entry = candidate.selected_entry;
  prepared.selected_entry_valid = candidate.selected_entry_valid;
  if (candidate.target == kTargetFrontierControl ||
      (state->instance_return_enabled && is_instance_return(candidate.control))) {
    make_frontier_control_operand_wait(
        candidate, &prepared.post_pop_control,
        &prepared.selected_physical_index,
        &prepared.bootstrap_no_pop);
  } else {
    make_post_pop(candidate, &prepared.post_pop_control,
                  &prepared.selected_physical_index,
                  &prepared.bootstrap_no_pop);
  }
  prepared.post_pop_control.producer_operation_seq =
      producer_operation_seq;
  if (private_state::validate_request_control(
          prepared.post_pop_control) != private_state::kStatusOk) {
    return kStatusInvalidControl;
  }
  std::memcpy(prepared.post_pop_attributes, entry.frontier_attributes,
              sizeof(prepared.post_pop_attributes));
  observe_population(state, entry, false);
  entry.control = prepared.post_pop_control;
  entry.physical_destination=0;
  entry.ready_entry_valid = 0;
  entry.ready_entry = short_stack::entry_v0();
  entry.mutation_epoch = ++state->mutation_epoch;
  observe_population(state, entry, true);
  if (advance_row_rr) {
    state->row_rr[candidate.bank][candidate.target - 1] =
        static_cast<uint8_t>((candidate.row + 1) % kRowsPerBank);
  }
  *receipt = prepared;
  return kStatusOk;
}

}  // namespace

uint8_t bank_for_index(uint16_t entry_index) {
  return entry_index < kEntryCount
             ? static_cast<uint8_t>(entry_index % kBankCount)
             : 0xffu;
}

uint8_t row_for_index(uint16_t entry_index) {
  return entry_index < kEntryCount
             ? static_cast<uint8_t>(entry_index / kBankCount)
             : 0xffu;
}

uint16_t index_for_bank_row(uint8_t bank, uint8_t row) {
  return bank < kBankCount && row < kRowsPerBank
             ? static_cast<uint16_t>(row * kBankCount + bank)
             : kEntryCount;
}

target_kind classify_entry(const short_stack::entry_v0 &entry) {
  if (!short_stack::validate_entry(entry)) return kTargetInvalid;
  if (short_stack::control_kind(entry.control) !=
      short_stack::kEntryDirectTarget) {
    return kTargetFrontierControl;
  }
  switch (entry.payload_kind) {
    case rtcore::v05::typed_node::kInternalPayloadKind:
      return kTargetNode;
    case rtcore::v05::typed_node::kInstancePayloadKind:
      return kTargetInstance;
    case rtcore::v05::typed_node::kProceduralPayloadKind:
    case rtcore::v05::typed_node::kQuadPayloadKind:
      return kTargetPrimitive;
    default:
      return kTargetInvalid;
  }
}

target_kind logical_target(target_kind target) {
  return target == kTargetProcedural ? kTargetPrimitive : target;
}
bool is_instance_return(const private_state::request_control_v1 &control) {
  return control.selected_slot_class == private_state::kSlotClassFrontierControl &&
      control.cross_as && control.active_domain == short_stack::kDomainBlas &&
      control.stack_count == 1;
}
bool is_instance_initialize(const entry_state_v1 &entry) {
  const auto &c = entry.control;
  return !entry.prepared_ray_valid && c.selected_slot_class == private_state::kSlotClassNode &&
      c.current_target_from_bootstrap && !c.cross_as &&
      c.active_domain == short_stack::kDomainTlas && c.stack_count == 0;
}
target_kind physical_target(const entry_state_v1 &entry, bool split,
                            bool instance_return_enabled, bool instance_initialize_enabled) {
  if(rtcore::simulator_profile::control_sram_prepare_enabled() && entry.physical_destination)
    return static_cast<target_kind>(entry.physical_destination);
  const auto logical = static_cast<target_kind>(entry.control.selected_slot_class);
  if (instance_initialize_enabled && is_instance_initialize(entry))
    return kTargetInstance;
  if (instance_return_enabled && is_instance_return(entry.control))
    return kTargetInstance;
  if (split && logical == kTargetPrimitive && entry.ready_entry_valid &&
      entry.ready_entry.payload_kind == typed_node::kProceduralPayloadKind)
    return kTargetProcedural;
  return logical;
}
uint8_t target_count(const engine_state_v1 &state) {
  return state.split_leaf_targets ? kPhysicalTargetCount : kTargetCount;
}
void initialize(engine_state_v1 *state, bool split_leaf_targets,
                bool frontier_summary_enabled, bool instance_return_enabled,
                bool instance_initialize_enabled) {
  if (state == NULL) return;
  std::memset(state, 0, sizeof(*state));
  state->initialized = 1;
  state->split_leaf_targets = split_leaf_targets ? 1 : 0;
  state->frontier_summary_enabled = frontier_summary_enabled ? 1 : 0;
  state->instance_return_enabled = instance_return_enabled ? 1 : 0;
  state->instance_initialize_enabled = instance_initialize_enabled ? 1 : 0;
  state->mutation_epoch = 1;
}

status_kind publish(engine_state_v1 *state,
                    const publish_input_v1 &input) {
  if (state == NULL || state->initialized != 1 ||
      !bytes_are_zero(input.reserved_zero, sizeof(input.reserved_zero)) ||
      !owner_valid(input.owner) || input.ready_entry_valid > 1) {
    return kStatusInvalidArgument;
  }
  entry_state_v1 &entry =
      state->entries[input.owner.request_control_index];
  if (entry.live != 0) return kStatusEntryAlreadyLive;
  if (state->frontier_summary_enabled && input.control.entry_valid_mask)
    return kStatusInvalidControl; // Candidate installs an empty bootstrap Stack.
  entry_state_v1 prepared = {};
  prepared.live = 1;
  prepared.ready_entry_valid = input.ready_entry_valid;
  prepared.mutation_epoch = ++state->mutation_epoch;
  prepared.owner = input.owner;
  prepared.control = input.control;
  prepared.ready_entry = input.ready_entry;
  if (!entry_state_valid(prepared, state->instance_initialize_enabled)) return kStatusInvalidControl;
  observe_population(state, entry, false);
  prepared.work_mode=state->instance_initialize_enabled && is_instance_initialize(prepared) ? 1 :
      state->instance_return_enabled && is_instance_return(prepared.control) ? 2 : 0;
  prepared.physical_destination=0;
  prepared.physical_destination=physical_target(prepared,state->split_leaf_targets,state->instance_return_enabled,state->instance_initialize_enabled);
  entry = prepared;
  observe_population(state, entry, true);
  ++state->live_count;
  return kStatusOk;
}

status_kind peek_bank(const engine_state_v1 &state, uint8_t bank,
                      target_kind target, candidate_v1 *candidate) {
  if (candidate == NULL || state.initialized != 1 || bank >= kBankCount ||
      !target_valid(target)) {
    return kStatusInvalidArgument;
  }
  *candidate = candidate_v1();
  const uint8_t target_index = static_cast<uint8_t>(target - 1);
  const uint8_t first = state.row_rr[bank][target_index];
  for (uint8_t offset = 0; offset < kRowsPerBank; ++offset) {
    const uint8_t row = static_cast<uint8_t>((first + offset) % kRowsPerBank);
    const uint16_t index = index_for_bank_row(bank, row);
    const entry_state_v1 &entry = state.entries[index];
    if (!entry_ready_for(entry, target, state.split_leaf_targets, state.instance_return_enabled, state.instance_initialize_enabled)) continue;
    make_candidate(entry, bank, row, target, candidate);
    return kStatusOk;
  }
  return kStatusNoReadyCandidate;
}

status_kind peek_bank_ranked(
    const engine_state_v1 &state, uint8_t bank, target_kind target,
    const entry_priority_v1 priorities[kEntryCount],
    candidate_v1 *candidate) {
  if (candidate == NULL || priorities == NULL || state.initialized != 1 ||
      bank >= kBankCount || !target_valid(target)) {
    return kStatusInvalidArgument;
  }
  *candidate = candidate_v1();
  const uint8_t target_index = static_cast<uint8_t>(target - 1);
  const uint8_t first = state.row_rr[bank][target_index];
  bool selected = false;
  entry_priority_v1 selected_priority = {};
  for (uint8_t offset = 0; offset < kRowsPerBank; ++offset) {
    const uint8_t row = static_cast<uint8_t>((first + offset) % kRowsPerBank);
    const uint16_t index = index_for_bank_row(bank, row);
    const entry_state_v1 &entry = state.entries[index];
    if (!entry_ready_for(entry, target, state.split_leaf_targets, state.instance_return_enabled, state.instance_initialize_enabled) || !priority_valid(priorities[index]))
      continue;
    if (!selected || priority_precedes(priorities[index], selected_priority)) {
      selected = true;
      selected_priority = priorities[index];
      make_candidate(entry, bank, row, target, candidate);
    }
  }
  return selected ? kStatusOk : kStatusNoReadyCandidate;
}

status_kind select_target(const engine_state_v1 &state, target_kind target,
                          target_selection_v1 *selection) {
  if (selection == NULL || state.initialized != 1 ||
      !target_valid(target)) {
    return kStatusInvalidArgument;
  }
  *selection = target_selection_v1();
  selection->target = target;
  for (uint8_t bank = 0; bank < kBankCount; ++bank) {
    candidate_v1 candidate = {};
    if (peek_bank(state, bank, target, &candidate) != kStatusOk) continue;
    selection->bank_candidates[bank] = candidate;
    selection->bank_candidate_mask = static_cast<uint8_t>(
        selection->bank_candidate_mask | (uint8_t{1} << bank));
    ++selection->bank_candidate_count;
  }
  if (selection->bank_candidate_count == 0) {
    return kStatusNoReadyCandidate;
  }
  const uint8_t target_index = static_cast<uint8_t>(target - 1);
  const uint8_t first = state.bank_rr[target_index];
  for (uint8_t offset = 0; offset < kBankCount; ++offset) {
    const uint8_t bank = static_cast<uint8_t>((first + offset) % kBankCount);
    if ((selection->bank_candidate_mask & (uint8_t{1} << bank)) == 0) {
      continue;
    }
    selection->valid = 1;
    selection->selected_bank = bank;
    selection->winner = selection->bank_candidates[bank];
    return kStatusOk;
  }
  return kStatusNoReadyCandidate;
}

status_kind select_target_ranked(
    const engine_state_v1 &state, target_kind target,
    const entry_priority_v1 priorities[kEntryCount],
    target_selection_v1 *selection) {
  if (selection == NULL || priorities == NULL || state.initialized != 1 ||
      !target_valid(target)) {
    return kStatusInvalidArgument;
  }
  *selection = target_selection_v1();
  selection->target = target;
  entry_priority_v1 winner_priority = {};
  const uint8_t target_index = static_cast<uint8_t>(target - 1);
  const uint8_t first = state.bank_rr[target_index];
  for (uint8_t offset = 0; offset < kBankCount; ++offset) {
    const uint8_t bank = static_cast<uint8_t>((first + offset) % kBankCount);
    candidate_v1 candidate = {};
    if (peek_bank_ranked(state, bank, target, priorities, &candidate) !=
        kStatusOk)
      continue;
    selection->bank_candidates[bank] = candidate;
    selection->bank_candidate_mask = static_cast<uint8_t>(
        selection->bank_candidate_mask | (uint8_t{1} << bank));
    ++selection->bank_candidate_count;
    const entry_priority_v1 &priority = priorities[candidate.entry_index];
    if (selection->valid == 0 || priority_precedes(priority, winner_priority)) {
      selection->valid = 1;
      selection->selected_bank = bank;
      selection->winner = candidate;
      winner_priority = priority;
    }
  }
  return selection->valid == 1 ? kStatusOk : kStatusNoReadyCandidate;
}

namespace {
bool latch_candidate_current(const engine_state_v1 &state,
                             const bank_ready_latch_v1 &latch,
                             uint8_t bank, target_kind target) {
  const candidate_v1 &candidate = latch.candidate;
  if (candidate.valid != 1 || candidate.bank != bank ||
      candidate.target != target || candidate.entry_index >= kEntryCount ||
      bank_for_index(candidate.entry_index) != bank ||
      row_for_index(candidate.entry_index) != candidate.row)
    return false;
  const entry_state_v1 &entry = state.entries[candidate.entry_index];
  return entry_ready_for(entry, target, state.split_leaf_targets, state.instance_return_enabled, state.instance_initialize_enabled) &&
         entry.mutation_epoch == candidate.expected_entry_mutation_epoch &&
         owners_equal(entry.owner, candidate.owner);
}
}  // namespace

status_kind step_bank_ready_latches(
    const engine_state_v1 &state,
    const entry_priority_v1 priorities[kEntryCount], uint64_t cycle,
    bank_ready_latches_v1 *latches) {
  if (state.initialized != 1 || latches == NULL) return kStatusInvalidArgument;
  uint8_t occupied = 0;
  uint8_t address_occupied = 0;
  for (uint8_t bank = 0; bank < kBankCount; ++bank) {
    for (uint8_t target_index = 0; target_index < target_count(state);
         ++target_index) {
      const target_kind target =
          static_cast<target_kind>(target_index + kTargetNode);
      bank_ready_latch_v1 &latch = latches->entries[bank][target_index];
      if (latch.candidate.valid == 1 &&
          !latch_candidate_current(state, latch, bank, target)) {
        // V-only protocol failure. A nominated operation is stable until
        // accepted; discarding it would hide a second writer/cancellation.
        return kStatusCandidateChanged;
      }
      if (latch.candidate.valid != 1) {
        candidate_v1 candidate = {};
        const status_kind status = priorities != NULL
            ? peek_bank_ranked(state, bank, target, priorities, &candidate)
            : peek_bank(state, bank, target, &candidate);
        if (status != kStatusNoReadyCandidate && status != kStatusOk)
          return status;
        if (status == kStatusOk) {
          latch.candidate = candidate;
          latch.selected_cycle = cycle;
          ++latches->fills;
        }
      }
      occupied += latch.candidate.valid == 1;
      address_occupied += latch.address_valid == 1;
    }
  }
  latches->occupied_cycles += occupied;
  if (occupied > latches->max_occupied) latches->max_occupied = occupied;
  latches->address_occupied_cycles += address_occupied;
  if (address_occupied > latches->max_address_occupied)
    latches->max_address_occupied = address_occupied;
  return kStatusOk;
}

status_kind peek_bank_ready_latch(
    const engine_state_v1 &state, const bank_ready_latches_v1 &latches,
    uint8_t bank, target_kind target, uint64_t cycle,
    candidate_v1 *candidate) {
  if (candidate == NULL || state.initialized != 1 || bank >= kBankCount ||
      !target_valid(target)) return kStatusInvalidArgument;
  *candidate = candidate_v1();
  const bank_ready_latch_v1 &latch = latches.entries[bank][target - 1];
  if (latch.candidate.valid == 1 &&
      !latch_candidate_current(state, latch, bank, target))
    return kStatusCandidateChanged;
  if (latch.candidate.valid != 1 || latch.selected_cycle >= cycle)
    return kStatusNoReadyCandidate;
  *candidate = latch.candidate;
  return kStatusOk;
}

status_kind select_target_from_latches(
    const engine_state_v1 &state, const bank_ready_latches_v1 &latches,
    target_kind target, const entry_priority_v1 priorities[kEntryCount],
    uint64_t cycle, target_selection_v1 *selection) {
  if (selection == NULL || state.initialized != 1 || !target_valid(target))
    return kStatusInvalidArgument;
  *selection = target_selection_v1();
  selection->target = target;
  const uint8_t target_index = static_cast<uint8_t>(target - 1);
  const uint8_t first = state.bank_rr[target_index];
  entry_priority_v1 best_priority = {};
  for (uint8_t offset = 0; offset < kBankCount; ++offset) {
    const uint8_t bank = static_cast<uint8_t>((first + offset) % kBankCount);
    candidate_v1 candidate = {};
    const status_kind status = peek_bank_ready_latch(
        state, latches, bank, target, cycle, &candidate);
    if (status == kStatusNoReadyCandidate) continue;
    if (status != kStatusOk) return status;
    selection->bank_candidates[bank] = candidate;
    selection->bank_candidate_mask = static_cast<uint8_t>(
        selection->bank_candidate_mask | (uint8_t{1} << bank));
    ++selection->bank_candidate_count;
    if (priorities != NULL &&
        !priority_valid(priorities[candidate.entry_index]))
      continue;
    if (selection->valid == 0 ||
        (priorities != NULL && priority_precedes(
            priorities[candidate.entry_index], best_priority))) {
      selection->valid = 1;
      selection->selected_bank = bank;
      selection->winner = candidate;
      if (priorities != NULL)
        best_priority = priorities[candidate.entry_index];
    }
  }
  return selection->valid == 1 ? kStatusOk : kStatusNoReadyCandidate;
}

status_kind release_bank_ready_latch(bank_ready_latches_v1 *latches,
                                     const candidate_v1 &candidate) {
  if (latches == NULL || candidate.valid != 1 ||
      candidate.bank >= kBankCount ||
      !target_valid(static_cast<target_kind>(candidate.target)))
    return kStatusInvalidArgument;
  bank_ready_latch_v1 &latch =
      latches->entries[candidate.bank][candidate.target - 1];
  if (latch.candidate.valid != 1 ||
      latch.candidate.entry_index != candidate.entry_index ||
      latch.candidate.expected_entry_mutation_epoch !=
          candidate.expected_entry_mutation_epoch ||
      !owners_equal(latch.candidate.owner, candidate.owner))
    return kStatusCandidateChanged;
  latch = bank_ready_latch_v1();
  ++latches->grants;
  return kStatusOk;
}

status_kind attach_bank_ready_address(
    const engine_state_v1 &state, bank_ready_latches_v1 *latches,
    const private139_address_prefetch::address_ready_v1 &address,
    uint64_t cycle) {
  if (latches == NULL || state.initialized != 1 ||
      address.request_index >= kEntryCount ||
      address.target < kTargetNode ||
      (address.target > kTargetInstance && !(state.split_leaf_targets && address.target == kTargetProcedural)) ||
      address.owner == 0 || address.request_mutation_epoch == 0 ||
      address.private_epoch == 0 || address.bvh_address == 0 || cycle == 0)
    return kStatusInvalidArgument;
  const uint8_t bank = bank_for_index(address.request_index);
  bank_ready_latch_v1 &latch =
      latches->entries[bank][address.target - kTargetNode];
  const candidate_v1 &candidate = latch.candidate;
  if (!latch_candidate_current(
          state, latch, bank, static_cast<target_kind>(address.target)) ||
      candidate.entry_index != address.request_index ||
      candidate.expected_entry_mutation_epoch !=
          address.request_mutation_epoch ||
      address.owner !=
          ((static_cast<uint64_t>(candidate.owner.request_generation) << 32) |
           candidate.owner.request_identity))
    return kStatusCandidateChanged;
  if (latch.address_valid != 0) return kStatusResourceBackpressure;
  latch.address = address;
  latch.address_valid = 1;
  latch.address_received_cycle = cycle;
  ++latches->address_transfers;
  return kStatusOk;
}

status_kind peek_bank_ready_address(
    const engine_state_v1 &state, const bank_ready_latches_v1 &latches,
    uint8_t bank, target_kind target, uint64_t cycle,
    candidate_v1 *candidate,
    private139_address_prefetch::address_ready_v1 *address) {
  if (candidate == NULL || address == NULL || state.initialized != 1 ||
      bank >= kBankCount || target < kTargetNode ||
      (target > kTargetInstance && !(state.split_leaf_targets && target == kTargetProcedural)))
    return kStatusInvalidArgument;
  *candidate = candidate_v1();
  *address = private139_address_prefetch::address_ready_v1();
  const bank_ready_latch_v1 &latch = latches.entries[bank][target - 1];
  if (latch.candidate.valid == 1 &&
      !latch_candidate_current(state, latch, bank, target))
    return kStatusCandidateChanged;
  if (latch.address_valid == 1 &&
      (latch.address.request_index != latch.candidate.entry_index ||
       latch.address.request_mutation_epoch !=
           latch.candidate.expected_entry_mutation_epoch))
    return kStatusCandidateChanged;
  if (latch.address_valid != 1 || latch.selected_cycle >= cycle ||
      latch.address_received_cycle >= cycle)
    return kStatusNoReadyCandidate;
  *candidate = latch.candidate;
  *address = latch.address;
  return kStatusOk;
}

status_kind accept_candidate(engine_state_v1 *state,
                             const candidate_v1 &candidate,
                             const resource_acceptance_v1 &resources,
                             uint32_t producer_operation_seq,
                             reservation_receipt_v1 *receipt) {
  return accept_candidate_internal(state, candidate, resources,
                                   producer_operation_seq, true, receipt);
}

status_kind accept_target_winner(engine_state_v1 *state,
                                 const target_selection_v1 &selection,
                                 const resource_acceptance_v1 &resources,
                                 uint32_t producer_operation_seq,
                                 reservation_receipt_v1 *receipt) {
  if (state == NULL || selection.valid != 1 ||
      !target_valid(static_cast<target_kind>(selection.target)) ||
      selection.selected_bank >= kBankCount ||
      selection.winner.valid != 1 ||
      selection.winner.bank != selection.selected_bank ||
      selection.winner.target != selection.target) {
    return kStatusCandidateChanged;
  }
  const status_kind status = accept_candidate_internal(
      state, selection.winner, resources, producer_operation_seq, true,
      receipt);
  if (status == kStatusOk) {
    state->bank_rr[selection.target - 1] = static_cast<uint8_t>(
        (selection.selected_bank + 1) % kBankCount);
  }
  return status;
}

status_kind accept_producer_bypass(
    engine_state_v1 *state, const owner_key_v1 &owner, target_kind target,
    const resource_acceptance_v1 &resources,
    uint32_t producer_operation_seq, reservation_receipt_v1 *receipt) {
  if (state == NULL || state->initialized != 1 || !owner_valid(owner) ||
      !target_valid(target)) {
    return kStatusInvalidArgument;
  }
  const entry_state_v1 *entry = find(*state, owner);
  if (entry == NULL) return kStatusEntryNotLive;
  if (!entry_ready_for(*entry, target, state->split_leaf_targets, state->instance_return_enabled, state->instance_initialize_enabled)) return kStatusInvalidTarget;
  candidate_v1 candidate = {};
  const uint8_t bank = bank_for_index(owner.request_control_index);
  const uint8_t row = row_for_index(owner.request_control_index);
  make_candidate(*entry, bank, row, target, &candidate);
  return accept_candidate_internal(state, candidate, resources,
                                   producer_operation_seq, false, receipt);
}

status_kind accept_dedicated_resume(
    engine_state_v1 *state, const owner_key_v1 &owner,
    const resource_acceptance_v1 &resources,
    uint32_t producer_operation_seq,
    reservation_receipt_v1 *receipt) {
  if (receipt == NULL || state == NULL || state->initialized != 1 ||
      !owner_valid(owner) || producer_operation_seq == 0 ||
      resources.operation_slot_accepted > 1 ||
      resources.operand_credit_accepted > 1 ||
      resources.memory_credit_accepted > 1 ||
      !bytes_are_zero(resources.reserved_zero,
                      sizeof(resources.reserved_zero))) {
    return kStatusInvalidArgument;
  }
  *receipt = reservation_receipt_v1();
  entry_state_v1 &entry = state->entries[owner.request_control_index];
  if (!entry.live) return kStatusEntryNotLive;
  if (!owners_equal(entry.owner, owner)) return kStatusOwnerMismatch;
  if (!entry_state_valid(entry, state->instance_initialize_enabled) ||
      entry.control.lifecycle_state != private_state::kLifecyclePaused ||
      entry.control.current_target_valid != 0 ||
      entry.control.selected_slot_class != private_state::kSlotClassInvalid ||
      entry.control.union_arm !=
          private_state::shared_layout::kUnionArmBoundary ||
      (entry.control.boundary_reason !=
           private_state::shared_layout::kBoundaryReasonAnyHit &&
       entry.control.boundary_reason !=
           private_state::shared_layout::
               kBoundaryReasonProceduralIntersection)) {
    return kStatusInvalidControl;
  }
  if (resources.operation_slot_accepted == 0 ||
      resources.operand_credit_accepted == 0 ||
      resources.memory_credit_accepted == 0) {
    return kStatusResourceBackpressure;
  }
  reservation_receipt_v1 prepared = {};
  prepared.valid = 1;
  prepared.entry_index = owner.request_control_index;
  prepared.producer_operation_seq = producer_operation_seq;
  prepared.owner = owner;
  prepared.pre_control = entry.control;
  prepared.selected_entry_valid = entry.ready_entry_valid;
  prepared.selected_entry = entry.ready_entry;
  prepared.post_pop_control = entry.control;
  prepared.post_pop_control.producer_operation_seq = producer_operation_seq;
  prepared.post_pop_control.lifecycle_state =
      private_state::kLifecycleOperandWait;
  if (private_state::validate_request_control(
          prepared.post_pop_control) != private_state::kStatusOk) {
    return kStatusInvalidControl;
  }
  std::memcpy(prepared.post_pop_attributes, entry.frontier_attributes,
              sizeof(prepared.post_pop_attributes));
  observe_population(state, entry, false);
  entry.control = prepared.post_pop_control;
  entry.physical_destination=0;
  entry.mutation_epoch = ++state->mutation_epoch;
  observe_population(state, entry, true);
  *receipt = prepared;
  return kStatusOk;
}

status_kind set_prepared_ray_valid(engine_state_v1 *state,
    const owner_key_v1 &owner, bool valid) {
  if (!state || !state->initialized || !owner_valid(owner)) return kStatusInvalidArgument;
  auto &entry = state->entries[owner.request_control_index];
  if (!entry.live) return kStatusEntryNotLive;
  if (!owners_equal(entry.owner, owner)) return kStatusOwnerMismatch;
  if (entry.control.lifecycle_state == private_state::kLifecycleReady ||
      entry.control.lifecycle_state == private_state::kLifecyclePaused ||
      entry.control.lifecycle_state == private_state::kLifecycleTerminal)
    return kStatusNotQuiescent;
  entry.prepared_ray_valid = valid ? 1 : 0;
  entry.mutation_epoch = ++state->mutation_epoch;
  return kStatusOk;
}

status_kind write_frontier_attributes(engine_state_v1 *state,
    const owner_key_v1 &owner, uint8_t mask,
    const backend_v1::frontier_attribute attributes[6]) {
  if (!state || !state->initialized || !state->frontier_summary_enabled ||
      !attributes || !owner_valid(owner) || (mask & ~uint8_t{0x3f}))
    return kStatusInvalidArgument;
  entry_state_v1 &entry = state->entries[owner.request_control_index];
  if (!entry.live) return kStatusEntryNotLive;
  if (!owners_equal(entry.owner, owner)) return kStatusOwnerMismatch;
  for (unsigned i = 0; i < 6; ++i)
    if (mask & (uint8_t{1} << i)) entry.frontier_attributes[i] = attributes[i];
  entry.frontier_known_mask |= mask;
  return kStatusOk;
}

status_kind replace_after_commit(
    engine_state_v1 *state, const owner_key_v1 &owner,
    const private_state::request_control_v1 &control,
    const short_stack::entry_v0 *ready_entry) {
  if (state == NULL || state->initialized != 1 || !owner_valid(owner)) {
    return kStatusInvalidArgument;
  }
  entry_state_v1 &entry = state->entries[owner.request_control_index];
  if (!entry.live) return kStatusEntryNotLive;
  if (!owners_equal(entry.owner, owner)) return kStatusOwnerMismatch;
  // The previous operation owns publication. A Ready row has no outstanding
  // operation that could replace it (including a same-target replacement).
  // This status is a Simulator validation failure, not hardware backpressure.
  if (entry.control.lifecycle_state == private_state::kLifecycleReady)
    return kStatusNotQuiescent;
  const uint8_t before_phase = entry.control.lifecycle_state;
  const uint8_t after_phase = control.lifecycle_state;
  if ((before_phase >= private_state::kLifecyclePaused &&
       after_phase != before_phase) ||
      (before_phase >= private_state::kLifecycleOperandWait &&
       before_phase <= private_state::kLifecycleCommitWait &&
       after_phase >= private_state::kLifecycleOperandWait &&
       after_phase < before_phase))
    return kStatusNotQuiescent;
  entry_state_v1 prepared = entry;
  prepared.control = control;
  prepared.ready_entry_valid = ready_entry != NULL ? 1 : 0;
  prepared.ready_entry = ready_entry != NULL ? *ready_entry
                                             : short_stack::entry_v0();
  if (state->frontier_summary_enabled) {
    if ((control.entry_valid_mask & ~prepared.frontier_known_mask) != 0)
      return kStatusInvalidControl;
    if (ready_entry && !control.current_target_from_bootstrap) {
      const unsigned pos = control.current_target_valid &&
          control.selected_slot_class != private_state::kSlotClassFrontierControl
          ? control.current_target_physical_index : control.stack_top_ptr;
      if (pos >= 6 || prepared.frontier_attributes[pos].payload_kind != ready_entry->payload_kind ||
          prepared.frontier_attributes[pos].control != ready_entry->control)
        return kStatusInvalidControl;
    }
  }
  prepared.mutation_epoch = state->mutation_epoch + 1;
  if (!entry_state_valid(prepared, state->instance_initialize_enabled)) return kStatusInvalidControl;
  ++state->mutation_epoch;
  observe_population(state, entry, false);
  prepared.work_mode=state->instance_initialize_enabled && is_instance_initialize(prepared) ? 1 :
      state->instance_return_enabled && is_instance_return(prepared.control) ? 2 : 0;
  prepared.physical_destination=0;
  prepared.physical_destination=physical_target(prepared,state->split_leaf_targets,state->instance_return_enabled,state->instance_initialize_enabled);
  entry = prepared;
  observe_population(state, entry, true);
  return kStatusOk;
}

status_kind retire(engine_state_v1 *state, const owner_key_v1 &owner) {
  if (state == NULL || state->initialized != 1 || !owner_valid(owner)) {
    return kStatusInvalidArgument;
  }
  entry_state_v1 &entry = state->entries[owner.request_control_index];
  if (!entry.live) return kStatusEntryNotLive;
  if (!owners_equal(entry.owner, owner)) return kStatusOwnerMismatch;
  if (entry.control.lifecycle_state != private_state::kLifecycleTerminal &&
      entry.control.lifecycle_state != private_state::kLifecyclePaused) {
    return kStatusNotQuiescent;
  }
  // owner may alias entry.owner; save the index before clearing the row.
  const unsigned index=owner.request_control_index;
  state->resume_intents.clear(index);
  observe_population(state, entry, false);
  entry = entry_state_v1();
  --state->live_count;
  if(state->observed_nonterminal[index]) {
    if(state->observed_nonterminal_exits==UINT64_MAX) state->observed_flow_overflow=1;
    else ++state->observed_nonterminal_exits;
    state->observed_nonterminal[index]=0;
  }
  ++state->mutation_epoch;
  return kStatusOk;
}

const entry_state_v1 *find(const engine_state_v1 &state,
                           const owner_key_v1 &owner) {
  if (state.initialized != 1 || !owner_valid(owner)) return NULL;
  const entry_state_v1 &entry =
      state.entries[owner.request_control_index];
  return entry.live && owners_equal(entry.owner, owner) ? &entry : NULL;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusInvalidConfiguration: return "invalid_configuration";
    case kStatusEntryAlreadyLive: return "entry_already_live";
    case kStatusEntryNotLive: return "entry_not_live";
    case kStatusOwnerMismatch: return "owner_mismatch";
    case kStatusNoReadyCandidate: return "no_ready_candidate";
    case kStatusCandidateChanged: return "candidate_changed";
    case kStatusResourceBackpressure: return "resource_backpressure";
    case kStatusInvalidTarget: return "invalid_target";
    case kStatusInvalidFrontierEntry: return "invalid_frontier_entry";
    case kStatusInvalidControl: return "invalid_control";
    case kStatusNotQuiescent: return "not_quiescent";
  }
  return "unknown";
}

}  // namespace request_control
}  // namespace v05
}  // namespace rtcore
