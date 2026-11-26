#include "rtcore_simulator_profile.h"
#include "rtcore_v05_storage_path_gate.h"
#include "rtcore_replay_activity.h"
#include "rtcore_v05_primitive_timing_driver.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "rtcore_v05_stall_attribution.h"
#include "rtcore_v05_private139_arb_trace.h"

namespace rtcore {
namespace v05 {
namespace primitive_timing {
namespace {

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool valid_config(const config_v0 &config) {
  if (config.full_pipeline > 1 ||
      (config.full_pipeline && (!config.custom_compute || !config.elastic_pipeline ||
       config.primitive_initiation_interval != 1 ||
       config.pipeline_capacity != config.primitive_first_batch_latency)) ||
      config.custom_compute > 1 ||
      (config.custom_compute && (config.physical_payload_kind != typed_node::kQuadPayloadKind ||
       config.post_capacity != 1 || config.primitive_issue_width != 1)) ||
      config.post_capacity > 2 ||
      (config.post_capacity && (!config.physical_payload_kind || !config.elastic_pipeline ||
       (!config.full_pipeline && config.pipeline_capacity != 1) || config.primitive_unit_count != 1)) ||
      (config.physical_payload_kind != 0 &&
       config.physical_payload_kind != typed_node::kQuadPayloadKind &&
       config.physical_payload_kind != typed_node::kProceduralPayloadKind) ||
      config.primitive_unit_count == 0 ||
      config.primitive_unit_count > kMaxPrimitiveUnits ||
      config.primitive_first_batch_latency == 0 ||
      config.primitive_batch_width == 0 ||
      config.primitive_batch_interval == 0 ||
      config.primitive_issue_width == 0 ||
      config.primitive_issue_width > config.primitive_unit_count ||
      config.elastic_pipeline > 1) {
    return false;
  }
  if (config.elastic_pipeline != 0) {
    return config.primitive_initiation_interval != 0 &&
           config.pipeline_capacity != 0 &&
           config.pipeline_capacity <= kMaxPrimitivePipelineEntries;
  }
  return config.primitive_initiation_interval == 0 &&
         config.pipeline_capacity == 0;
}

fetch_target::status_kind peek_selected_input(const state_v0 &state,
    const fetch_target::engine_state_v0 &target, fetch_target::operation_packet_v0 *packet) {
  return state.config.physical_payload_kind
      ? fetch_target::peek_ready_leaf(target, state.config.physical_payload_kind, packet)
      : fetch_target::peek_ready_operation(target, fetch_target::kTargetPrimitive, packet);
}
fetch_target::status_kind pop_selected_input(const state_v0 &state,
    fetch_target::engine_state_v0 *target, fetch_target::operation_packet_v0 *packet) {
  return state.config.physical_payload_kind
      ? fetch_target::pop_ready_leaf(target, state.config.physical_payload_kind, true, state.last_service_cycle, packet)
      : fetch_target::pop_ready_operation(target, fetch_target::kTargetPrimitive, true, packet);
}

bool make_request_owner(
    const private_frontier::owner_binding_v0 &private_owner,
    request_owner::lane_binding_v0 *request_binding) {
  if (request_binding == NULL || private_owner.request_identity == 0 ||
      private_owner.generation == 0 ||
      private_owner.generation > request_owner::kRequestGenerationMax ||
      private_owner.resident_warp_id >=
          request_owner::kResidentWarpCapacity ||
      private_owner.private_slot_id >
          std::numeric_limits<uint16_t>::max() ||
      private_owner.lane_id >= request_owner::kLaneCapacity ||
      !bytes_are_zero(private_owner.reserved_zero,
                      sizeof(private_owner.reserved_zero))) {
    return false;
  }
  request_owner::internal_request_key_fields_v0 fields = {};
  if (request_owner::unpack_internal_request_key(
          private_owner.request_identity, &fields) !=
          request_owner::kStatusOk ||
      fields.resident_warp_slot != private_owner.resident_warp_id ||
      (request_owner::internal_request_key_encodes_lane_id() &&
       fields.lane_id != private_owner.lane_id) ||
      fields.request_generation != private_owner.generation) {
    return false;
  }
  *request_binding = request_owner::lane_binding_v0();
  request_binding->packed_request_key = private_owner.request_identity;
  request_binding->owner_hw_sid = private_owner.owner_hw_sid;
  request_binding->request_control_slot = fields.request_control_slot;
  request_binding->request_generation = fields.request_generation;
  request_binding->private_slot_id =
      static_cast<uint16_t>(private_owner.private_slot_id);
  request_binding->resident_warp_slot = fields.resident_warp_slot;
  request_binding->lane_id = private_owner.lane_id;
  return true;
}

bool live_target_matches(
    const timing_driver::state_v0 &timing_state,
    const fetch_target::operation_packet_v0 &packet,
    request_owner::lane_binding_v0 *request_binding) {
  if (!make_request_owner(packet.owner, request_binding)) return false;
  const timing_driver::lane_control_state_v0 *control =
      timing_driver::find_live_lane_control(
          timing_state, *request_binding);
  return control != NULL &&
         control->live_target_operation_seq ==
             packet.target_operation_seq &&
         control->live_commit_producer_operation_seq == 0 &&
         control->live_commit_epoch == 0 &&
         control->pending_recovery_operation_seq == 0 &&
         control->live_memory_transaction_count == 0 &&
         control->live_commit_memory_transaction_count == 0;
}

void emit_attempt(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq, uint64_t service_cycle,
    uint16_t arbitration_slot,
    stall_attribution::stage_kind stage,
    stall_attribution::outcome_kind outcome,
    stall_attribution::action_kind action,
    stall_attribution::reason_kind reason) {
  if (!stall_attribution::enabled()) return;
  stall_attribution::attempt_record_v0 record = {};
  record.service_cycle = service_cycle;
  record.owner_hw_sid = owner.owner_hw_sid;
  record.request_identity = owner.request_identity;
  record.request_generation = owner.generation;
  record.operation_seq = operation_seq;
  record.chunk_id = 0;
  record.chunk_count = 1;
  record.arbitration_slot = arbitration_slot;
  record.lane_id = owner.lane_id;
  record.unit = stall_attribution::kUnitPrimitive;
  record.stage = stage;
  record.outcome = outcome;
  record.action = action;
  record.reason = reason;
  stall_attribution::emit_attempt(record);
}

unsigned population_count(uint64_t mask) {
  unsigned count = 0;
  while (mask != 0) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    mask &= mask - 1;
    ++count;
  }
  return count;
}

uint64_t compute_latency(const config_v0 &config,
                         uint64_t input_slot_mask) {
  const unsigned slot_count = population_count(input_slot_mask);
  if (slot_count == 0) return 0;
  const unsigned batch_count =
      (slot_count + config.primitive_batch_width - 1) /
      config.primitive_batch_width;
  return static_cast<uint64_t>(
      config.primitive_first_batch_latency) +
      static_cast<uint64_t>(batch_count - 1) *
          config.primitive_batch_interval;
}

bool result_requires_internal_successor(
    const typed_primitive::route_result_v0 &result) {
  return result.result_kind ==
             typed_primitive::kRouteResultNoCandidate ||
         result.result_kind ==
             typed_primitive::kRouteResultCommitOpaque;
}

int find_idle_unit(const state_v0 &state) {
  for (unsigned index = 0;
       index < state.config.primitive_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state.units[index].phase == kUnitIdle &&
        state.private139_input_reservations[index].valid == 0) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int find_available_pipeline_unit(const state_v0 &state,
                                 uint64_t service_cycle,
                                 uint16_t issued_unit_mask) {
  for (unsigned index = 0;
       index < state.config.primitive_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const uint16_t unit_bit = static_cast<uint16_t>(1u << index);
    if ((issued_unit_mask & unit_bit) == 0 &&
        state.private139_input_reservations[index].valid == 0 &&
        state.units[index].next_issue_cycle <= service_cycle) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int find_free_pipeline(const state_v0 &state, uint64_t cycle) {
  if (!state.config.full_pipeline && state.config.post_capacity && state.compute_used &&
      state.compute_released_cycle >= cycle) return -1;
  for (unsigned index = 0; index < state.config.pipeline_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state.pipeline[index].valid == 0 &&
        state.private139_pipeline_reserved[index] == 0) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

unsigned result_capacity(const state_v0 &state) {
  return state.config.post_capacity ? state.config.post_capacity : state.config.pipeline_capacity;
}
const pipeline_entry_v0 &result_entry(const state_v0 &state, unsigned i) {
  return state.config.post_capacity ? state.posts[i].value : state.pipeline[i];
}
pipeline_entry_v0 &result_entry(state_v0 &state, unsigned i) {
  return state.config.post_capacity ? state.posts[i].value : state.pipeline[i];
}
status_kind release_posts(state_v0 *state, uint64_t cycle, const result_sink_v0 *sink) {
  if (!state->config.post_capacity) return kStatusOk;
  if (!sink || !sink->payload_captured) return kStatusInvalidArgument;
  for (unsigned i = 0; i < state->config.post_capacity; ++i) {
    auto &post = state->posts[i];
    uint64_t captured_cycle = 0;
    if (post.value.valid && post.forwarded && post.forwarded_cycle < cycle &&
        sink->payload_captured(post.value.operation_packet.owner,
            post.value.operation_packet.target_operation_seq, &captured_cycle, sink->context)) {
      if (captured_cycle > cycle || post.private_result_valid || post.memory_pending_mask) return kStatusQueueInvariant;
      post.value = pipeline_entry_v0();
      post.forwarded = 0;
      post.released_cycle = std::max(captured_cycle, post.forwarded_cycle);
      ++state->total_post_releases;
    }
  }
  return kStatusOk;
}
// The elastic pipeline has one output stage; later owners remain internal
// until the preceding owner departs, even if their minimum latency elapsed.
unsigned oldest_pipeline_owner(const state_v0 &state) {
  unsigned selected = state.config.pipeline_capacity;
  for (unsigned i = 0; i < state.config.pipeline_capacity; ++i) {
    if (state.pipeline[i].valid &&
        (selected == state.config.pipeline_capacity ||
         state.pipeline[i].issue_age < state.pipeline[selected].issue_age))
      selected = i;
  }
  return selected;
}
uint64_t head_ready_cycle(const state_v0 &state, unsigned index) {
  uint64_t ready = state.pipeline[index].result_ready_cycle;
  if (state.config.full_pipeline && state.compute_used)
    ready = std::max(ready, state.compute_released_cycle + 1);
  return ready;
}
status_kind handoff_compute_outputs(state_v0 *state, uint64_t cycle, cycle_result_v0 *result) {
  if (!state->config.post_capacity) return kStatusOk;
  // Full pipeline returns in admission order. Slot allocation may wrap;
  // array index is not age. Select the oldest owner even if not yet mature.
  const unsigned selected = state->config.full_pipeline
      ? oldest_pipeline_owner(*state) : 0;
  const uint64_t due=state->backend_events_enabled ?
      state->compute_events.select(cycle,state->config.pipeline_capacity,
        [&](unsigned i){return state->pipeline[i].valid && state->pipeline[i].result_ready_cycle<=cycle;}) :
      rtcore::replay_events::full_mask(state->config.pipeline_capacity);
  if(selected>=state->config.pipeline_capacity || !(due&(uint64_t{1}<<selected)))return kStatusOk;
  auto &compute=state->pipeline[selected];
  if(!compute.valid || head_ready_cycle(*state, selected)>cycle)return kStatusOk;
  for (unsigned i = 0; i < state->config.post_capacity; ++i) {
    auto &post = state->posts[i];
    if (post.value.valid || (post.used && post.released_cycle >= cycle)) continue;
    if (cycle == std::numeric_limits<uint64_t>::max()) return kStatusCounterExhausted;
    post.value = compute; post.used = 1; post.forwarded = 0;
    post.value.result_ready_cycle = head_ready_cycle(*state, selected);
    post.ready_cycle = cycle + 1;
    if(state->backend_events_enabled) {
      state->compute_events.erase(selected);state->post_events.insert(i,post.ready_cycle);++state->replay_revision;
    }
    compute = pipeline_entry_v0();
    state->compute_used = 1; state->compute_released_cycle = cycle;
    ++state->total_post_handoffs;
    state->max_active_posts = std::max(state->max_active_posts, active_post_count(*state));
    return kStatusOk;
  }
  ++state->total_post_blocked_cycles;
  result->stall_mask |= kStallResultSinkBackpressure;
  return kStatusOk;
}

bool result_candidate_precedes(
    const fetch_target::operation_packet_v0 &left, uint64_t left_age,
    const fetch_target::operation_packet_v0 &right, uint64_t right_age,
    const private139_result_order::order_v0 *order) {
  if (order == NULL || order->policy == private139_result_order::kInherit)
    return left_age < right_age;
  request_owner::lane_binding_v0 lhs = {};
  request_owner::lane_binding_v0 rhs = {};
  if (!make_request_owner(left.owner, &lhs) ||
      !make_request_owner(right.owner, &rhs))
    std::abort();
  return private139_result_order::precedes(
      order, lhs.request_control_slot, left_age,
      rhs.request_control_slot, right_age);
}

int find_oldest_matured_pipeline(
    const state_v0 &state, uint64_t service_cycle,
    const private139_result_order::order_v0 *order, uint64_t attempted = 0) {
  int selected = -1;
  uint64_t selected_age = std::numeric_limits<uint64_t>::max();
  uint64_t selected_mask=state.backend_events_enabled ? state.post_events.select(service_cycle,result_capacity(state),
      [&](unsigned i){const auto &p=state.posts[i];return p.value.valid && !p.forwarded && p.ready_cycle<=service_cycle && p.value.result_ready_cycle<=service_cycle;}) : rtcore::replay_events::full_mask(result_capacity(state));
  selected_mask &= ~attempted;
  while(selected_mask) {
    const unsigned index=rtcore::replay_events::take_first(selected_mask);
    const pipeline_entry_v0 &entry = result_entry(state, index);
    if (entry.valid == 0 || entry.result_ready_cycle > service_cycle ||
        (state.config.post_capacity && (state.posts[index].forwarded || state.posts[index].ready_cycle > service_cycle))) {
      continue;
    }
    if (selected < 0 || result_candidate_precedes(
            entry.operation_packet, entry.issue_age,
            result_entry(state, selected).operation_packet, selected_age,
            order)) {
      selected = static_cast<int>(index);
      selected_age = entry.issue_age;
    }
  }
  return selected;
}

int find_oldest_matured(
    state_v0 *state, uint64_t service_cycle,
    const private139_result_order::order_v0 *order) {
  int selected = -1;
  uint64_t selected_age = std::numeric_limits<uint64_t>::max();
  for (unsigned index = 0;
       index < state->config.primitive_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    unit_state_v0 &unit = state->units[index];
    if (unit.phase == kUnitExecutingLeaf &&
        unit.result_ready_cycle <= service_cycle) {
      unit.phase = kUnitOutputPending;
    }
    if (unit.phase == kUnitOutputPending &&
        (selected < 0 || result_candidate_precedes(
            unit.operation_packet, unit.issue_age,
            state->units[selected].operation_packet, selected_age,
            order))) {
      selected = static_cast<int>(index);
      selected_age = unit.issue_age;
    }
  }
  return selected;
}

status_kind capture_matured(
    state_v0 *state, timing_driver::state_v0 *timing_state,
    uint64_t service_cycle, const result_sink_v0 *result_sink,
    cycle_result_v0 *result) {
  for (unsigned captured = 0;
       captured < state->config.primitive_issue_width; ++captured) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const int index = find_oldest_matured(
        state, service_cycle,
        result_sink == NULL ? NULL : result_sink->result_order);
    if (index < 0) return kStatusOk;
    unit_state_v0 &unit = state->units[index];
    if (result_sink == NULL || result_sink->accept == NULL) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultSinkBackpressure);
      emit_attempt(
          unit.operation_packet.owner,
          unit.operation_packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(captured),
          stall_attribution::kStageCapture,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonResultSinkCapacity);
      return kStatusOk;
    }
    if (unit.operator_invocation_count != 1 ||
        unit.typed_result.status != typed_primitive::kStatusOk) {
      return kStatusInvalidOperationPacket;
    }
    request_owner::lane_binding_v0 request_binding = {};
    if (!live_target_matches(*timing_state, unit.operation_packet,
                             &request_binding)) {
      return kStatusOwnerMismatch;
    }
    const private139_arb_trace::candidate_snapshot pmu_winner =
        result_sink != NULL && result_sink->result_order != NULL &&
                private139_arb_trace::enabled()
            ? private139_arb_trace::capture(
                  result_sink->result_order->trace_controls,
                  request_binding.request_control_slot)
            : private139_arb_trace::candidate_snapshot();

    timing_driver::state_v0 staged_timing = *timing_state;
    uint32_t commit_epoch = 0;
    uint32_t target_operation_seq = 0;
    if (timing_driver::begin_result_commit(
            &staged_timing, request_binding,
            unit.operation_packet.target_operation_seq,
            &commit_epoch) != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }
    if (result_requires_internal_successor(unit.typed_result) &&
        timing_driver::allocate_commit_successor_operation(
            &staged_timing, request_binding,
            unit.operation_packet.target_operation_seq, commit_epoch,
            &target_operation_seq) != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }

    completed_receipt_v0 receipt = {};
    receipt.operation_packet = unit.operation_packet;
    receipt.typed_input = unit.typed_input;
    receipt.typed_result = unit.typed_result;
    receipt.issue_age = unit.issue_age;
    receipt.issue_cycle = unit.issue_cycle;
    receipt.result_ready_cycle = unit.result_ready_cycle;
    receipt.capture_cycle = service_cycle;
    receipt.producer_operation_seq =
        unit.operation_packet.target_operation_seq;
    receipt.commit_epoch = commit_epoch;
    receipt.target_operation_seq = target_operation_seq;
    receipt.valid = 1;
    receipt.operator_invocation_count =
        unit.operator_invocation_count;
    receipt.unit_index = static_cast<uint8_t>(index);
    const result_sink_kind sink_status =
        result_sink->accept(
            &receipt, &staged_timing, result_sink->context);
    if (sink_status == kResultSinkBackpressure) {
        rtcore::replay_activity::add(rtcore::replay_activity::sink_wait);
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultSinkBackpressure);
      emit_attempt(
          unit.operation_packet.owner,
          unit.operation_packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(captured),
          stall_attribution::kStageCapture,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonResultSinkCapacity);
      return kStatusOk;
    }
    if (sink_status != kResultSinkAccepted) {
      return kStatusResultSinkRejected;
    }

    *timing_state = staged_timing;
    private139_result_order::note_grant(
        result_sink == NULL ? NULL : result_sink->result_order,
        request_binding.request_control_slot);
    if (result_sink != NULL && result_sink->result_order != NULL)
      private139_arb_trace::grant(
          "E", result_sink->result_order->trace_owner_hw_sid,
          service_cycle, 0, pmu_winner);
    if (captured + 1 >= state->config.primitive_issue_width &&
        result_sink != NULL && result_sink->result_order != NULL &&
        private139_arb_trace::enabled()) {
      for (unsigned other_index = 0;
           other_index < state->config.primitive_unit_count;
           ++other_index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
        if (other_index == static_cast<unsigned>(index)) continue;
        const unit_state_v0 &other = state->units[other_index];
        if ((other.phase != kUnitOutputPending &&
             !(other.phase == kUnitExecutingLeaf &&
               other.result_ready_cycle <= service_cycle)) ||
            other.result_ready_cycle > service_cycle)
          continue;
        request_owner::lane_binding_v0 loser = {};
        if (!make_request_owner(other.operation_packet.owner, &loser))
          std::abort();
        private139_arb_trace::pair(
            "E", result_sink->result_order->trace_owner_hw_sid,
            service_cycle, 0, pmu_winner,
            private139_arb_trace::capture(
                result_sink->result_order->trace_controls,
                loser.request_control_slot));
      }
    }
    result->completed[result->captured_result_count++] = receipt;
    rtcore::replay_activity::add(rtcore::replay_activity::captured);
    emit_attempt(
        unit.operation_packet.owner,
        unit.operation_packet.target_operation_seq, service_cycle,
        static_cast<uint16_t>(captured),
        stall_attribution::kStageCapture,
        stall_attribution::kOutcomeProgress,
        stall_attribution::kActionCapture,
        stall_attribution::kReasonNone);
    unit = unit_state_v0();
    ++state->total_results_captured;
  }
  return kStatusOk;
}

status_kind capture_matured_pipeline(
    state_v0 *state, timing_driver::state_v0 *timing_state,
    uint64_t service_cycle, const result_sink_v0 *result_sink,
    cycle_result_v0 *result) {
  const unsigned width=state->config.post_capacity ? state->config.post_capacity : state->config.primitive_issue_width;
  uint64_t attempted=0;
  for (unsigned captured = 0; captured < width;) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const int index = find_oldest_matured_pipeline(
        *state, service_cycle,
        result_sink == NULL ? NULL : result_sink->result_order, attempted);
    if (index < 0) return kStatusOk;
    attempted |= uint64_t{1} << index;
    pipeline_entry_v0 &entry = result_entry(*state, index);
    if (result_sink == NULL || result_sink->accept == NULL) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultSinkBackpressure);
      emit_attempt(
          entry.operation_packet.owner,
          entry.operation_packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(captured),
          stall_attribution::kStageCapture,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonResultSinkCapacity);
      return kStatusOk;
    }
    if (entry.operator_invocation_count != 1 ||
        entry.typed_result.status != typed_primitive::kStatusOk) {
      return kStatusInvalidOperationPacket;
    }
    request_owner::lane_binding_v0 request_binding = {};
    if (!live_target_matches(*timing_state, entry.operation_packet,
                             &request_binding)) {
      return kStatusOwnerMismatch;
    }
    const private139_arb_trace::candidate_snapshot pmu_winner =
        result_sink != NULL && result_sink->result_order != NULL &&
                private139_arb_trace::enabled()
            ? private139_arb_trace::capture(
                  result_sink->result_order->trace_controls,
                  request_binding.request_control_slot)
            : private139_arb_trace::candidate_snapshot();

    timing_driver::state_v0 staged_timing = *timing_state;
    uint32_t commit_epoch = 0;
    uint32_t target_operation_seq = 0;
    if (timing_driver::begin_result_commit(
            &staged_timing, request_binding,
            entry.operation_packet.target_operation_seq,
            &commit_epoch) != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }
    if (result_requires_internal_successor(entry.typed_result) &&
        timing_driver::allocate_commit_successor_operation(
            &staged_timing, request_binding,
            entry.operation_packet.target_operation_seq, commit_epoch,
            &target_operation_seq) != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }

    completed_receipt_v0 receipt = {};
    receipt.operation_packet = entry.operation_packet;
    receipt.typed_input = entry.typed_input;
    receipt.typed_result = entry.typed_result;
    receipt.issue_age = entry.issue_age;
    receipt.issue_cycle = entry.issue_cycle;
    receipt.result_ready_cycle = entry.result_ready_cycle;
    receipt.capture_cycle = service_cycle;
    receipt.producer_operation_seq =
        entry.operation_packet.target_operation_seq;
    receipt.commit_epoch = commit_epoch;
    receipt.target_operation_seq = target_operation_seq;
    receipt.valid = 1;
    receipt.operator_invocation_count = entry.operator_invocation_count;
    receipt.unit_index = entry.unit_index;
    const result_sink_kind sink_status =
        result_sink->accept(
            &receipt, &staged_timing, result_sink->context);
    if (sink_status == kResultSinkBackpressure) {
        rtcore::replay_activity::add(rtcore::replay_activity::sink_wait);
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultSinkBackpressure);
      emit_attempt(
          entry.operation_packet.owner,
          entry.operation_packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(captured),
          stall_attribution::kStageCapture,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonResultSinkCapacity);
      continue;
    }
    if (sink_status != kResultSinkAccepted) {
      return kStatusResultSinkRejected;
    }

    *timing_state = staged_timing;
    private139_result_order::note_grant(
        result_sink == NULL ? NULL : result_sink->result_order,
        request_binding.request_control_slot);
    if (result_sink != NULL && result_sink->result_order != NULL)
      private139_arb_trace::grant(
          "E", result_sink->result_order->trace_owner_hw_sid,
          service_cycle, 0, pmu_winner);
    if (captured + 1 >= width &&
        result_sink != NULL && result_sink->result_order != NULL &&
        private139_arb_trace::enabled()) {
      for (unsigned other_index = 0;
           other_index < result_capacity(*state);
           ++other_index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
        if (other_index == static_cast<unsigned>(index)) continue;
        const pipeline_entry_v0 &other = result_entry(*state, other_index);
        if (other.valid != 1 || other.result_ready_cycle > service_cycle ||
            (state->config.post_capacity && (state->posts[other_index].forwarded ||
             state->posts[other_index].ready_cycle > service_cycle))) continue;
        request_owner::lane_binding_v0 loser = {};
        if (!make_request_owner(other.operation_packet.owner, &loser))
          std::abort();
        private139_arb_trace::pair(
            "E", result_sink->result_order->trace_owner_hw_sid,
            service_cycle, 0, pmu_winner,
            private139_arb_trace::capture(
                result_sink->result_order->trace_controls,
                loser.request_control_slot));
      }
    }
    result->completed[result->captured_result_count++] = receipt;
    rtcore::replay_activity::add(rtcore::replay_activity::captured);
    emit_attempt(
        entry.operation_packet.owner,
        entry.operation_packet.target_operation_seq, service_cycle,
        static_cast<uint16_t>(captured),
        stall_attribution::kStageCapture,
        stall_attribution::kOutcomeProgress,
        stall_attribution::kActionCapture,
        stall_attribution::kReasonNone);
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_pipeline.erase(index); }
    if (state->config.post_capacity) {
      if(state->backend_events_enabled)state->post_events.erase(index);
      state->posts[index].forwarded = 1;
      state->posts[index].forwarded_cycle = service_cycle;
      entry.typed_input = typed_primitive::route_input_v0();
      entry.typed_result = typed_primitive::route_result_v0();
    } else {
      entry = pipeline_entry_v0();
    }
    ++state->total_results_captured;
    ++captured;
  }
  return kStatusOk;
}

status_kind issue_operations(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    const timing_driver::state_v0 &timing_state,
    uint64_t service_cycle, cycle_result_v0 *result) {
  for (unsigned issued = 0;
       issued < state->config.primitive_issue_width; ++issued) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    fetch_target::operation_packet_v0 packet = {};
    const fetch_target::status_kind peek_status =
        peek_selected_input(*state, *target_state, &packet);
    if (peek_status == fetch_target::kStatusNoReadyOperation) {
      return kStatusOk;
    }
    if (peek_status != fetch_target::kStatusOk) {
      return kStatusQueueInvariant;
    }
    int unit_index = -1;
    if (packet.private139_input_reservation_valid != 0) {
      unit_index = packet.private139_reserved_unit_id;
      if (unit_index < 0 ||
          unit_index >= state->config.primitive_unit_count ||
          packet.private139_operand_due_cycle != service_cycle) {
        return kStatusQueueInvariant;
      }
      const private139_input_reservation_v0 &reservation =
          state->private139_input_reservations[unit_index];
      if (reservation.valid != 1 ||
          reservation.reservation_id != packet.reservation_id ||
          reservation.operation_seq != packet.target_operation_seq ||
          reservation.due_cycle != service_cycle ||
          reservation.pipeline_index != 0xffu ||
          state->units[unit_index].phase != kUnitIdle)
        return kStatusQueueInvariant;
    } else {
      unit_index = find_idle_unit(*state);
    }
    if (unit_index < 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallUnitUnavailable);
      emit_attempt(
          packet.owner, packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(issued),
          stall_attribution::kStageIssue,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonUnitBusy);
      return kStatusOk;
    }
    request_owner::lane_binding_v0 request_binding = {};
    if (!live_target_matches(timing_state, packet,
                             &request_binding)) {
      return kStatusOwnerMismatch;
    }
    typed_primitive::route_input_v0 input = {};
    if (functional_driver::prepare_primitive_operator_input(
            packet, &input) != functional_driver::kStatusOk) {
      return kStatusInvalidOperationPacket;
    }
    const uint64_t latency =
        compute_latency(state->config, input.input_slot_mask);
    if (state->next_issue_age ==
            std::numeric_limits<uint64_t>::max() ||
        latency >
            std::numeric_limits<uint64_t>::max() - service_cycle) {
      return kStatusCounterExhausted;
    }
    const typed_primitive::route_result_v0 typed_result =
        typed_primitive::execute_route(input);
    if (typed_result.status != typed_primitive::kStatusOk ||
        typed_result.typed_operator_invocation_count != 1) {
      if (typed_result.status == typed_primitive::kStatusInvalidRouteInput) {
        std::fprintf(stderr,
            "GPGPU-Sim RTCORE_V05_PRIMITIVE_ROUTE_INPUT_FAULT "
            "request_identity=%u operation_seq=%u "
            "projection_kind=%u hit_valid=%u hit_t=%g "
            "hit_geometry=%u hit_metadata=0x%llx "
            "ray_t_min=%g ray_t_max=%g as_base=0x%llx "
            "as_size=%llu as_type=%u operation_kind=%u "
            "leaf_address=0x%llx slot_mask=0x%llx\n",
            packet.owner.request_identity, packet.target_operation_seq,
            input.committed_projection_kind,
            input.current_committed_hit.valid,
            input.current_committed_hit.hit_t,
            input.current_committed_hit.geometry_type,
            static_cast<unsigned long long>(
                input.current_committed_hit.instance_metadata_ref),
            input.ray.t_min,
            input.ray.t_max,
            static_cast<unsigned long long>(
                input.decode_context.device_base),
            static_cast<unsigned long long>(
                input.decode_context.device_range_bytes),
            input.decode_context.as_object.as_type, input.operation_kind,
            static_cast<unsigned long long>(input.leaf_fetch_address),
            static_cast<unsigned long long>(input.input_slot_mask));
        std::fflush(stderr);
      }
      result->typed_operator_status = typed_result.status;
      return kStatusOperatorFailed;
    }
    fetch_target::operation_packet_v0 popped = {};
    if (pop_selected_input(*state, target_state, &popped) != fetch_target::kStatusOk ||
        std::memcmp(&packet, &popped, sizeof(packet)) != 0) {
      return kStatusQueueInvariant;
    }

    unit_state_v0 &unit = state->units[unit_index];
    if (packet.private139_input_reservation_valid != 0)
      state->private139_input_reservations[unit_index] =
          private139_input_reservation_v0();
    unit = unit_state_v0();
    unit.operation_packet = popped;
    unit.typed_input = input;
    unit.typed_result = typed_result;
    unit.issue_age = state->next_issue_age++;
    unit.issue_cycle = service_cycle;
    unit.result_ready_cycle = service_cycle + latency;
    unit.phase = kUnitExecutingLeaf;
    unit.operator_invocation_count = 1;
    ++state->total_operator_invocations;
    ++result->issued_count;
    rtcore::replay_activity::add(rtcore::replay_activity::issued);
    emit_attempt(
        popped.owner, popped.target_operation_seq, service_cycle,
        static_cast<uint16_t>(issued),
        stall_attribution::kStageIssue,
        stall_attribution::kOutcomeProgress,
        stall_attribution::kActionIssue,
        stall_attribution::kReasonNone);
  }
  return kStatusOk;
}

status_kind issue_pipeline_operations(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    const timing_driver::state_v0 &timing_state,
    uint64_t service_cycle, cycle_result_v0 *result, const result_sink_v0 *sink) {
  uint16_t issued_unit_mask = 0;
  for (unsigned issued = 0;
       issued < state->config.primitive_issue_width; ++issued) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    fetch_target::operation_packet_v0 packet = {};
    const fetch_target::status_kind peek_status =
        peek_selected_input(*state, *target_state, &packet);
    if (peek_status == fetch_target::kStatusNoReadyOperation) {
      return kStatusOk;
    }
    if (peek_status != fetch_target::kStatusOk) {
      return kStatusQueueInvariant;
    }
    int pipeline_index = -1;
    int unit_index = -1;
    if (packet.private139_input_reservation_valid != 0) {
      unit_index = packet.private139_reserved_unit_id;
      if (unit_index < 0 ||
          unit_index >= state->config.primitive_unit_count ||
          packet.private139_operand_due_cycle != service_cycle)
        return kStatusQueueInvariant;
      const private139_input_reservation_v0 &reservation =
          state->private139_input_reservations[unit_index];
      if (reservation.valid != 1 ||
          reservation.reservation_id != packet.reservation_id ||
          reservation.operation_seq != packet.target_operation_seq ||
          reservation.due_cycle != service_cycle ||
          reservation.pipeline_index >= state->config.pipeline_capacity ||
          state->private139_pipeline_reserved[
              reservation.pipeline_index] != 1 ||
          state->pipeline[reservation.pipeline_index].valid != 0 ||
          state->units[unit_index].next_issue_cycle > service_cycle)
        return kStatusQueueInvariant;
      pipeline_index = reservation.pipeline_index;
    } else {
      pipeline_index = find_free_pipeline(*state, service_cycle);
      unit_index = find_available_pipeline_unit(
          *state, service_cycle, issued_unit_mask);
    }
    if (pipeline_index < 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallPipelineFull);
      emit_attempt(
          packet.owner, packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(issued),
          stall_attribution::kStageIssue,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonPipelineCapacity);
      return kStatusOk;
    }
    if (unit_index < 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallUnitUnavailable);
      emit_attempt(
          packet.owner, packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(issued),
          stall_attribution::kStageIssue,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonUnitBusy);
      return kStatusOk;
    }
    request_owner::lane_binding_v0 request_binding = {};
    if (!live_target_matches(timing_state, packet,
                             &request_binding)) {
      return kStatusOwnerMismatch;
    }
    typed_primitive::route_input_v0 input = {};
    if (functional_driver::prepare_primitive_operator_input(
            packet, &input) != functional_driver::kStatusOk) {
      return kStatusInvalidOperationPacket;
    }
    uint64_t latency =
        compute_latency(state->config, input.input_slot_mask);
    if (state->next_issue_age ==
            std::numeric_limits<uint64_t>::max() ||
        latency >
            std::numeric_limits<uint64_t>::max() - service_cycle) {
      return kStatusCounterExhausted;
    }
    typed_primitive::route_result_v0 typed_result{};
    if (state->config.custom_compute) {
      if (!sink || !sink->evaluate ||
          !sink->evaluate(packet, input, &typed_result, &latency, sink->context) ||
          !latency || latency > UINT64_MAX - service_cycle)
        return kStatusOperatorFailed;
    } else {
      typed_result = typed_primitive::execute_route(input);
    }
    if(state->config.full_pipeline && latency != state->config.primitive_first_batch_latency)
      return kStatusOperatorFailed;
    if (typed_result.status != typed_primitive::kStatusOk ||
        typed_result.typed_operator_invocation_count != 1) {
      if (typed_result.status == typed_primitive::kStatusInvalidRouteInput) {
        std::fprintf(stderr,
            "GPGPU-Sim RTCORE_V05_PRIMITIVE_ROUTE_INPUT_FAULT "
            "request_identity=%u operation_seq=%u "
            "projection_kind=%u hit_valid=%u hit_t=%g "
            "hit_geometry=%u hit_metadata=0x%llx "
            "ray_t_min=%g ray_t_max=%g as_base=0x%llx "
            "as_size=%llu as_type=%u operation_kind=%u "
            "leaf_address=0x%llx slot_mask=0x%llx\n",
            packet.owner.request_identity, packet.target_operation_seq,
            input.committed_projection_kind,
            input.current_committed_hit.valid,
            input.current_committed_hit.hit_t,
            input.current_committed_hit.geometry_type,
            static_cast<unsigned long long>(
                input.current_committed_hit.instance_metadata_ref),
            input.ray.t_min,
            input.ray.t_max,
            static_cast<unsigned long long>(
                input.decode_context.device_base),
            static_cast<unsigned long long>(
                input.decode_context.device_range_bytes),
            input.decode_context.as_object.as_type, input.operation_kind,
            static_cast<unsigned long long>(input.leaf_fetch_address),
            static_cast<unsigned long long>(input.input_slot_mask));
        std::fflush(stderr);
      }
      result->typed_operator_status = typed_result.status;
      return kStatusOperatorFailed;
    }
    fetch_target::operation_packet_v0 popped = {};
    if (pop_selected_input(*state, target_state, &popped) != fetch_target::kStatusOk ||
        std::memcmp(&packet, &popped, sizeof(packet)) != 0) {
      return kStatusQueueInvariant;
    }

    pipeline_entry_v0 &entry = state->pipeline[pipeline_index];
    if (packet.private139_input_reservation_valid != 0) {
      state->private139_pipeline_reserved[pipeline_index] = 0;
      state->private139_input_reservations[unit_index] =
          private139_input_reservation_v0();
    }
    entry = pipeline_entry_v0();
    entry.operation_packet = popped;
    entry.typed_input = input;
    entry.typed_result = typed_result;
    entry.issue_age = state->next_issue_age++;
    entry.issue_cycle = service_cycle;
    entry.result_ready_cycle = service_cycle + latency;
    entry.valid = 1;
    if (state->backend_events_enabled) {state->compute_events.insert(pipeline_index,entry.result_ready_cycle);++state->replay_revision;}
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_pipeline.insert(pipeline_index, entry.result_ready_cycle); }
    entry.unit_index = static_cast<uint8_t>(unit_index);
    entry.operator_invocation_count = 1;
    state->units[unit_index].next_issue_cycle =
        service_cycle + state->config.primitive_initiation_interval;
    issued_unit_mask = static_cast<uint16_t>(
        issued_unit_mask | (1u << unit_index));
    ++state->total_operator_invocations;
    ++result->issued_count;
    rtcore::replay_activity::add(rtcore::replay_activity::issued);
    emit_attempt(
        popped.owner, popped.target_operation_seq, service_cycle,
        static_cast<uint16_t>(issued),
        stall_attribution::kStageIssue,
        stall_attribution::kOutcomeProgress,
        stall_attribution::kActionIssue,
        stall_attribution::kReasonNone);
  }
  return kStatusOk;
}

}  // namespace

uint8_t active_post_count(const state_v0 &state) {
  uint8_t count = 0;
  for (unsigned i = 0; i < state.config.post_capacity; ++i) count += state.posts[i].value.valid != 0;
  return count;
}

namespace {
bool final_owner_matches(const post_entry_v1 &post,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq) {
  const auto &p = post.value.operation_packet;
  return post.value.valid && seq && p.target_operation_seq == seq &&
      p.owner.owner_hw_sid == owner.owner_hw_sid &&
      p.owner.request_identity == owner.request_identity && p.owner.generation == owner.generation &&
      p.owner.private_slot_id == owner.private_slot_id &&
      p.owner.resident_warp_id == owner.resident_warp_id && p.owner.lane_id == owner.lane_id;
}
}
bool store_final_result(state_v0 *state, const private_frontier::owner_binding_v0 &owner,
    uint32_t seq, const private_state_139::image_v1 *image,
    const uint8_t (*fragments)[32], uint8_t count, uint8_t *slot) {
  if (!state || !state->initialized || !slot || count > kMaxFinalFragments || (count && !fragments)) return false;
  for (unsigned i = 0; i < state->config.post_capacity; ++i) {
    auto &p = state->posts[i];
    if (!final_owner_matches(p, owner, seq)) continue;
    if (p.forwarded || p.private_result_valid || p.memory_pending_mask) return false;
    if (image) { p.private_result = *image; p.private_result_valid = 1; ++state->total_private_stored; }
    for (unsigned j = 0; j < count; ++j) std::memcpy(p.memory_result[j], fragments[j], 32);
    p.memory_pending_mask = (uint32_t{1} << count) - 1;
    state->total_memory_stored += count;
    *slot = i;
    return true;
  }
  return false;
}
const private_state_139::image_v1 *private_result(const state_v0 &state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq) {
  if (!state.initialized || slot >= state.config.post_capacity) return NULL;
  const auto &p = state.posts[slot];
  if (!p.forwarded || !p.private_result_valid || !final_owner_matches(p, owner, seq)) return NULL;
  return &p.private_result;
}
bool capture_private_result(state_v0 *state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq) {
  if (!state || !private_result(*state, slot, owner, seq)) return false;
  state->posts[slot].private_result = private_state_139::image_v1();
  state->posts[slot].private_result_valid = 0;
  ++state->total_private_captured;
  return true;
}
const uint8_t *memory_result(const state_v0 &state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq, uint8_t fragment) {
  if (!state.initialized || slot >= state.config.post_capacity || fragment >= kMaxFinalFragments) return NULL;
  const auto &p = state.posts[slot];
  if (!p.forwarded || !(p.memory_pending_mask & (uint32_t{1} << fragment)) || !final_owner_matches(p, owner, seq)) return NULL;
  return p.memory_result[fragment];
}
bool capture_memory_result(state_v0 *state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq, uint8_t fragment) {
  if (!state || !memory_result(*state, slot, owner, seq, fragment)) return false;
  auto &p = state->posts[slot];
  std::memset(p.memory_result[fragment], 0, 32);
  p.memory_pending_mask &= ~(uint32_t{1} << fragment);
  ++state->total_memory_captured;
  return true;
}

config_v0 candidate_profile_config() {
  config_v0 config = {};
  config.primitive_unit_count = 4;
  config.primitive_first_batch_latency = 4;
  config.primitive_batch_width = 2;
  config.primitive_batch_interval = 1;
  config.primitive_issue_width = 4;
  config.primitive_initiation_interval = 0;
  config.pipeline_capacity = 0;
  config.elastic_pipeline = 0;
  return config;
}

bool configure_full_pipeline(config_v0 *config,unsigned latency) {
  if(!config || !latency || latency>kMaxPrimitivePipelineEntries ||
     !config->custom_compute || config->physical_payload_kind!=typed_node::kQuadPayloadKind ||
     config->post_capacity!=1)return false;
  config->primitive_unit_count=1;config->primitive_issue_width=1;
  config->primitive_first_batch_latency=static_cast<uint8_t>(latency);
  config->primitive_batch_width=1;config->primitive_batch_interval=1;
  config->primitive_initiation_interval=1;config->elastic_pipeline=1;
  config->pipeline_capacity=static_cast<uint8_t>(latency);config->full_pipeline=1;
  return valid_config(*config);
}

status_kind initialize(state_v0 *state, const config_v0 &config) {
  if (state == NULL) return kStatusInvalidArgument;
  if (!valid_config(config)) return kStatusInvalidConfiguration;
  *state = state_v0();
  state->config = config;
  state->backend_events_enabled = config.post_capacity && backend_v1::events::mode()!=rtcore::replay_events::off;
  state->replay_events_enabled = !rtcore::simulator_profile::backend_requires_cycle_service() && rtcore::replay_events::mode() !=
      rtcore::replay_events::off &&
      storage_path_gate::context480_private139_bringup_active() && config.elastic_pipeline != 0 && !config.post_capacity;
  state->next_issue_age = 1;
  state->initialized = 1;
  return kStatusOk;
}

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t service_cycle,
    const result_sink_v0 *result_sink, cycle_result_v0 *result,
    bool test_issue_refused) {
  if (state == NULL || target_state == NULL || timing_state == NULL ||
      result == NULL || state->initialized != 1 ||
      target_state->initialized != 1 || !timing_state->initialized) {
    return kStatusInvalidArgument;
  }
  *result = cycle_result_v0();
  if (state->last_service_cycle_valid != 0 &&
      service_cycle <= state->last_service_cycle) {
    return kStatusCycleRegression;
  }

  // A reserved Private139 input does not require Primitive work until the
  // corresponding target slot becomes ready.  Preserve cycle accounting,
  // but avoid the capture, issue, and final occupancy scans when the selected
  // pipeline organization is empty and no Primitive packet is ready.
  bool active_entry = state->replay_pipeline.live;
  if (!state->replay_events_enabled || rtcore::replay_events::mode() == rtcore::replay_events::shadow) {
    active_entry = active_post_count(*state) != 0;
  if (state->config.elastic_pipeline != 0) {
    for (unsigned index = 0; index < state->config.pipeline_capacity;
         ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      if (state->pipeline[index].valid != 0) {
        active_entry = true;
        break;
      }
    }
  } else {
    for (unsigned index = 0;
         index < state->config.primitive_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      if (state->units[index].phase != kUnitIdle) {
        active_entry = true;
        break;
      }
    }
  }
    if (state->replay_events_enabled && active_entry != bool(state->replay_pipeline.live))
      rtcore::replay_events::fail("calendar_residency_shadow");
  }
  if (!active_entry) {
    fetch_target::operation_packet_v0 ready = {};
    if (peek_selected_input(*state, *target_state, &ready) ==
        fetch_target::kStatusNoReadyOperation) {
      state->last_service_cycle = service_cycle;
      state->last_service_cycle_valid = 1;
      ++state->total_service_cycles;
      return kStatusOk;
    }
  }

  state->last_service_cycle = service_cycle;
  state->last_service_cycle_valid = 1;
  status_kind status = release_posts(state, service_cycle, result_sink);
  if (status != kStatusOk) return status;
  status = handoff_compute_outputs(state, service_cycle, result);
  if (status != kStatusOk) return status;
  status = state->config.elastic_pipeline != 0
                           ? capture_matured_pipeline(
                                 state, timing_state, service_cycle,
                                 result_sink, result)
                           : capture_matured(
                                 state, timing_state, service_cycle,
                                 result_sink, result);
  if (status != kStatusOk) return status;
  status = test_issue_refused ? kStatusOk : state->config.elastic_pipeline != 0
               ? issue_pipeline_operations(
                     state, target_state, *timing_state, service_cycle,
                     result, result_sink)
               : issue_operations(
                     state, target_state, *timing_state, service_cycle,
                     result);
  if (status != kStatusOk) return status;
  result->active_unit_count = active_unit_count(*state);
  result->executing_unit_count = executing_unit_count(*state);
  result->output_pending_count = output_pending_count(*state);
  result->ready_primitive_entries = 0;
  if (!state->config.physical_payload_kind) {
    result->ready_primitive_entries = fetch_target::ready_slot_count(
        *target_state, fetch_target::kTargetPrimitive);
  } else {
    for (unsigned i = 0; i < target_state->config.primitive_capacity; ++i) {
      const auto &m = target_state->primitive_slots[i].metadata;
      result->ready_primitive_entries += m.state == fetch_target::kSlotReady &&
          m.target_reference.payload_kind == state->config.physical_payload_kind;
    }
  }
  ++state->total_service_cycles;
  state->total_issued += result->issued_count;
  state->total_stall_unit_unavailable +=
      (result->stall_mask & kStallUnitUnavailable) != 0;
  state->total_stall_pipeline_full +=
      (result->stall_mask & kStallPipelineFull) != 0;
  state->total_stall_result_sink_backpressure +=
      (result->stall_mask & kStallResultSinkBackpressure) != 0;
  state->total_issue_width_limited +=
      result->issued_count == state->config.primitive_issue_width &&
      result->ready_primitive_entries != 0 &&
      (result->stall_mask &
       (kStallUnitUnavailable | kStallPipelineFull)) == 0;
  if (result->active_unit_count > state->max_active_unit_count) {
    state->max_active_unit_count = result->active_unit_count;
  }
  if (result->executing_unit_count >
      state->max_executing_unit_count) {
    state->max_executing_unit_count = result->executing_unit_count;
  }
  if (result->output_pending_count > state->max_output_pending_count) {
    state->max_output_pending_count = result->output_pending_count;
  }
  if (result->ready_primitive_entries >
      state->max_ready_primitive_entries) {
    state->max_ready_primitive_entries =
        result->ready_primitive_entries;
  }
  return kStatusOk;
}

uint8_t active_unit_count(const state_v0 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_pipeline.live);

  if (state.config.elastic_pipeline != 0) {
    uint8_t count = 0;
    for (unsigned index = 0; index < state.config.pipeline_capacity;
         ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      count += state.pipeline[index].valid != 0;
    }
    return count;
  }
  return static_cast<uint8_t>(
      executing_unit_count(state) + output_pending_count(state));
}

uint8_t executing_unit_count(const state_v0 &state) {
  if (state.config.full_pipeline)
    return active_unit_count(state) - output_pending_count(state);
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_pipeline.live & ~state.replay_pipeline.advance(state.last_service_cycle));

  uint8_t count = 0;
  if (state.initialized != 1) return count;
  if (state.config.elastic_pipeline != 0) {
    for (unsigned index = 0; index < state.config.pipeline_capacity;
         ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      count += state.pipeline[index].valid != 0 &&
               state.pipeline[index].result_ready_cycle >
                   state.last_service_cycle;
    }
    return count;
  }
  for (unsigned index = 0;
       index < state.config.primitive_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    count += state.units[index].phase == kUnitExecutingLeaf;
  }
  return count;
}

uint8_t output_pending_count(const state_v0 &state) {
  if (state.config.full_pipeline) {
    const unsigned head = oldest_pipeline_owner(state);
    return head < state.config.pipeline_capacity &&
           head_ready_cycle(state, head) <= state.last_service_cycle;
  }
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_pipeline.advance(state.last_service_cycle));

  uint8_t count = 0;
  if (state.initialized != 1) return count;
  if (state.config.elastic_pipeline != 0) {
    for (unsigned index = 0; index < state.config.pipeline_capacity;
         ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      count += state.pipeline[index].valid != 0 &&
               state.pipeline[index].result_ready_cycle <=
                   state.last_service_cycle;
    }
    return count;
  }
  for (unsigned index = 0;
       index < state.config.primitive_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    count += state.units[index].phase == kUnitOutputPending;
  }
  return count;
}

bool reserve_private139_input(state_v0 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint8_t *unit_id, uint64_t eligibility_cycle) {
  if (state == NULL || unit_id == NULL || state->initialized != 1 ||
      reservation_id == 0 || operation_seq == 0 ||
      (due_cycle == 0 && eligibility_cycle == UINT64_MAX))
    return false;
  if (eligibility_cycle == UINT64_MAX) eligibility_cycle = due_cycle;
  if (due_cycle != 0 && eligibility_cycle > due_cycle) return false;
  for (unsigned index = 0; index < state->config.primitive_unit_count;
       ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const private139_input_reservation_v0 &existing =
        state->private139_input_reservations[index];
    if (existing.valid != 0 && existing.reservation_id == reservation_id &&
        existing.operation_seq == operation_seq)
      return false;
  }
  const int pipeline = state->config.elastic_pipeline != 0
      ? find_free_pipeline(*state, eligibility_cycle) : -1;
  if (state->config.elastic_pipeline != 0 && pipeline < 0) return false;
  int selected = -1;
  for (unsigned index = 0; index < state->config.primitive_unit_count;
       ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state->private139_input_reservations[index].valid != 0) continue;
    if ((state->config.elastic_pipeline != 0 &&
         state->units[index].next_issue_cycle <= eligibility_cycle) ||
        (state->config.elastic_pipeline == 0 &&
         state->units[index].phase == kUnitIdle)) {
      selected = static_cast<int>(index);
      break;
    }
  }
  if (selected < 0) return false;
  private139_input_reservation_v0 reservation = {};
  reservation.reservation_id = reservation_id;
  reservation.operation_seq = operation_seq;
  reservation.due_cycle = due_cycle;
  reservation.pipeline_index = state->config.elastic_pipeline != 0
      ? static_cast<uint8_t>(pipeline) : 0xffu;
  reservation.valid = 1;
  state->private139_input_reservations[selected] = reservation;
  if (state->config.elastic_pipeline != 0)
    state->private139_pipeline_reserved[pipeline] = 1;
  *unit_id = static_cast<uint8_t>(selected);
  if (state->replay_events_enabled || state->backend_events_enabled) ++state->replay_revision;
  return true;
}

bool commit_private139_input(state_v0 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t unit_id) {
  if (!state || state->initialized != 1 || !due_cycle ||
      unit_id >= state->config.primitive_unit_count) return false;
  auto &reservation = state->private139_input_reservations[unit_id];
  if (reservation.valid != 1 || reservation.due_cycle != 0 ||
      reservation.reservation_id != reservation_id ||
      reservation.operation_seq != operation_seq ||
      reservation.pipeline_index >= state->config.pipeline_capacity ||
      state->private139_pipeline_reserved[reservation.pipeline_index] != 1 ||
      state->pipeline[reservation.pipeline_index].valid != 0 ||
      state->units[unit_id].next_issue_cycle > due_cycle) return false;
  reservation.due_cycle = due_cycle;
  return true;
}

bool cancel_private139_input(state_v0 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t unit_id) {
  if (state == NULL || state->initialized != 1 ||
      unit_id >= state->config.primitive_unit_count)
    return false;
  const private139_input_reservation_v0 reservation =
      state->private139_input_reservations[unit_id];
  if (reservation.valid != 1 ||
      reservation.reservation_id != reservation_id ||
      reservation.operation_seq != operation_seq ||
      reservation.due_cycle != due_cycle)
    return false;
  if (state->config.elastic_pipeline != 0) {
    if (reservation.pipeline_index >= state->config.pipeline_capacity ||
        state->private139_pipeline_reserved[reservation.pipeline_index] != 1)
      return false;
    state->private139_pipeline_reserved[reservation.pipeline_index] = 0;
  } else if (reservation.pipeline_index != 0xffu) {
    return false;
  }
  state->private139_input_reservations[unit_id] =
      private139_input_reservation_v0();
  if (state->replay_events_enabled || state->backend_events_enabled) ++state->replay_revision;
  return true;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk:
      return "ok";
    case kStatusInvalidArgument:
      return "invalid_argument";
    case kStatusInvalidConfiguration:
      return "invalid_configuration";
    case kStatusCycleRegression:
      return "cycle_regression";
    case kStatusCounterExhausted:
      return "counter_exhausted";
    case kStatusInvalidOperationPacket:
      return "invalid_operation_packet";
    case kStatusOwnerMismatch:
      return "owner_mismatch";
    case kStatusOperatorFailed:
      return "operator_failed";
    case kStatusTimingControlRejected:
      return "timing_control_rejected";
    case kStatusQueueInvariant:
      return "queue_invariant";
    case kStatusResultSinkRejected:
      return "result_sink_rejected";
  }
  return "unknown";
}

}  // namespace primitive_timing
}  // namespace v05
}  // namespace rtcore
