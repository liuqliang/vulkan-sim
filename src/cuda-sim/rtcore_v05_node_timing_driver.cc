#include "rtcore_simulator_profile.h"
#include "rtcore_replay_activity.h"
#include "rtcore_v05_node_timing_driver.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <limits>

#include "rtcore_v05_stall_attribution.h"
#include "rtcore_v05_private139_arb_trace.h"
#include "rtcore_v05_storage_path_gate.h"
#include "rtcore_v05_typed_diagnostic_collector.h"

namespace rtcore {
namespace v05 {
namespace node_timing {
namespace {

// V: the two legacy C++ views alias one candidate physical position. Only
// one is live, and Private preissue reserves that same index rather than a
// second result resource. These software struct sizes are not a bit-cost model.
bool shared_positions_consistent(const state_v0 &state) {
  if (!state.config.shared_backend_schedule) return true;
  for (unsigned i = 0; i < 3; ++i) {
    const unsigned owners = (state.node_pipeline[i].valid != 0) +
        (state.result_commits[i].valid != 0) + (state.private139_pipeline_reserved[i] != 0);
    if (owners > 1 || (owners == 1) != state.shared_schedule.live(i)) return false;
    if (state.result_commits[i].valid && state.shared_schedule.at(i).state !=
        backend_v1::node_schedule::result_held) return false;
    if (state.private139_pipeline_reserved[i] && state.shared_schedule.at(i).state !=
        backend_v1::node_schedule::waiting_raw) return false;
  }
  return true;
}

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  if (bytes == NULL) return false;
  for (size_t index = 0; index < count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (bytes[index] != 0) return false;
  }
  return true;
}

uint32_t fp32_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

bool config_valid(const config_v0 &config) {
  if (config.custom_compute > 1 || (config.custom_compute && !config.shared_backend_schedule)) return false;
  if (config.shared_backend_schedule > 1 || config.retain_final_payload > 1 ||
      (config.retain_final_payload && !config.shared_backend_schedule)) return false;
  if (config.shared_backend_schedule &&
      (config.node_unit_count != 1 || config.node_issue_width != 1 ||
       config.node_latency != 41 || config.node_initiation_interval != 18 ||
       config.pipeline_capacity != 3 || config.result_commit_capacity != 3 ||
       config.operation_credit_capacity != 3 || config.return_restore_latency != 1))
    return false;
  return config.node_unit_count != 0 &&
         config.node_unit_count <= kMaxNodeUnits &&
         config.node_latency != 0 &&
         config.node_initiation_interval != 0 &&
         config.node_issue_width != 0 &&
         config.node_issue_width <= config.node_unit_count &&
         config.result_commit_capacity != 0 &&
         config.result_commit_capacity <= kMaxResultCommitEntries &&
         config.result_commit_width != 0 &&
         config.result_commit_width <= config.result_commit_capacity &&
         config.pipeline_capacity != 0 &&
         config.pipeline_capacity <= kMaxNodePipelineEntries &&
         config.operation_credit_capacity <= kMaxNodePipelineEntries &&
         config.reserved_zero == 0;
}

result_identity_envelope_v0 make_result_identity(
    const fetch_target::operation_packet_v0 &packet) {
  result_identity_envelope_v0 identity = {};
  identity.owner = packet.owner;
  identity.reservation_id = packet.reservation_id;
  identity.target_operation_seq = packet.target_operation_seq;
  identity.slot_generation = packet.slot_generation;
  identity.private_storage_profile =
      packet.private_storage_profile;
  return identity;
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
  request_binding->packed_request_key =
      private_owner.request_identity;
  request_binding->owner_hw_sid = private_owner.owner_hw_sid;
  request_binding->request_control_slot =
      fields.request_control_slot;
  request_binding->request_generation =
      fields.request_generation;
  request_binding->private_slot_id =
      static_cast<uint16_t>(private_owner.private_slot_id);
  request_binding->resident_warp_slot =
      fields.resident_warp_slot;
  request_binding->lane_id = private_owner.lane_id;
  return true;
}

bool live_target_matches(
    const timing_driver::state_v0 &timing_state,
    const result_identity_envelope_v0 &identity,
    request_owner::lane_binding_v0 *request_binding) {
  if (!make_request_owner(identity.owner, request_binding)) {
    return false;
  }
  const timing_driver::lane_control_state_v0 *control =
      timing_driver::find_live_lane_control(
          timing_state, *request_binding);
  return control != NULL &&
         control->live_target_operation_seq ==
             identity.target_operation_seq &&
         control->live_commit_producer_operation_seq == 0 &&
         control->live_commit_epoch == 0 &&
         control->pending_recovery_operation_seq == 0 &&
         control->live_memory_transaction_count == 0 &&
         control->live_commit_memory_transaction_count == 0;
}

bool root_waits_for_outstanding_memory(
    const timing_driver::state_v0 &timing_state,
    const fetch_target::operation_packet_v0 &packet,
    const result_identity_envelope_v0 &identity) {
  if (!storage_path_gate::context480_private139_bringup_active()) return false;
  if (packet.target_reference.source_kind !=
      fetch_target::kTargetReferenceRootCompatibilityProxy) return false;
  request_owner::lane_binding_v0 binding = {};
  if (!make_request_owner(identity.owner, &binding)) return false;
  const timing_driver::lane_control_state_v0 *control =
      timing_driver::find_live_lane_control(timing_state, binding);
  return control != NULL &&
         control->live_target_operation_seq ==
             identity.target_operation_seq &&
         control->live_commit_producer_operation_seq == 0 &&
         control->live_commit_epoch == 0 &&
         control->pending_recovery_operation_seq == 0 &&
         control->live_memory_transaction_count != 0 &&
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
  record.unit = stall_attribution::kUnitNode;
  record.stage = stage;
  record.outcome = outcome;
  record.action = action;
  record.reason = reason;
  stall_attribution::emit_attempt(record);
}

void emit_ready_issue_stall(
    const fetch_target::engine_state_v0 &target_state,
    uint64_t service_cycle, uint16_t arbitration_slot,
    stall_attribution::reason_kind reason) {
  if (!stall_attribution::enabled()) return;
  fetch_target::operation_packet_v0 packet = {};
  if (fetch_target::peek_ready_operation(
          target_state, fetch_target::kTargetNode, &packet) !=
      fetch_target::kStatusOk) {
    return;
  }
  emit_attempt(
      packet.owner, packet.target_operation_seq, service_cycle,
      arbitration_slot, stall_attribution::kStageIssue,
      stall_attribution::kOutcomeStall, stall_attribution::kActionNone,
      reason);
}

int find_free_pipeline(const state_v0 &state, uint64_t cycle) {
  if (state.config.shared_backend_schedule) return state.shared_schedule.available(cycle);
  if (state.config.operation_credit_capacity &&
      occupied_operation_credits(state) >= state.config.operation_credit_capacity)
    return -1;
  for (unsigned index = 0; index < state.config.pipeline_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state.node_pipeline[index].valid == 0 &&
        state.private139_pipeline_reserved[index] == 0) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int find_free_result(const state_v0 &state) {
  for (unsigned index = 0; index < state.config.result_commit_capacity;
       ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state.result_commits[index].valid == 0 &&
        state.private139_result_reserved[index] == 0) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int find_available_unit(const state_v0 &state, uint64_t service_cycle,
                        uint16_t issued_unit_mask) {
  for (unsigned index = 0; index < state.config.node_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const uint16_t unit_bit = static_cast<uint16_t>(1u << index);
    if ((issued_unit_mask & unit_bit) == 0 &&
        state.private139_input_reservations[index].valid == 0 &&
        state.node_units[index].next_issue_cycle <= service_cycle) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int find_oldest_matured_pipeline(const state_v0 &state,
                                 uint64_t service_cycle) {
  int selected = -1;
  uint64_t selected_age = std::numeric_limits<uint64_t>::max();
  uint64_t replay_mask = rtcore::replay_events::selected_mask(
      state.replay_events_enabled, state.replay_pipeline.advance(service_cycle), state.config.pipeline_capacity,
      [&](unsigned i) { return state.node_pipeline[i].valid != 0 && state.node_pipeline[i].result_ready_cycle <= service_cycle; });
  while (replay_mask) {
    const unsigned index = rtcore::replay_events::take_first(replay_mask);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const node_pipeline_entry_v0 &entry = state.node_pipeline[index];
    if (entry.valid == 0 || (state.config.shared_backend_schedule
        ? state.shared_schedule.at(index).state != backend_v1::node_schedule::result_held
        : entry.result_ready_cycle > service_cycle)) {
      continue;
    }
    if (entry.issue_age < selected_age) {
      selected = static_cast<int>(index);
      selected_age = entry.issue_age;
    }
  }
  return selected;
}

int find_oldest_result(const state_v0 &state) {
  int selected = -1;
  uint64_t selected_age = std::numeric_limits<uint64_t>::max();
  uint64_t replay_mask = rtcore::replay_events::selected_mask(
      state.replay_events_enabled, state.replay_results.live, state.config.result_commit_capacity,
      [&](unsigned i) { return state.result_commits[i].valid != 0; });
  while (replay_mask) {
    const unsigned index = rtcore::replay_events::take_first(replay_mask);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const result_commit_entry_v0 &entry = state.result_commits[index];
    if (entry.valid != 0 && entry.issue_age < selected_age) {
      selected = static_cast<int>(index);
      selected_age = entry.issue_age;
    }
  }
  return selected;
}

struct prepared_commit_candidate_v0 {
  request_owner::lane_binding_v0 request_binding;
  committed_route_receipt_v0 receipt;
  uint64_t issue_age;
  uint8_t result_index;
  uint8_t deferred_wait;
};

bool commit_candidate_is_older(
    const prepared_commit_candidate_v0 &left,
    const prepared_commit_candidate_v0 &right) {
  return left.issue_age < right.issue_age ||
         (left.issue_age == right.issue_age &&
          left.result_index < right.result_index);
}

status_kind prepare_commit_receipt(
    const result_commit_entry_v0 &entry,
    const timing_driver::state_v0 &timing_state, uint64_t service_cycle,
    prepared_commit_candidate_v0 &candidate) {
    timing_driver::state_v0 validation_timing = timing_state;
    if (timing_driver::complete_result_commit(
            &validation_timing, candidate.request_binding,
            entry.result_identity.target_operation_seq,
            entry.commit_epoch) != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }

    candidate.receipt.result_identity = entry.result_identity;
    if (result_semantic::materialize_node_result(
            entry.semantic_plan, &candidate.receipt.typed_result) !=
        result_semantic::kStatusOk) {
      return kStatusSemanticApplyFailed;
    }
    candidate.receipt.semantic_plan = entry.semantic_plan;
    candidate.receipt.ray_policy = entry.ray_policy;
    candidate.receipt.current_target_reference =
        entry.current_target_reference;
    candidate.receipt.current_decode_context =
        entry.current_decode_context;
    candidate.receipt.pending_parent_resume =
        entry.pending_parent_resume;
    candidate.receipt.pending_parent_resume_valid =
        entry.pending_parent_resume_valid;
    candidate.receipt.issue_cycle = entry.issue_cycle;
    candidate.receipt.result_ready_cycle = entry.result_ready_cycle;
    candidate.receipt.capture_cycle = entry.capture_cycle;
    candidate.receipt.commit_cycle = service_cycle;
    candidate.receipt.commit_epoch = entry.commit_epoch;
    candidate.receipt.current_traversal_bound_bits =
        entry.current_traversal_bound_bits;
    candidate.receipt.valid = 1;
    candidate.receipt.operator_invocation_count =
        entry.operator_invocation_count;
    return kStatusOk;
}

status_kind prepare_commit_candidates(
    const state_v0 &state,
    const timing_driver::state_v0 &timing_state,
    uint64_t service_cycle,
    prepared_commit_candidate_v0
        candidates[kMaxResultCommitEntries],
    uint8_t *candidate_count,
    const private139_result_order::order_v0 *result_order,
    const route_sink_v0 *route_sink) {
  if (candidates == NULL || candidate_count == NULL) {
    return kStatusInvalidArgument;
  }
  *candidate_count = 0;
  bool request_control_seen[request_owner::kRequestControlCapacity] = {};
  uint64_t replay_mask = rtcore::replay_events::selected_mask(
      state.replay_events_enabled, state.replay_results.advance(service_cycle), state.config.result_commit_capacity,
      [&](unsigned i) { return state.result_commits[i].valid != 0 && state.result_commits[i].capture_cycle + state.config.return_restore_latency <= service_cycle; });
  while (replay_mask) {
    const unsigned index = rtcore::replay_events::take_first(replay_mask);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const result_commit_entry_v0 &entry = state.result_commits[index];
    rtcore::replay_activity::visit(entry.valid != 0, entry.valid != 0 && service_cycle >=
        entry.capture_cycle + state.config.return_restore_latency);
    if (entry.valid == 0 || (state.config.retain_final_payload && state.final_payloads[index].forwarded) || service_cycle <
        entry.capture_cycle + state.config.return_restore_latency) continue;

    prepared_commit_candidate_v0 candidate = {};
    if (!make_request_owner(entry.result_identity.owner,
                            &candidate.request_binding)) {
      return kStatusOwnerMismatch;
    }
    const uint16_t request_control_slot =
        candidate.request_binding.request_control_slot;
    if (request_control_seen[request_control_slot]) {
      // A RequestControl owns at most one in-flight operation.  Refuse a
      // malformed duplicate before any result in this cycle can commit; this
      // also makes it impossible for a younger operation to bypass its older
      // operation on the same RequestControl.
      return kStatusQueueInvariant;
    }
    request_control_seen[request_control_slot] = true;

    candidate.issue_age = entry.issue_age;
    candidate.result_index = static_cast<uint8_t>(index);
    candidate.deferred_wait = state.replay_events_enabled &&
        rtcore::replay_events::mode() == rtcore::replay_events::on &&
        route_sink != NULL && route_sink->known_wait != NULL &&
        route_sink->known_wait(entry.result_identity.owner,
            entry.result_identity.target_operation_seq, service_cycle, false);
    if (!candidate.deferred_wait) {
      const status_kind status = prepare_commit_receipt(entry, timing_state,
                                                       service_cycle, candidate);
      if (status != kStatusOk) return status;
    }
    candidates[(*candidate_count)++] = candidate;
  }
  if (result_order == NULL ||
      result_order->policy == private139_result_order::kInherit) {
    std::sort(candidates, candidates + *candidate_count,
              commit_candidate_is_older);
  } else {
    std::sort(candidates, candidates + *candidate_count,
              [result_order](const prepared_commit_candidate_v0 &left,
                             const prepared_commit_candidate_v0 &right) {
                return private139_result_order::precedes(
                    result_order, left.request_binding.request_control_slot,
                    left.issue_age,
                    right.request_binding.request_control_slot,
                    right.issue_age);
              });
  }
  return kStatusOk;
}

status_kind commit_results(
    state_v0 *state, timing_driver::state_v0 *timing_state,
    uint64_t service_cycle, bool result_commit_accepts,
    const route_sink_v0 *route_sink,
    cycle_result_v0 *result) {
  if (!result_commit_accepts) {
    if (active_result_count(*state) != 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultCommitNotAccepted);
      const int result_index = find_oldest_result(*state);
      if (result_index >= 0) {
        const result_commit_entry_v0 &entry =
            state->result_commits[result_index];
        emit_attempt(
            entry.result_identity.owner,
            entry.result_identity.target_operation_seq, service_cycle, 0,
            stall_attribution::kStageCommit,
            stall_attribution::kOutcomeStall,
            stall_attribution::kActionNone,
            stall_attribution::kReasonResultSinkCapacity);
      }
    }
    return kStatusOk;
  }
  // Freeze and validate the ready set before the first sink arbitration can
  // mutate shared downstream state.  Every frozen result is attempted at most
  // once below.  A blocked old result therefore remains oldest next cycle,
  // while independent younger results can use otherwise idle sink credits.
  prepared_commit_candidate_v0 candidates[kMaxResultCommitEntries] = {};
  uint8_t candidate_count = 0;
  const status_kind prepare_status = prepare_commit_candidates(
      *state, *timing_state, service_cycle, candidates,
      &candidate_count,
      route_sink == NULL ? NULL : route_sink->result_order, route_sink);
  if (prepare_status != kStatusOk) return prepare_status;
  private139_arb_trace::candidate_snapshot
      pmu_candidates[kMaxResultCommitEntries] = {};
  if (route_sink != NULL && route_sink->result_order != NULL &&
      private139_arb_trace::enabled()) {
    for (uint8_t index = 0; index < candidate_count; ++index)
      pmu_candidates[index] = private139_arb_trace::capture(
          route_sink->result_order->trace_controls,
          candidates[index].request_binding.request_control_slot);
  }

  unsigned committed = 0;
  private139_arb_trace::candidate_snapshot last_grant = {};
  bool pmu_attempted[kMaxResultCommitEntries] = {};
  for (uint8_t candidate_index = 0;
       candidate_index < candidate_count &&
       committed < state->config.result_commit_width;
       ++candidate_index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    pmu_attempted[candidate_index] = true;
    prepared_commit_candidate_v0 &candidate =
        candidates[candidate_index];
    result_commit_entry_v0 &entry =
        state->result_commits[candidate.result_index];
    if (entry.valid == 0 || entry.issue_age != candidate.issue_age) {
      return kStatusQueueInvariant;
    }
    const bool waiting = state->replay_events_enabled &&
        rtcore::replay_events::mode() == rtcore::replay_events::on &&
        route_sink != NULL && route_sink->known_wait != NULL &&
        route_sink->known_wait(entry.result_identity.owner,
            entry.result_identity.target_operation_seq, service_cycle, true);
    if (waiting) {
        rtcore::replay_activity::add(rtcore::replay_activity::sink_wait);
        result->stall_mask = static_cast<uint8_t>(
            result->stall_mask | kStallRouteSinkBackpressure);
        emit_attempt(
            entry.result_identity.owner,
            entry.result_identity.target_operation_seq, service_cycle,
            static_cast<uint16_t>(candidate_index),
            stall_attribution::kStageCommit,
            stall_attribution::kOutcomeStall,
            stall_attribution::kActionNone,
            stall_attribution::kReasonResultSinkCapacity);
        continue;
      }
    // A preceding winner can release the subscribed resource in this phase.
    // Recheck before using a deferred receipt; never delay that wake a cycle.
    if (candidate.deferred_wait) {
      const status_kind status = prepare_commit_receipt(entry, *timing_state,
                                                       service_cycle, candidate);
      if (status != kStatusOk) return status;
    }
    timing_driver::state_v0 staged_timing = *timing_state;
    const timing_driver::status_kind timing_status =
        timing_driver::complete_result_commit(
            &staged_timing, candidate.request_binding,
            entry.result_identity.target_operation_seq,
            entry.commit_epoch);
    if (timing_status != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }
    committed_route_receipt_v0 receipt = candidate.receipt;
    if (route_sink != NULL) {
      const route_sink_result_kind sink_result =
          route_sink->accept(&receipt, &staged_timing,
                             route_sink->context);
      if (sink_result == kRouteSinkBackpressure) {
        rtcore::replay_activity::add(rtcore::replay_activity::sink_wait);
        result->stall_mask = static_cast<uint8_t>(
            result->stall_mask | kStallRouteSinkBackpressure);
        emit_attempt(
            entry.result_identity.owner,
            entry.result_identity.target_operation_seq, service_cycle,
            static_cast<uint16_t>(candidate_index),
            stall_attribution::kStageCommit,
            stall_attribution::kOutcomeStall,
            stall_attribution::kActionNone,
            stall_attribution::kReasonResultSinkCapacity);
        continue;
      }
      if (sink_result != kRouteSinkAccepted) {
        return kStatusRouteSinkRejected;
      }
    }
    *timing_state = staged_timing;
    private139_result_order::note_grant(
        route_sink == NULL ? NULL : route_sink->result_order,
        candidate.request_binding.request_control_slot);
    last_grant = pmu_candidates[candidate_index];
    if (route_sink != NULL && route_sink->result_order != NULL)
      private139_arb_trace::grant(
          "D", route_sink->result_order->trace_owner_hw_sid,
          service_cycle, 0, last_grant);
    result->committed_routes[result->committed_route_count++] =
        receipt;
    rtcore::replay_activity::add(rtcore::replay_activity::committed);
    emit_attempt(
        entry.result_identity.owner,
        entry.result_identity.target_operation_seq, service_cycle,
        static_cast<uint16_t>(candidate_index),
        stall_attribution::kStageCommit,
        stall_attribution::kOutcomeProgress,
        stall_attribution::kActionCommit,
        stall_attribution::kReasonNone);
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_results.erase(candidate.result_index); }
    if (state->config.retain_final_payload) {
      auto &payload = state->final_payloads[candidate.result_index];
      if (!payload.prepared || payload.forwarded) return kStatusQueueInvariant;
      payload.forwarded = 1;
      payload.forwarded_cycle = service_cycle;
      const auto identity = entry.result_identity;
      entry = result_commit_entry_v0();
      entry.result_identity = identity;
      entry.valid = 1; // Binding only; typed/semantic values have been consumed.
    } else {
      if (state->config.shared_backend_schedule &&
          state->shared_schedule.capture_complete(candidate.result_index, service_cycle) !=
              backend_v1::protocol_status::ok) return kStatusQueueInvariant;
      if (state->config.shared_backend_schedule)
        std::printf("GPGPU-Sim NODE_BACKEND_RELEASE owner_hw_sid=%u request_identity=%u operation_seq=%u slot=%u cycle=%llu downstream=legacy_complete_adapter\n",
            entry.result_identity.owner.owner_hw_sid, entry.result_identity.owner.request_identity,
            entry.result_identity.target_operation_seq, unsigned(candidate.result_index),
            (unsigned long long)service_cycle);
      entry = result_commit_entry_v0();
    }
    ++state->total_routes_committed;
    ++committed;
  }
  if (committed >= state->config.result_commit_width &&
      last_grant.valid == 1 &&
      route_sink != NULL && route_sink->result_order != NULL &&
      private139_arb_trace::enabled()) {
    for (uint8_t index = 0; index < candidate_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      const auto &loser = candidates[index];
      if (pmu_attempted[index] ||
          state->result_commits[loser.result_index].valid != 1) continue;
      private139_arb_trace::pair(
          "D", route_sink->result_order->trace_owner_hw_sid,
          service_cycle, 0, last_grant, pmu_candidates[index]);
    }
  }
  return kStatusOk;
}

status_kind capture_matured_results(
    state_v0 *state, timing_driver::state_v0 *timing_state,
    uint64_t service_cycle, cycle_result_v0 *result) {
  while (true) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const int pipeline_index =
        find_oldest_matured_pipeline(*state, service_cycle);
    if (pipeline_index < 0) return kStatusOk;
    node_pipeline_entry_v0 &pipeline =
        state->node_pipeline[pipeline_index];
    const int result_index = state->config.shared_backend_schedule
        ? pipeline_index
        : pipeline.private139_result_reserved != 0
        ? pipeline.private139_reserved_result_index
        : find_free_result(*state);
    if (result_index < 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultCommitFull);
      emit_attempt(
          pipeline.operation_packet.owner,
          pipeline.operation_packet.target_operation_seq, service_cycle,
          result->captured_result_count,
          stall_attribution::kStageCapture,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonResultCommitCapacity);
      return kStatusOk;
    }

    if (pipeline.private139_result_reserved != 0) {
      if (result_index < 0 ||
          result_index >= state->config.result_commit_capacity ||
          state->private139_result_reserved[result_index] != 1 ||
          state->result_commits[result_index].valid != 0)
        return kStatusQueueInvariant;
      state->private139_result_reserved[result_index] = 0;
    }
    if (state->config.shared_backend_schedule)
      pipeline.result_ready_cycle = state->shared_schedule.at(pipeline_index).result_cycle;
    if (!validate_result_identity(
            pipeline.result_identity, pipeline.operation_packet)) {
      return kStatusResultIdentityMismatch;
    }
    request_owner::lane_binding_v0 request_binding = {};
    if (!live_target_matches(
            *timing_state, pipeline.result_identity,
            &request_binding)) {
      return kStatusOwnerMismatch;
    }
    result_semantic::node_commit_plan_v0 semantic_plan = {};
    if (result_semantic::prepare_node_result(
            pipeline.operation_packet, pipeline.typed_result,
            &semantic_plan) != result_semantic::kStatusOk) {
      return kStatusSemanticApplyFailed;
    }
    typed_node::route_input_v0 typed_input = {};
    if (functional_driver::prepare_node_operator_input(
            pipeline.operation_packet, &typed_input) !=
            functional_driver::kStatusOk) {
      return kStatusInvalidOperationPacket;
    }
    uint32_t commit_epoch = 0;
    if (timing_driver::begin_result_commit(
            timing_state, request_binding,
            pipeline.result_identity.target_operation_seq,
            &commit_epoch) != timing_driver::kStatusOk) {
      return kStatusTimingControlRejected;
    }

    result_commit_entry_v0 &entry =
        state->result_commits[result_index];
    std::memset(&entry, 0, sizeof(entry));
    entry.result_identity = pipeline.result_identity;
    entry.semantic_plan = semantic_plan;
    entry.ray_policy = pipeline.operation_packet.ray_policy;
    entry.current_target_reference =
        pipeline.operation_packet.target_reference;
    entry.current_decode_context =
        pipeline.operation_packet.private_operands.decode_context;
    entry.pending_parent_resume =
        pipeline.operation_packet.pending_parent_resume;
    entry.pending_parent_resume_valid =
        pipeline.operation_packet.pending_parent_resume_valid;
    entry.issue_age = pipeline.issue_age;
    entry.issue_cycle = pipeline.issue_cycle;
    entry.result_ready_cycle = pipeline.result_ready_cycle;
    entry.capture_cycle = service_cycle;
    entry.commit_epoch = commit_epoch;
    entry.current_traversal_bound_bits = fp32_bits(
        pipeline.operation_packet.private_operands.committed_hit.valid != 0
            ? pipeline.operation_packet.private_operands.committed_hit.hit_t
            : pipeline.operation_packet.private_operands.mutable_ray.t_max);
    entry.operator_invocation_count =
        pipeline.operator_invocation_count;
    entry.valid = 1;
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_results.insert(result_index,
          entry.capture_cycle + state->config.return_restore_latency); }
    typed_diagnostic::record_v0 diagnostic = {};
    diagnostic.owner = pipeline.operation_packet.owner;
    diagnostic.operation_seq =
        pipeline.operation_packet.target_operation_seq;
    diagnostic.driver = typed_diagnostic::kDriverTiming;
    diagnostic.unit = typed_diagnostic::kUnitNode;
    diagnostic.operation_kind =
        pipeline.operation_packet.operation_kind;
    diagnostic.semantic_plan_kind =
        functional_driver::kSemanticPlanNode;
    diagnostic.route_kind = semantic_plan.route_kind;
    diagnostic.typed_input = &typed_input;
    diagnostic.typed_input_bytes = sizeof(typed_input);
    diagnostic.typed_result = &pipeline.typed_result;
    diagnostic.typed_result_bytes = sizeof(pipeline.typed_result);
    diagnostic.semantic_plan = &semantic_plan;
    diagnostic.semantic_plan_bytes = sizeof(semantic_plan);
    if (!typed_diagnostic::emit_record(diagnostic)) {
      return kStatusSemanticApplyFailed;
    }
    emit_attempt(
        pipeline.operation_packet.owner,
        pipeline.operation_packet.target_operation_seq, service_cycle,
        result->captured_result_count,
        stall_attribution::kStageCapture,
        stall_attribution::kOutcomeProgress,
        stall_attribution::kActionCapture,
        stall_attribution::kReasonNone);
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_pipeline.erase(pipeline_index); }
    std::memset(&pipeline, 0, sizeof(pipeline));
    ++result->captured_result_count;
    rtcore::replay_activity::add(rtcore::replay_activity::captured);
  }
}

status_kind issue_node_operations(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    const timing_driver::state_v0 &timing_state,
    uint64_t service_cycle, bool deferred_final_inputs, cycle_result_v0 *result) {
  uint16_t issued_unit_mask = 0;
  for (unsigned issued = 0; issued < state->config.node_issue_width;
       ++issued) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    fetch_target::operation_packet_v0 packet = {};
    const fetch_target::status_kind peek_status =
        fetch_target::peek_ready_operation(
            *target_state, fetch_target::kTargetNode, &packet);
    if (peek_status == fetch_target::kStatusNoReadyOperation) {
      return kStatusOk;
    }
    if (peek_status != fetch_target::kStatusOk ||
        !result_semantic::validate_node_operation_packet(packet)) {
      return kStatusInvalidOperationPacket;
    }
    int pipeline_index = -1;
    int unit_index = -1;
    uint8_t reserved_result_index = 0;
    if (packet.private139_input_reservation_valid != 0) {
      unit_index = packet.private139_reserved_unit_id;
      if (unit_index < 0 || unit_index >= state->config.node_unit_count ||
          packet.private139_operand_due_cycle != service_cycle) {
        return kStatusQueueInvariant;
      }
      const private139_input_reservation_v0 &input =
          state->private139_input_reservations[unit_index];
      if (input.valid != 1 || input.reservation_id != packet.reservation_id ||
          input.operation_seq != packet.target_operation_seq ||
          input.due_cycle != service_cycle ||
          input.pipeline_index >= state->config.pipeline_capacity ||
          input.result_index >= state->config.result_commit_capacity ||
          state->private139_pipeline_reserved[input.pipeline_index] != 1 ||
          state->private139_result_reserved[input.result_index] != 1 ||
          state->node_pipeline[input.pipeline_index].valid != 0 ||
          state->node_units[unit_index].next_issue_cycle > service_cycle)
        return kStatusQueueInvariant;
      pipeline_index = input.pipeline_index;
      reserved_result_index = input.result_index;
    } else {
      pipeline_index = find_free_pipeline(*state, service_cycle);
      unit_index = find_available_unit(
          *state, service_cycle, issued_unit_mask);
    }
    if (pipeline_index < 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallNodePipelineFull);
      emit_ready_issue_stall(
          *target_state, service_cycle, static_cast<uint16_t>(issued),
          stall_attribution::kReasonPipelineCapacity);
      return kStatusOk;
    }
    if (unit_index < 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallNodeUnitUnavailable);
      emit_ready_issue_stall(
          *target_state, service_cycle, static_cast<uint16_t>(issued),
          stall_attribution::kReasonUnitBusy);
      return kStatusOk;
    }
    const result_identity_envelope_v0 identity =
        make_result_identity(packet);
    request_owner::lane_binding_v0 request_binding = {};
    if (!live_target_matches(
            timing_state, identity, &request_binding)) {
      if (root_waits_for_outstanding_memory(
              timing_state, packet, identity)) {
        emit_ready_issue_stall(
            *target_state, service_cycle,
            static_cast<uint16_t>(issued),
            stall_attribution::kReasonInputProvider);
        return kStatusOk;
      }
      return kStatusOwnerMismatch;
    }

    fetch_target::operation_packet_v0 popped = {};
    if (fetch_target::pop_ready_operation(
            target_state, fetch_target::kTargetNode, true,
            &popped) != fetch_target::kStatusOk ||
        std::memcmp(&packet, &popped, sizeof(packet)) != 0) {
      return kStatusQueueInvariant;
    }
    typed_node::route_result_v0 typed_result = {};
    uint8_t invocation_count = 0;
    if (state->config.custom_compute) {
      invocation_count = 1; // Numeric completion supplies the result later.
    } else if (functional_driver::execute_node_operator_once(
            popped, &typed_result, &invocation_count) !=
            functional_driver::kStatusOk || invocation_count != 1) {
      return kStatusOperatorFailed;
    }

    node_pipeline_entry_v0 &pipeline =
        state->node_pipeline[pipeline_index];
    std::memset(&pipeline, 0, sizeof(pipeline));
    if (packet.private139_input_reservation_valid != 0) {
      pipeline.private139_result_reserved = 1;
      pipeline.private139_reserved_result_index = reserved_result_index;
      state->private139_pipeline_reserved[pipeline_index] = 0;
      state->private139_input_reservations[unit_index] =
          private139_input_reservation_v0();
    }
    if (state->config.shared_backend_schedule) {
      if (packet.private139_input_reservation_valid == 0 &&
          state->shared_schedule.reserve(service_cycle) != pipeline_index)
        return kStatusQueueInvariant;
      if (state->shared_schedule.accept_raw(pipeline_index, service_cycle) != backend_v1::protocol_status::ok ||
          (!deferred_final_inputs && state->shared_schedule.final_inputs(pipeline_index, service_cycle) != backend_v1::protocol_status::ok))
        return kStatusQueueInvariant;
    }
    if (state->config.shared_backend_schedule)
      std::printf("GPGPU-Sim NODE_BACKEND_RAW owner_hw_sid=%u request_identity=%u operation_seq=%u slot=%d cycle=%llu\n",
          popped.owner.owner_hw_sid, popped.owner.request_identity, popped.target_operation_seq,
          pipeline_index, (unsigned long long)service_cycle);
    pipeline.operation_packet = popped;
    pipeline.typed_result = typed_result;
    pipeline.result_identity = identity;
    pipeline.issue_age = state->next_issue_age++;
    pipeline.issue_cycle = service_cycle;
    pipeline.result_ready_cycle =
        service_cycle + state->config.node_latency;
    pipeline.valid = 1;
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_pipeline.insert(pipeline_index, pipeline.result_ready_cycle); }
    pipeline.unit_index = static_cast<uint8_t>(unit_index);
    pipeline.operator_invocation_count = invocation_count;
    // Shared work entries accept one operand packet per cycle independently
    // of numeric II. node_schedule::tick owns the actual II18 launch gate;
    // applying it here too unnecessarily blocks other free work entries.
    state->node_units[unit_index].next_issue_cycle = service_cycle +
        (state->config.shared_backend_schedule ? 1 :
         state->config.node_initiation_interval);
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

status_kind peek_result_receipt(const state_v0 &state, unsigned index,
                                const timing_driver::state_v0 &timing,
                                uint64_t cycle,
                                committed_route_receipt_v0 *out) {
  if (!out || index >= state.config.result_commit_capacity ||
      !state.result_commits[index].valid)
    return kStatusInvalidArgument;
  prepared_commit_candidate_v0 c{};
  if (!make_request_owner(state.result_commits[index].result_identity.owner,
                          &c.request_binding))
    return kStatusOwnerMismatch;
  const auto status =
      prepare_commit_receipt(state.result_commits[index], timing, cycle, c);
  if (status == kStatusOk) *out = c.receipt;
  return status;
}

config_v0 candidate_profile_config() {
  config_v0 config = {};
  config.node_unit_count = 8;
  config.node_latency = 2;
  config.node_initiation_interval = 1;
  config.node_issue_width = 8;
  config.result_commit_capacity = 16;
  config.result_commit_width = 16;
  config.pipeline_capacity = 16;
  return config;
}

status_kind initialize(state_v0 *state, const config_v0 &config) {
  if (state == NULL) return kStatusInvalidArgument;
  if (!config_valid(config)) return kStatusInvalidConfiguration;
  *state = state_v0();
  state->config = config;
  state->shared_schedule = backend_v1::node_schedule(config.custom_compute != 0);
  state->replay_events_enabled = !rtcore::simulator_profile::backend_requires_cycle_service() && rtcore::replay_events::mode() !=
      rtcore::replay_events::off &&
      storage_path_gate::context480_private139_bringup_active() && !config.shared_backend_schedule && !config.retain_final_payload;
  state->next_issue_age = 1;
  state->initialized = 1;
  return kStatusOk;
}

bool validate_result_identity(
    const result_identity_envelope_v0 &identity,
    const fetch_target::operation_packet_v0 &packet) {
  return packet.valid == 1 &&
         private_frontier::owners_equal(identity.owner, packet.owner) &&
         identity.reservation_id != 0 &&
         identity.reservation_id == packet.reservation_id &&
         identity.target_operation_seq != 0 &&
         identity.target_operation_seq ==
             packet.target_operation_seq &&
         identity.slot_generation != 0 &&
         identity.slot_generation == packet.slot_generation &&
         identity.private_storage_profile ==
             packet.private_storage_profile &&
         bytes_are_zero(identity.reserved_zero,
                        sizeof(identity.reserved_zero));
}

static status_kind release_final_payloads(state_v0 *state, uint64_t cycle, const route_sink_v0 *sink) {
  if (!state->config.retain_final_payload) return kStatusOk;
  if (!sink || !sink->payload_captured) return kStatusInvalidArgument;
  for (unsigned i = 0; i < 3; ++i) {
    auto &p = state->final_payloads[i];
    auto &r = state->result_commits[i];
    if (!r.valid || !p.forwarded || p.forwarded_cycle >= cycle) continue;
    uint64_t captured = 0;
    if (!sink->payload_captured(r.result_identity.owner, r.result_identity.target_operation_seq,
                                &captured, sink->context)) continue;
    if (p.private_valid || p.memory_pending_mask || captured > cycle) return kStatusQueueInvariant;
    captured = std::max(captured, p.forwarded_cycle);
    if (state->shared_schedule.capture_observed(i, captured, cycle) != backend_v1::protocol_status::ok)
      return kStatusQueueInvariant;
    std::printf("GPGPU-Sim NODE_BACKEND_RELEASE owner_hw_sid=%u request_identity=%u operation_seq=%u slot=%u cycle=%llu capture_cycle=%llu downstream=field_consumers\n",
        r.result_identity.owner.owner_hw_sid, r.result_identity.owner.request_identity,
        r.result_identity.target_operation_seq, i, (unsigned long long)cycle, (unsigned long long)captured);
    r = result_commit_entry_v0();
    p = final_payload_v1();
    ++state->total_payload_releases;
  }
  return kStatusOk;
}

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t service_cycle,
    bool result_commit_accepts, const route_sink_v0 *route_sink,
    cycle_result_v0 *result) {
  if (state == NULL || target_state == NULL || timing_state == NULL ||
      result == NULL || state->initialized != 1 ||
      target_state->initialized != 1 || !timing_state->initialized) {
    return kStatusInvalidArgument;
  }
  if (route_sink != NULL && route_sink->accept == NULL) {
    return kStatusInvalidArgument;
  }
  *result = cycle_result_v0();
  if (!shared_positions_consistent(*state)) return kStatusQueueInvariant;
  if (state->last_service_cycle_valid != 0 &&
      service_cycle <= state->last_service_cycle) {
    return kStatusCycleRegression;
  }

  if (state->config.shared_backend_schedule) {
    if (route_sink && route_sink->prepare_final) {
      for (unsigned i=0; i<backend_v1::node_schedule::capacity; ++i) {
        const auto &position=state->shared_schedule.at(i);
        const auto &pipeline=state->node_pipeline[i];
        if (!pipeline.valid || position.final_inputs_ready) continue;
        const auto prepared=route_sink->prepare_final(pipeline.operation_packet, route_sink->context);
        if (prepared==kRouteSinkRejected) return kStatusOperatorFailed;
        if (prepared==kRouteSinkAccepted && state->shared_schedule.final_inputs(i,service_cycle)!=backend_v1::protocol_status::ok)
          return kStatusQueueInvariant;
      }
    }
    if (state->config.custom_compute) {
      uint8_t completed = 0;
      typed_node::route_result_v0 numeric_results[3]{};
      if (!route_sink || !route_sink->numeric_step || !route_sink->numeric_start ||
          !route_sink->numeric_step(service_cycle, &completed, numeric_results, route_sink->context))
        return kStatusOperatorFailed;
      for (unsigned i = 0; i < 3; ++i) if (completed & (1u << i)) {
        if (!state->node_pipeline[i].valid ||
            state->shared_schedule.complete_numeric(i, service_cycle) != backend_v1::protocol_status::ok)
          return kStatusQueueInvariant;
        state->node_pipeline[i].typed_result = numeric_results[i];
      }
    }
    backend_v1::node_schedule::events events;
    if (state->shared_schedule.tick(service_cycle, &events) != backend_v1::protocol_status::ok)
      return kStatusCycleRegression;
    if (state->config.custom_compute && events.numeric_start >= 0 &&
        !route_sink->numeric_start(events.numeric_start,
          state->node_pipeline[events.numeric_start].operation_packet, route_sink->context))
      return kStatusOperatorFailed;
    const int slots[] = {events.numeric_start, events.backend_start, events.backend_done};
    for (unsigned e = 0; e < 3; ++e) if (slots[e] >= 0) {
      const auto &packet = state->node_pipeline[slots[e]].operation_packet;
      std::printf("GPGPU-Sim NODE_BACKEND_STAGE owner_hw_sid=%u request_identity=%u operation_seq=%u slot=%d event=%u fragment=%u cycle=%llu\n",
          packet.owner.owner_hw_sid, packet.owner.request_identity, packet.target_operation_seq,
          slots[e], e, unsigned(e == 1 ? events.started : e == 2 ? events.completed : 0),
          (unsigned long long)service_cycle);
    }
  }

  const status_kind released = release_final_payloads(state, service_cycle, route_sink);
  if (released != kStatusOk) return released;

  // Most GPU cycles have no Node packet, pipeline entry, or completed result.
  // Preserve the modeled service-cycle accounting while avoiding a second set
  // of full fixed-array scans in commit, capture, issue, and final occupancy
  // collection.  A pending Private139 input reservation needs no Node action
  // until its target slot becomes ready, which the queue probe below observes.
  bool active_entry = state->replay_pipeline.live || state->replay_results.live;
  if (!state->replay_events_enabled || rtcore::replay_events::mode() == rtcore::replay_events::shadow) {
    active_entry = false;
  for (unsigned index = 0; index < state->config.pipeline_capacity;
       ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state->node_pipeline[index].valid != 0) {
      active_entry = true;
      break;
    }
  }
  if (!active_entry) {
    for (unsigned index = 0;
         index < state->config.result_commit_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      if (state->result_commits[index].valid != 0) {
        active_entry = true;
        break;
      }
    }
  }
    if (state->replay_events_enabled && active_entry != bool(state->replay_pipeline.live || state->replay_results.live))
      rtcore::replay_events::fail("calendar_residency_shadow");
  }
  if (!active_entry) {
    fetch_target::operation_packet_v0 ready = {};
    if (fetch_target::peek_ready_operation(
            *target_state, fetch_target::kTargetNode, &ready) ==
        fetch_target::kStatusNoReadyOperation) {
      state->last_service_cycle = service_cycle;
      state->last_service_cycle_valid = 1;
      ++state->total_service_cycles;
      return kStatusOk;
    }
  }

  status_kind status =
      commit_results(state, timing_state, service_cycle,
                     result_commit_accepts, route_sink, result);
  if (status == kStatusOk) {
    status = capture_matured_results(
        state, timing_state, service_cycle, result);
  }
  if (status == kStatusOk) {
    status = issue_node_operations(
        state, target_state, *timing_state, service_cycle,
        route_sink && route_sink->prepare_final, result);
  }
  if (status != kStatusOk) return status;
  if (!shared_positions_consistent(*state)) return kStatusQueueInvariant;

  state->last_service_cycle = service_cycle;
  state->last_service_cycle_valid = 1;
  result->active_pipeline_entries = active_pipeline_count(*state);
  result->active_result_entries = active_result_count(*state);
  result->ready_node_entries = fetch_target::ready_slot_count(
      *target_state, fetch_target::kTargetNode);
  ++state->total_service_cycles;
  state->total_issued += result->issued_count;
  state->total_results_captured += result->captured_result_count;
  state->total_stall_unit_unavailable +=
      (result->stall_mask & kStallNodeUnitUnavailable) != 0;
  state->total_stall_pipeline_full +=
      (result->stall_mask & kStallNodePipelineFull) != 0;
  state->total_stall_result_commit_full +=
      (result->stall_mask & kStallResultCommitFull) != 0;
  state->total_stall_result_commit_not_accepted +=
      (result->stall_mask & kStallResultCommitNotAccepted) != 0;
  state->total_stall_route_sink_backpressure +=
      (result->stall_mask & kStallRouteSinkBackpressure) != 0;
  state->total_issue_width_limited +=
      result->issued_count == state->config.node_issue_width &&
      result->ready_node_entries != 0 &&
      (result->stall_mask & kStallNodeUnitUnavailable) == 0;
  state->total_result_width_limited +=
      result->committed_route_count == state->config.result_commit_width &&
      result->active_result_entries > result->captured_result_count;
  if (result->active_pipeline_entries >
      state->max_active_pipeline_entries) {
    state->max_active_pipeline_entries =
        result->active_pipeline_entries;
  }
  if (result->active_result_entries > state->max_active_result_entries) {
    state->max_active_result_entries = result->active_result_entries;
  }
  if (result->ready_node_entries > state->max_ready_node_entries) {
    state->max_ready_node_entries = result->ready_node_entries;
  }
  return kStatusOk;
}

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t cycle,
    bool result_commit_accepts, cycle_result_v0 *result) {
  return service_cycle(state, target_state, timing_state, cycle,
                       result_commit_accepts, NULL, result);
}

uint8_t occupied_operation_credits(const state_v0 &state) {
  if (state.config.shared_backend_schedule) return state.shared_schedule.occupied();
  unsigned count = 0;
  for (unsigned i = 0; i < state.config.pipeline_capacity; ++i)
    count += state.node_pipeline[i].valid || state.private139_pipeline_reserved[i];
  // Reserved result slots accompany a pipeline/input credit; do not double count.
  for (unsigned i = 0; i < state.config.result_commit_capacity; ++i)
    count += state.result_commits[i].valid != 0;
  return static_cast<uint8_t>(count);
}

uint8_t active_pipeline_count(const state_v0 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_pipeline.live);

  uint8_t count = 0;
  for (unsigned index = 0; index < state.config.pipeline_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    count = static_cast<uint8_t>(
        count + (state.node_pipeline[index].valid != 0));
  }
  return count;
}

uint8_t active_result_count(const state_v0 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_results.live);

  uint8_t count = 0;
  for (unsigned index = 0;
       index < state.config.result_commit_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    count = static_cast<uint8_t>(
        count + (state.result_commits[index].valid != 0));
  }
  return count;
}

bool prepare_private139_input(state_v0 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle, uint64_t grant_cycle) {
  if (!state || !state->initialized || !reservation_id || !operation_seq || !due_cycle)
    return false;
  if (!state->config.shared_backend_schedule) return true;
  if (state->private139_prepare_valid)
    return state->private139_prepare_id == reservation_id &&
        state->private139_prepare_seq == operation_seq;
  auto staged = *state;
  uint8_t unit = 0;
  if (!reserve_private139_input(&staged, reservation_id, operation_seq, due_cycle, &unit, grant_cycle))
    return false;
  state->private139_prepare_id = reservation_id;
  state->private139_prepare_seq = operation_seq;
  state->private139_prepare_work = staged.private139_input_reservations[unit].pipeline_index;
  state->private139_prepare_valid = 1;
  return true;
}

bool cancel_private139_prepare(state_v0 *state, uint64_t reservation_id,
                               uint32_t operation_seq) {
  if (!state || !state->private139_prepare_valid ||
      state->private139_prepare_id != reservation_id ||
      state->private139_prepare_seq != operation_seq) return false;
  state->private139_prepare_valid = 0;
  return true;
}

status_kind observe_event_frontier(const state_v0 &state,
                                   uint64_t completed_service_cycle,
                                   event_frontier_v0 *frontier) {
  if (frontier == NULL || state.initialized != 1 ||
      completed_service_cycle == std::numeric_limits<uint64_t>::max()) {
    return kStatusInvalidArgument;
  }
  *frontier = event_frontier_v0();
  frontier->valid = 1;
  const uint64_t retry_cycle = completed_service_cycle + 1;
  uint64_t next_due = std::numeric_limits<uint64_t>::max();

  for (unsigned index = 0; index < state.config.pipeline_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const node_pipeline_entry_v0 &entry = state.node_pipeline[index];
    if (entry.valid == 0) continue;
    ++frontier->active_pipeline_entries;
    const uint64_t due = entry.result_ready_cycle > completed_service_cycle
                             ? entry.result_ready_cycle
                             : retry_cycle;
    next_due = std::min(next_due, due);
  }
  for (unsigned index = 0; index < state.config.result_commit_capacity;
       ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const result_commit_entry_v0 &entry = state.result_commits[index];
    if (entry.valid == 0) continue;
    ++frontier->active_result_entries;
    if (entry.capture_cycle >
        std::numeric_limits<uint64_t>::max() -
            state.config.return_restore_latency) {
      return kStatusInvalidArgument;
    }
    const uint64_t eligible_cycle =
        entry.capture_cycle + state.config.return_restore_latency;
    const uint64_t due = eligible_cycle > completed_service_cycle
                             ? eligible_cycle
                             : retry_cycle;
    next_due = std::min(next_due, due);
  }
  if (next_due != std::numeric_limits<uint64_t>::max()) {
    frontier->next_due_cycle = next_due;
    frontier->next_due_valid = 1;
  }
  return kStatusOk;
}

bool reserve_private139_input(state_v0 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint8_t *unit_id, uint64_t grant_cycle) {
  // M: grant edge and response deadline are distinct for a registered SRAM.
  // The omitted value preserves legacy one-cycle component callers only.
  if (grant_cycle == uint64_t(-1)) grant_cycle = due_cycle - 1;
  if (grant_cycle >= due_cycle) return false;
  if (state == NULL || unit_id == NULL || state->initialized != 1 ||
      reservation_id == 0 || operation_seq == 0 || due_cycle == 0)
    return false;
  for (unsigned index = 0; index < state->config.node_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const private139_input_reservation_v0 &existing =
        state->private139_input_reservations[index];
    if (existing.valid != 0 && existing.reservation_id == reservation_id &&
        existing.operation_seq == operation_seq)
      return false;
  }
  if (state->private139_prepare_valid &&
      (state->private139_prepare_id != reservation_id ||
       state->private139_prepare_seq != operation_seq)) return false;
  const int pipeline = state->private139_prepare_valid ?
      state->private139_prepare_work : find_free_pipeline(*state, grant_cycle);
  const int result = state->config.shared_backend_schedule ? pipeline : find_free_result(*state);
  if (pipeline < 0 || result < 0) return false;
  int selected = -1;
  for (unsigned index = 0; index < state->config.node_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state->private139_input_reservations[index].valid == 0 &&
        state->node_units[index].next_issue_cycle <= due_cycle) {
      selected = static_cast<int>(index);
      break;
    }
  }
  if (selected < 0) return false;
  if (state->config.shared_backend_schedule &&
      state->shared_schedule.reserve(grant_cycle, pipeline) != pipeline) return false;
  private139_input_reservation_v0 reservation = {};
  reservation.reservation_id = reservation_id;
  reservation.operation_seq = operation_seq;
  reservation.due_cycle = due_cycle;
  reservation.pipeline_index = static_cast<uint8_t>(pipeline);
  reservation.result_index = static_cast<uint8_t>(result);
  reservation.valid = 1;
  state->private139_prepare_valid = 0;
  state->private139_input_reservations[selected] = reservation;
  state->private139_pipeline_reserved[pipeline] = 1;
  state->private139_result_reserved[result] = 1;
  *unit_id = static_cast<uint8_t>(selected);
  if (state->replay_events_enabled) ++state->replay_revision;
  return true;
}

bool cancel_private139_input(state_v0 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t unit_id, uint64_t service_cycle) {
  if (service_cycle == uint64_t(-1)) service_cycle = due_cycle - 1;
  if (state == NULL || state->initialized != 1 ||
      unit_id >= state->config.node_unit_count)
    return false;
  const private139_input_reservation_v0 reservation =
      state->private139_input_reservations[unit_id];
  if (reservation.valid != 1 ||
      reservation.reservation_id != reservation_id ||
      reservation.operation_seq != operation_seq ||
      reservation.due_cycle != due_cycle ||
      reservation.pipeline_index >= state->config.pipeline_capacity ||
      reservation.result_index >= state->config.result_commit_capacity ||
      state->private139_pipeline_reserved[reservation.pipeline_index] != 1 ||
      state->private139_result_reserved[reservation.result_index] != 1)
    return false;
  if (state->config.shared_backend_schedule &&
      state->shared_schedule.cancel(reservation.pipeline_index, service_cycle) !=
          backend_v1::protocol_status::ok) return false;
  state->private139_pipeline_reserved[reservation.pipeline_index] = 0;
  state->private139_result_reserved[reservation.result_index] = 0;
  state->private139_input_reservations[unit_id] =
      private139_input_reservation_v0();
  if (state->replay_events_enabled) ++state->replay_revision;
  return true;
}

static bool final_owner_matches(const state_v0 &s, unsigned slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq) {
  if (!s.initialized || !s.config.retain_final_payload || slot >= 3) return false;
  const auto &r = s.result_commits[slot];
  return r.valid && r.result_identity.target_operation_seq == seq &&
      r.result_identity.owner.owner_hw_sid == owner.owner_hw_sid &&
      r.result_identity.owner.request_identity == owner.request_identity &&
      r.result_identity.owner.generation == owner.generation;
}
bool store_final_result(state_v0 *s, const private_frontier::owner_binding_v0 &owner, uint32_t seq,
    const private_state_139::image_v1 *image, const uint8_t (*fragments)[32], uint8_t count, uint8_t *slot) {
  if (!s || !slot || count > kMaxFinalFragments || (count && !fragments)) return false;
  for (unsigned i = 0; i < 3; ++i) {
    if (!final_owner_matches(*s, i, owner, seq)) continue;
    auto &p = s->final_payloads[i];
    if (p.prepared) return false;
    p.prepared = 1;
    if (image) { p.private_result = *image; p.private_valid = 1; ++s->total_private_stored; }
    for (unsigned j = 0; j < count; ++j) std::memcpy(p.memory_result[j], fragments[j], 32);
    p.memory_pending_mask = (uint32_t{1} << count) - 1;
    s->total_memory_stored += count;
    *slot = i;
    return true;
  }
  return false;
}
const private_state_139::image_v1 *private_result(const state_v0 &s, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq) {
  return final_owner_matches(s, slot, owner, seq) && s.final_payloads[slot].forwarded &&
      s.final_payloads[slot].private_valid ? &s.final_payloads[slot].private_result : NULL;
}
bool capture_private_result(state_v0 *s, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq) {
  if (!s || !private_result(*s, slot, owner, seq)) return false;
  s->final_payloads[slot].private_result = private_state_139::image_v1();
  s->final_payloads[slot].private_valid = 0;
  ++s->total_private_captured;
  return true;
}
const uint8_t *memory_result(const state_v0 &s, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq, uint8_t fragment) {
  return fragment < kMaxFinalFragments && final_owner_matches(s, slot, owner, seq) &&
      s.final_payloads[slot].forwarded && (s.final_payloads[slot].memory_pending_mask & (uint32_t{1} << fragment))
      ? s.final_payloads[slot].memory_result[fragment] : NULL;
}
bool capture_memory_result(state_v0 *s, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t seq, uint8_t fragment) {
  if (!s || !memory_result(*s, slot, owner, seq, fragment)) return false;
  std::memset(s->final_payloads[slot].memory_result[fragment], 0, 32);
  s->final_payloads[slot].memory_pending_mask &= ~(uint32_t{1} << fragment);
  ++s->total_memory_captured;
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
    case kStatusInvalidOperationPacket:
      return "invalid_operation_packet";
    case kStatusOwnerMismatch:
      return "owner_mismatch";
    case kStatusOperatorFailed:
      return "operator_failed";
    case kStatusResultIdentityMismatch:
      return "result_identity_mismatch";
    case kStatusSemanticApplyFailed:
      return "semantic_apply_failed";
    case kStatusTimingControlRejected:
      return "timing_control_rejected";
    case kStatusQueueInvariant:
      return "queue_invariant";
    case kStatusRouteSinkRejected:
      return "route_sink_rejected";
  }
  return "unknown";
}

}  // namespace node_timing
}  // namespace v05
}  // namespace rtcore
