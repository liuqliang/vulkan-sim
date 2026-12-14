#include "rtcore_simulator_profile.h"
#include "rtcore_v05_storage_path_gate.h"
#include "rtcore_replay_activity.h"
#include "rtcore_v05_instance_timing_driver.h"

#include <algorithm>
#include <cstring>
#include <limits>

#include "rtcore_v05_stall_attribution.h"
#include "rtcore_v05_private139_arb_trace.h"

namespace rtcore {
namespace v05 {
namespace instance_timing {
namespace {

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool valid_config(const config_v0 &config) {
  return config.instance_unit_count != 0 &&
         config.instance_unit_count <= kMaxInstanceUnits &&
         config.instance_latency != 0 &&
         config.instance_initiation_interval != 0 &&
         config.instance_issue_width != 0 &&
         config.instance_issue_width <= config.instance_unit_count &&
         config.pipeline_capacity != 0 &&
         config.pipeline_capacity <= kMaxPipelineEntries &&
         config.post_capacity <= 2 &&
         config.custom_compute <= 1 &&
         (!config.custom_compute || (config.post_capacity == 1 &&
                                     config.instance_unit_count == 1 &&
                                     config.instance_issue_width == 1 &&
                                     config.pipeline_capacity == 1)) &&
         (!config.post_capacity || (config.instance_unit_count == 1 &&
                                    config.pipeline_capacity == 1)) &&
         bytes_are_zero(config.reserved_zero,
                        sizeof(config.reserved_zero));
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
  record.unit = stall_attribution::kUnitInstance;
  record.stage = stage;
  record.outcome = outcome;
  record.action = action;
  record.reason = reason;
  stall_attribution::emit_attempt(record);
}

bool restore_packet_valid(
    const fetch_target::operation_packet_v0 &packet) {
  return packet.valid == 1 &&
         packet.target_kind == fetch_target::kTargetInstance &&
         packet.operation_kind ==
             fetch_target::kOperationInstanceRestoreParent &&
         packet.reservation_id != 0 && packet.reservation_age != 0 &&
         packet.target_operation_seq != 0 &&
         packet.producer_operation_seq == 0 &&
         packet.producer_commit_epoch == 0 &&
         packet.slot_generation != 0 &&
         packet.raw_payload_base_address == 0 &&
         packet.raw_payload_bytes == 0 &&
         bytes_are_zero(packet.reserved_zero,
                        sizeof(packet.reserved_zero));
}

bool domain_operation(uint8_t operation) {
  return operation == fetch_target::kOperationInstanceInitialize ||
         operation == fetch_target::kOperationInstanceReturn;
}

bool enter_packet_valid(
    const fetch_target::operation_packet_v0 &packet) {
  const bool producer_identity_valid =
      (packet.producer_operation_seq == 0 &&
       packet.producer_commit_epoch == 0) ||
      (packet.producer_operation_seq != 0 &&
       packet.producer_commit_epoch != 0 &&
       packet.producer_operation_seq !=
           packet.target_operation_seq);
  if (domain_operation(packet.operation_kind))
    return packet.valid == 1 && packet.target_kind == fetch_target::kTargetInstance &&
        packet.reservation_id && packet.reservation_age && packet.target_operation_seq &&
        producer_identity_valid && packet.slot_generation && packet.raw_payload_base_address &&
        !(packet.raw_payload_base_address & 31u) && packet.raw_payload_bytes == 64;
  return packet.valid == 1 &&
         packet.target_kind == fetch_target::kTargetInstance &&
         packet.operation_kind == fetch_target::kOperationFetchTarget &&
         packet.reservation_id != 0 && packet.reservation_age != 0 &&
         packet.target_operation_seq != 0 &&
         producer_identity_valid &&
         packet.slot_generation != 0 &&
         packet.raw_payload_base_address != 0 &&
         packet.raw_payload_bytes ==
             fetch_target::kInstanceRawPayloadBytes &&
         packet.target_reference.payload_kind ==
             typed_node::kInstancePayloadKind &&
         packet.target_reference.payload_byte_count ==
             fetch_target::kInstanceRawPayloadBytes &&
         packet.target_reference.level == typed_node::kLevelTlas &&
         packet.target_reference.source_kind ==
             fetch_target::
                 kTargetReferenceSelectedFetchCompatibilityAdapter &&
         packet.target_reference.proxy_delegated == 1 &&
         bytes_are_zero(packet.reserved_zero,
                        sizeof(packet.reserved_zero));
}

void record_packet_failure(
    cycle_result_v0 *result, failure_point_kind failure_point,
    const fetch_target::operation_packet_v0 &packet,
    uint8_t operator_invocation_count, uint8_t typed_status,
    uint8_t typed_result_kind) {
  if (result == NULL) return;
  result->failure_point = failure_point;
  result->failure_packet_valid = packet.valid;
  result->failure_target_kind = packet.target_kind;
  result->failure_operation_kind = packet.operation_kind;
  result->failure_operator_invocation_count =
      operator_invocation_count;
  result->failure_typed_status = typed_status;
  result->failure_typed_result_kind = typed_result_kind;
  result->failure_operation_seq = packet.target_operation_seq;
  result->failure_producer_operation_seq =
      packet.producer_operation_seq;
  result->failure_producer_commit_epoch =
      packet.producer_commit_epoch;
}

status_kind select_oldest_candidate(
    const fetch_target::engine_state_v0 &target_state,
    const result_sink_v0 *result_sink,
    fetch_target::operation_packet_v0 *candidate) {
  if (candidate == NULL) return kStatusInvalidArgument;
  *candidate = fetch_target::operation_packet_v0();
  if (result_sink && result_sink->prepare_domain && result_sink->accept_domain) {
    for (auto kind : {fetch_target::kOperationInstanceInitialize, fetch_target::kOperationInstanceReturn}) {
      fetch_target::operation_packet_v0 packet{};
      const auto status = fetch_target::peek_ready_operation_kind(target_state,
          fetch_target::kTargetInstance, kind, &packet);
      if (status != fetch_target::kStatusOk && status != fetch_target::kStatusNoReadyOperation)
        return kStatusQueueInvariant;
      if (status == fetch_target::kStatusOk && (!candidate->valid || packet.reservation_age < candidate->reservation_age))
        *candidate = packet;
    }
  }
  fetch_target::operation_packet_v0 restore = {};
  fetch_target::operation_packet_v0 enter = {};
  const bool restore_enabled =
      result_sink != NULL && result_sink->accept != NULL;
  const bool enter_enabled =
      result_sink != NULL && result_sink->prepare_enter != NULL &&
      result_sink->accept_enter != NULL;
  const fetch_target::status_kind restore_status =
      restore_enabled
          ? fetch_target::peek_ready_operation_kind(
                target_state, fetch_target::kTargetInstance,
                fetch_target::kOperationInstanceRestoreParent,
                &restore)
          : fetch_target::kStatusNoReadyOperation;
  const fetch_target::status_kind enter_status =
      enter_enabled
          ? fetch_target::peek_ready_operation_kind(
                target_state, fetch_target::kTargetInstance,
                fetch_target::kOperationFetchTarget, &enter)
          : fetch_target::kStatusNoReadyOperation;
  if ((restore_status != fetch_target::kStatusOk &&
       restore_status != fetch_target::kStatusNoReadyOperation) ||
      (enter_status != fetch_target::kStatusOk &&
       enter_status != fetch_target::kStatusNoReadyOperation)) {
    return kStatusQueueInvariant;
  }
  // A late Private response already owns this cycle's compute reservation.
  // Consume that established grant before selecting unreserved domain work.
  if (enter_status == fetch_target::kStatusOk && enter.private139_input_reservation_valid) {
    *candidate = enter; return kStatusOk;
  }
  if (restore_status == fetch_target::kStatusNoReadyOperation &&
      enter_status == fetch_target::kStatusNoReadyOperation) {
    return kStatusOk;
  }
  if (restore_status == fetch_target::kStatusOk &&
      (enter_status != fetch_target::kStatusOk ||
       restore.reservation_age < enter.reservation_age)) {
    if (!candidate->valid || restore.reservation_age < candidate->reservation_age) *candidate = restore;
  } else {
    if (!candidate->valid || enter.reservation_age < candidate->reservation_age) *candidate = enter;
  }
  return kStatusOk;
}

int find_free_pipeline(const state_v0 &state, uint64_t cycle) {
  for (unsigned index = 0; index < state.config.pipeline_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state.pipeline[index].valid == 0 &&
        state.private139_pipeline_reserved[index] == 0 &&
        (!state.config.post_capacity || !state.compute_used[index] ||
         state.compute_released_cycle[index] < cycle)) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

unsigned result_capacity(const state_v0 &state) {
  return state.config.post_capacity ? state.config.post_capacity : state.config.pipeline_capacity;
}
const pipeline_entry_v0 &result_entry(const state_v0 &state, unsigned index) {
  return state.config.post_capacity ? state.posts[index].value : state.pipeline[index];
}
pipeline_entry_v0 &result_entry(state_v0 &state, unsigned index) {
  return state.config.post_capacity ? state.posts[index].value : state.pipeline[index];
}

// Retire only data responsibility: the RC callback may still be waiting for
// ACK. Never consume a compute entry speculatively to reserve a future post.
status_kind release_posts(state_v0 *state, uint64_t cycle, const result_sink_v0 *sink) {
  if (!state->config.post_capacity) return kStatusOk;
  if (!sink || !sink->payload_captured) return kStatusInvalidArgument;
  for (unsigned i = 0; i < state->config.post_capacity; ++i) {
    auto &p = state->posts[i];
    uint64_t last_capture = 0;
    if (p.value.valid && p.forwarded && p.forwarded_cycle < cycle &&
        sink->payload_captured(p.value.operation_packet.owner,
                               p.value.operation_packet.target_operation_seq,
                               &last_capture, sink->context)) {
      if (last_capture > cycle || p.private_result_valid || p.shared_pending_mask) return kStatusQueueInvariant;
      p.value = pipeline_entry_v0();
      p.forwarded = 0;
      p.released_cycle = std::max(last_capture, p.forwarded_cycle);
      ++state->total_post_releases;
    }
  }
  return kStatusOk;
}

void handoff_compute_outputs(state_v0 *state, uint64_t cycle, cycle_result_v0 *result) {
  if (!state->config.post_capacity) return;
  uint64_t mask=state->backend_events_enabled ? state->compute_events.select(cycle,state->config.pipeline_capacity,
      [&](unsigned i){return state->pipeline[i].valid && state->pipeline[i].result_ready_cycle<=cycle;}) : rtcore::replay_events::full_mask(state->config.pipeline_capacity);
  while(mask) {
    const unsigned i=rtcore::replay_events::take_first(mask);
    auto &compute = state->pipeline[i];
    if (!compute.valid || compute.result_ready_cycle > cycle) continue;
    int free = -1;
    for (unsigned j = 0; j < state->config.post_capacity; ++j) {
      const auto &post = state->posts[j];
      if (!post.value.valid && (!post.used || post.released_cycle < cycle)) {
        free = j; break;
      }
    }
    if (free < 0) {
      ++state->total_post_blocked_cycles;
      result->stall_mask |= kStallResultSinkBackpressure;
      continue; // Hold original output stable; compute credit is still occupied.
    }
    auto &post = state->posts[free];
    post.value = compute; post.used = 1; post.forwarded = 0;
    post.ready_cycle = cycle + 1;
    if(state->backend_events_enabled) {
      state->compute_events.erase(i);state->post_events.insert(free,post.ready_cycle);++state->replay_revision;
    }
    compute = pipeline_entry_v0();
    state->compute_used[i] = 1; state->compute_released_cycle[i] = cycle;
    ++state->total_post_handoffs;
    state->max_active_posts = std::max(state->max_active_posts, active_post_count(*state));
  }
}

struct prepared_capture_candidate_v0 {
  request_owner::lane_binding_v0 request_binding;
  uint64_t issue_age;
  uint8_t pipeline_index;
  uint8_t deferred_wait;
};

bool capture_candidate_is_older(
    const prepared_capture_candidate_v0 &left,
    const prepared_capture_candidate_v0 &right) {
  return left.issue_age < right.issue_age ||
         (left.issue_age == right.issue_age &&
          left.pipeline_index < right.pipeline_index);
}

// A culled instance can expose a sibling, a pop, or a terminal result.
// Do not reserve a BLAS successor before the frontier has been examined.
bool needs_successor(const pipeline_entry_v0 &entry) {
  const auto kind = entry.operation_packet.operation_kind;
  return kind != fetch_target::kOperationInstanceReturn &&
         !(kind == fetch_target::kOperationFetchTarget &&
           entry.enter_result.result_kind == typed_instance::kEnterResultCulled);
}

status_kind validate_capture_candidate(
    const pipeline_entry_v0 &pipeline,
    const timing_driver::state_v0 &timing_state,
    request_owner::lane_binding_v0 request_binding, cycle_result_v0 *result) {
    const bool restore_operation =
        pipeline.operation_packet.operation_kind ==
        fetch_target::kOperationInstanceRestoreParent;
    const bool enter_operation =
        (pipeline.operation_packet.operation_kind == fetch_target::kOperationFetchTarget ||
         domain_operation(pipeline.operation_packet.operation_kind));
    if ((!restore_operation && !enter_operation) ||
        pipeline.operator_invocation_count != 1) {
      record_packet_failure(
          result, kFailurePointCaptureKind,
          pipeline.operation_packet,
          pipeline.operator_invocation_count, 0, 0);
      return kStatusInvalidOperationPacket;
    }
    if (restore_operation) {
      typed_instance::restore_parent_input_v0 input = {};
      input.profile_id = typed_instance::kGenRtDerivedProfileId;
      input.operation_kind = typed_instance::kRestoreParent;
      input.parent_frame = pipeline.operation_packet.parent_frame;
      if (!restore_packet_valid(pipeline.operation_packet) ||
          !typed_instance::validate_restore_parent_result(
              input, pipeline.typed_result)) {
        record_packet_failure(
            result, kFailurePointCaptureRestore,
            pipeline.operation_packet,
            pipeline.operator_invocation_count,
            pipeline.typed_result.status,
            pipeline.typed_result.result_kind);
        return kStatusInvalidOperationPacket;
      }
    } else if (!enter_packet_valid(pipeline.operation_packet) ||
               pipeline.enter_result.status != typed_instance::kStatusOk ||
               (pipeline.enter_result.result_kind !=
                    typed_instance::kEnterResultCulled &&
                pipeline.enter_result.result_kind != typed_instance::kEnterResultBlasRoot &&
                !(domain_operation(pipeline.operation_packet.operation_kind) &&
                  pipeline.enter_result.result_kind == typed_instance::kEnterResultPreparedRay && pipeline.prepared_valid))) {
      record_packet_failure(
          result, kFailurePointCaptureEnter,
          pipeline.operation_packet,
          pipeline.operator_invocation_count,
          pipeline.enter_result.status,
          pipeline.enter_result.result_kind);
      return kStatusInvalidOperationPacket;
    }
    if (!live_target_matches(timing_state, pipeline.operation_packet,
                             &request_binding)) {
      return kStatusOwnerMismatch;
    }

    // Validate the control transition against an isolated copy.  The actual
    // transition is repeated from the latest shared state only for a sink
    // winner below.
    timing_driver::state_v0 validation_timing = timing_state;
    uint32_t commit_epoch = 0;
    uint32_t target_operation_seq = 0;
    if (timing_driver::begin_result_commit(
            &validation_timing, request_binding,
            pipeline.operation_packet.target_operation_seq,
            &commit_epoch) != timing_driver::kStatusOk ||
        (needs_successor(pipeline) &&
         timing_driver::allocate_commit_successor_operation(
            &validation_timing, request_binding,
            pipeline.operation_packet.target_operation_seq, commit_epoch,
            &target_operation_seq) != timing_driver::kStatusOk)) {
      return kStatusTimingControlRejected;
    }

  return kStatusOk;
}

status_kind prepare_capture_candidates(
    const state_v0 &state,
    const timing_driver::state_v0 &timing_state,
    uint64_t service_cycle,
    prepared_capture_candidate_v0 candidates[kMaxPipelineEntries],
    uint8_t *candidate_count, cycle_result_v0 *result,
    const private139_result_order::order_v0 *result_order,
    const result_sink_v0 *result_sink) {
  if (candidates == NULL || candidate_count == NULL || result == NULL) {
    return kStatusInvalidArgument;
  }
  *candidate_count = 0;
  // Duplicate ownership is a membership invariant, not a timer event. Check
  // all live entries once per producer mutation, including future results.
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on &&
      (!state.replay_validation_valid || state.replay_validated_revision != state.replay_revision)) {
    bool seen[request_owner::kRequestControlCapacity] = {};
    uint64_t members = state.replay_pipeline.live;
    while (members) {
      const auto &packet = state.pipeline[rtcore::replay_events::take_first(members)].operation_packet;
      request_owner::lane_binding_v0 binding = {};
      if (!make_request_owner(packet.owner, &binding)) return kStatusOwnerMismatch;
      if (seen[binding.request_control_slot]) return kStatusQueueInvariant;
      seen[binding.request_control_slot] = true;
    }
    state.replay_validated_revision = state.replay_revision;
    state.replay_validation_valid = 1;
  }
  bool request_control_seen[request_owner::kRequestControlCapacity] = {};
  uint64_t replay_mask = rtcore::replay_events::selected_mask(
      state.replay_events_enabled, state.replay_pipeline.advance(service_cycle), result_capacity(state),
      [&](unsigned i) { return result_entry(state, i).valid != 0 && result_entry(state, i).result_ready_cycle <= service_cycle; });
  if(state.backend_events_enabled)replay_mask=state.post_events.select(service_cycle,result_capacity(state),
      [&](unsigned i){const auto &p=state.posts[i];return p.value.valid && !p.forwarded && p.ready_cycle<=service_cycle && p.value.result_ready_cycle<=service_cycle;});
  while (replay_mask) {
    const unsigned index = rtcore::replay_events::take_first(replay_mask);
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const pipeline_entry_v0 &pipeline = result_entry(state, index);
    rtcore::replay_activity::visit(pipeline.valid != 0,
        pipeline.valid != 0 && pipeline.result_ready_cycle <= service_cycle);
    if (pipeline.valid == 0) continue;
    if (state.config.post_capacity && (state.posts[index].forwarded || state.posts[index].ready_cycle > service_cycle)) continue;

    request_owner::lane_binding_v0 request_binding = {};
    if (!make_request_owner(pipeline.operation_packet.owner,
                            &request_binding)) {
      return kStatusOwnerMismatch;
    }
    const uint16_t request_control_slot =
        request_binding.request_control_slot;
    if (request_control_seen[request_control_slot]) {
      // A RequestControl owns only one live target operation.  Reject a
      // malformed duplicate before any sink callback can mutate shared state;
      // this also prevents a younger operation from bypassing an older
      // operation on the same RequestControl.
      return kStatusQueueInvariant;
    }
    request_control_seen[request_control_slot] = true;
    if (pipeline.result_ready_cycle > service_cycle) continue;

    prepared_capture_candidate_v0 candidate = {};
    candidate.request_binding = request_binding;
    candidate.issue_age = pipeline.issue_age;
    candidate.pipeline_index = static_cast<uint8_t>(index);
    candidate.deferred_wait = state.replay_events_enabled &&
        rtcore::replay_events::mode() == rtcore::replay_events::on &&
        result_sink != NULL && result_sink->known_wait != NULL &&
        result_sink->known_wait(pipeline.operation_packet.owner,
            pipeline.operation_packet.target_operation_seq, service_cycle, false);
    if (!candidate.deferred_wait) {
      const status_kind status = validate_capture_candidate(pipeline, timing_state,
                                                            request_binding, result);
      if (status != kStatusOk) return status;
    }
    candidates[(*candidate_count)++] = candidate;
  }
  if (result_order == NULL ||
      result_order->policy == private139_result_order::kInherit) {
    std::sort(candidates, candidates + *candidate_count,
              capture_candidate_is_older);
  } else {
    std::sort(candidates, candidates + *candidate_count,
              [result_order](const prepared_capture_candidate_v0 &left,
                             const prepared_capture_candidate_v0 &right) {
                return private139_result_order::precedes(
                    result_order, left.request_binding.request_control_slot,
                    left.issue_age,
                    right.request_binding.request_control_slot,
                    right.issue_age);
              });
  }
  result->matured_candidate_count = *candidate_count;
  return kStatusOk;
}

int find_available_unit(const state_v0 &state, uint64_t cycle,
                        uint8_t issued_unit_mask) {
  for (unsigned index = 0;
       index < state.config.instance_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const uint8_t bit = static_cast<uint8_t>(1u << index);
    if ((issued_unit_mask & bit) == 0 &&
        state.private139_input_reservations[index].valid == 0 &&
        state.units[index].next_issue_cycle <= cycle) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

status_kind capture_matured(
    state_v0 *state, timing_driver::state_v0 *timing_state,
    uint64_t service_cycle, const result_sink_v0 *result_sink,
    cycle_result_v0 *result) {
  // Freeze and validate the complete matured set before the first sink call.
  // A blocked old result remains in place and gets first priority next cycle,
  // while an independent younger result may consume otherwise-idle sink
  // credit in this cycle.  Blocked attempts do not consume capture width.
  prepared_capture_candidate_v0 candidates[kMaxPipelineEntries] = {};
  uint8_t candidate_count = 0;
  const status_kind prepare_status = prepare_capture_candidates(
      *state, *timing_state, service_cycle, candidates,
      &candidate_count, result,
      result_sink == NULL ? NULL : result_sink->result_order, result_sink);
  if (prepare_status != kStatusOk) return prepare_status;
  private139_arb_trace::candidate_snapshot
      pmu_candidates[kMaxPipelineEntries] = {};
  if (result_sink != NULL && result_sink->result_order != NULL &&
      private139_arb_trace::enabled()) {
    for (uint8_t index = 0; index < candidate_count; ++index)
      pmu_candidates[index] = private139_arb_trace::capture(
          result_sink->result_order->trace_controls,
          candidates[index].request_binding.request_control_slot);
  }

  unsigned captured = 0;
  bool older_backpressured = false;
  private139_arb_trace::candidate_snapshot last_grant = {};
  const unsigned capture_width = state->config.post_capacity ? state->config.post_capacity : state->config.instance_issue_width;
  bool pmu_attempted[kMaxPipelineEntries] = {};
  for (uint8_t candidate_index = 0;
       candidate_index < candidate_count &&
       captured < capture_width;
       ++candidate_index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    pmu_attempted[candidate_index] = true;
    prepared_capture_candidate_v0 &candidate =
        candidates[candidate_index];
    pipeline_entry_v0 &pipeline =
        result_entry(*state, candidate.pipeline_index);
    if (pipeline.valid == 0 || pipeline.issue_age != candidate.issue_age ||
        pipeline.result_ready_cycle > service_cycle) {
      return kStatusQueueInvariant;
    }
    const bool waiting = state->replay_events_enabled &&
        rtcore::replay_events::mode() == rtcore::replay_events::on &&
        result_sink != NULL && result_sink->known_wait != NULL &&
        result_sink->known_wait(pipeline.operation_packet.owner,
            pipeline.operation_packet.target_operation_seq, service_cycle, true);
    if (waiting) {
      ++result->result_sink_attempt_count;
        rtcore::replay_activity::add(rtcore::replay_activity::sink_wait);
      const uint64_t blocked_age =
          service_cycle - pipeline.result_ready_cycle;
      ++result->result_sink_backpressure_count;
      if (candidate_index == 0) {
        ++result->oldest_result_sink_backpressure_count;
      } else {
        ++result->younger_result_sink_backpressure_count;
      }
      if (blocked_age > result->max_result_sink_blocked_age) {
        result->max_result_sink_blocked_age = blocked_age;
      }
      older_backpressured = true;
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultSinkBackpressure);
      emit_attempt(
          pipeline.operation_packet.owner,
          pipeline.operation_packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(candidate_index),
          stall_attribution::kStageCapture,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonResultSinkCapacity);
      continue;
    }
    if (candidate.deferred_wait) {
      const status_kind status = validate_capture_candidate(pipeline, *timing_state,
                                                            candidate.request_binding, result);
      if (status != kStatusOk) return status;
    }
    const bool restore_operation =
        pipeline.operation_packet.operation_kind ==
        fetch_target::kOperationInstanceRestoreParent;
    timing_driver::state_v0 staged_timing = *timing_state;
    uint32_t commit_epoch = 0;
    uint32_t target_operation_seq = 0;
    if (timing_driver::begin_result_commit(
            &staged_timing, candidate.request_binding,
            pipeline.operation_packet.target_operation_seq,
            &commit_epoch) != timing_driver::kStatusOk ||
        (needs_successor(pipeline) &&
         timing_driver::allocate_commit_successor_operation(
            &staged_timing, candidate.request_binding,
            pipeline.operation_packet.target_operation_seq, commit_epoch,
            &target_operation_seq) != timing_driver::kStatusOk)) {
      return kStatusTimingControlRejected;
    }

    ++result->result_sink_attempt_count;
    result_sink_kind sink_status = kResultSinkBackpressure;
    completed_restore_receipt_v0 restore_receipt = {};
    completed_enter_receipt_v0 enter_receipt = {};
    if (restore_operation) {
      restore_receipt.operation_packet = pipeline.operation_packet;
      restore_receipt.typed_result = pipeline.typed_result;
      restore_receipt.issue_age = pipeline.issue_age;
      restore_receipt.issue_cycle = pipeline.issue_cycle;
      restore_receipt.result_ready_cycle = pipeline.result_ready_cycle;
      restore_receipt.capture_cycle = service_cycle;
      restore_receipt.producer_operation_seq =
          pipeline.operation_packet.target_operation_seq;
      restore_receipt.commit_epoch = commit_epoch;
      restore_receipt.target_operation_seq = target_operation_seq;
      restore_receipt.valid = 1;
      restore_receipt.operator_invocation_count =
          pipeline.operator_invocation_count;
      if (result_sink != NULL && result_sink->accept != NULL) {
        sink_status = result_sink->accept(
            &restore_receipt, &staged_timing, result_sink->context);
      }
    } else {
      enter_receipt.operation_packet = pipeline.operation_packet;
      enter_receipt.typed_input = pipeline.enter_input;
      enter_receipt.typed_result = pipeline.enter_result;
      enter_receipt.prepared_valid = pipeline.prepared_valid;
      enter_receipt.issue_age = pipeline.issue_age;
      enter_receipt.issue_cycle = pipeline.issue_cycle;
      enter_receipt.result_ready_cycle = pipeline.result_ready_cycle;
      enter_receipt.capture_cycle = service_cycle;
      enter_receipt.producer_operation_seq =
          pipeline.operation_packet.target_operation_seq;
      enter_receipt.commit_epoch = commit_epoch;
      enter_receipt.target_operation_seq = target_operation_seq;
      enter_receipt.valid = 1;
      enter_receipt.operator_invocation_count =
          pipeline.operator_invocation_count;
      const auto accept = result_sink == nullptr ? nullptr :
          domain_operation(pipeline.operation_packet.operation_kind) ? result_sink->accept_domain : result_sink->accept_enter;
      if (accept) sink_status = accept(&enter_receipt, &staged_timing, result_sink->context);
    }
    if (sink_status == kResultSinkBackpressure) {
        rtcore::replay_activity::add(rtcore::replay_activity::sink_wait);
      const uint64_t blocked_age =
          service_cycle - pipeline.result_ready_cycle;
      ++result->result_sink_backpressure_count;
      if (candidate_index == 0) {
        ++result->oldest_result_sink_backpressure_count;
      } else {
        ++result->younger_result_sink_backpressure_count;
      }
      if (blocked_age > result->max_result_sink_blocked_age) {
        result->max_result_sink_blocked_age = blocked_age;
      }
      older_backpressured = true;
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallResultSinkBackpressure);
      emit_attempt(
          pipeline.operation_packet.owner,
          pipeline.operation_packet.target_operation_seq, service_cycle,
          static_cast<uint16_t>(candidate_index),
          stall_attribution::kStageCapture,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonResultSinkCapacity);
      continue;
    }
    if (sink_status != kResultSinkAccepted) {
      record_packet_failure(
          result, kFailurePointCaptureKind,
          pipeline.operation_packet,
          pipeline.operator_invocation_count,
          restore_operation ? pipeline.typed_result.status
                            : pipeline.enter_result.status,
          restore_operation ? pipeline.typed_result.result_kind
                            : pipeline.enter_result.result_kind);
      return kStatusResultSinkRejected;
    }

    *timing_state = staged_timing;
    private139_result_order::note_grant(
        result_sink == NULL ? NULL : result_sink->result_order,
        candidate.request_binding.request_control_slot);
    last_grant = pmu_candidates[candidate_index];
    if (result_sink != NULL && result_sink->result_order != NULL)
      private139_arb_trace::grant(
          "F", result_sink->result_order->trace_owner_hw_sid,
          service_cycle, 0, last_grant);
    if (older_backpressured) {
      const uint64_t bypass_age =
          service_cycle - pipeline.result_ready_cycle;
      ++result->result_sink_bypass_capture_count;
      if (bypass_age > result->max_result_sink_bypass_age) {
        result->max_result_sink_bypass_age = bypass_age;
      }
    }
    if (restore_operation) {
      result->completed_restores[result->captured_restore_count] =
          restore_receipt;
      ++result->captured_restore_count;
    } else {
      result->completed_enters[result->captured_enter_count] =
          enter_receipt;
      ++result->captured_enter_count;
    }
    ++result->captured_result_count;
    rtcore::replay_activity::add(rtcore::replay_activity::captured);
    emit_attempt(
        pipeline.operation_packet.owner,
        pipeline.operation_packet.target_operation_seq, service_cycle,
        static_cast<uint16_t>(candidate_index),
        stall_attribution::kStageCapture,
        stall_attribution::kOutcomeProgress,
        stall_attribution::kActionCapture,
        stall_attribution::kReasonNone);
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_pipeline.erase(candidate.pipeline_index); }
    if (state->config.post_capacity) {
      // Conversion has consumed the typed numeric inputs/outputs. Retain only
      // routing/control provenance and the final payload in this same post.
      pipeline.enter_input = typed_instance::enter_input_v0();
      pipeline.enter_result = typed_instance::enter_result_v0();
      pipeline.prepared_valid = 0;
      pipeline.typed_result = typed_instance::restore_parent_result_v0();
      if(state->backend_events_enabled)state->post_events.erase(candidate.pipeline_index);
      state->posts[candidate.pipeline_index].forwarded = 1;
      state->posts[candidate.pipeline_index].forwarded_cycle = service_cycle;
    } else {
      pipeline = pipeline_entry_v0();
    }
    ++state->total_results_captured;
    ++captured;
  }
  if (captured >= capture_width &&
      last_grant.valid == 1 &&
      result_sink != NULL && result_sink->result_order != NULL &&
      private139_arb_trace::enabled()) {
    for (uint8_t index = 0; index < candidate_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
      const auto &loser = candidates[index];
      if (pmu_attempted[index] ||
          result_entry(*state, loser.pipeline_index).valid != 1) continue;
      private139_arb_trace::pair(
          "F", result_sink->result_order->trace_owner_hw_sid,
          service_cycle, 0, last_grant, pmu_candidates[index]);
    }
  }
  return kStatusOk;
}

status_kind issue_operations(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    const timing_driver::state_v0 &timing_state, uint64_t service_cycle,
    const result_sink_v0 *result_sink,
    cycle_result_v0 *result) {
  uint8_t issued_unit_mask = 0;
  for (unsigned issued = 0;
       issued < state->config.instance_issue_width; ++issued) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    fetch_target::operation_packet_v0 candidate = {};
    const status_kind select_status = state->preparing_reservation_id
        ? (fetch_target::peek_ready_instance_offer(*target_state,state->preparing_reservation_id,&candidate)==fetch_target::kStatusOk
              ? kStatusOk : kStatusQueueInvariant)
        : select_oldest_candidate(*target_state, result_sink, &candidate);
    if (select_status != kStatusOk) return select_status;
    if (candidate.valid == 0) return kStatusOk;
    const bool restore_operation =
        candidate.operation_kind ==
        fetch_target::kOperationInstanceRestoreParent;
    const bool enter_operation =
        (candidate.operation_kind == fetch_target::kOperationFetchTarget || domain_operation(candidate.operation_kind));
    if ((!restore_operation && !enter_operation) ||
        (restore_operation && !restore_packet_valid(candidate)) ||
        (enter_operation && !enter_packet_valid(candidate))) {
      record_packet_failure(
          result, kFailurePointIssuePacket, candidate, 0, 0, 0);
      return kStatusInvalidOperationPacket;
    }
    int pipeline_index = -1;
    int unit_index = -1;
    if (candidate.private139_input_reservation_valid != 0) {
      unit_index = candidate.private139_reserved_unit_id;
      if (unit_index < 0 || unit_index >= state->config.instance_unit_count ||
          candidate.private139_operand_due_cycle != service_cycle)
        return kStatusQueueInvariant;
      const private139_input_reservation_v0 &reservation =
          state->private139_input_reservations[unit_index];
      if (reservation.valid != 1 ||
          reservation.reservation_id != candidate.reservation_id ||
          reservation.operation_seq != candidate.target_operation_seq ||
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
      unit_index = find_available_unit(
          *state, service_cycle, issued_unit_mask);
    }
    if (pipeline_index < 0) {
      result->stall_mask = static_cast<uint8_t>(
          result->stall_mask | kStallPipelineFull);
      emit_attempt(
          candidate.owner, candidate.target_operation_seq, service_cycle,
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
          candidate.owner, candidate.target_operation_seq, service_cycle,
          static_cast<uint16_t>(issued),
          stall_attribution::kStageIssue,
          stall_attribution::kOutcomeStall,
          stall_attribution::kActionNone,
          stall_attribution::kReasonUnitBusy);
      return kStatusOk;
    }
    request_owner::lane_binding_v0 request_binding = {};
    if (!live_target_matches(timing_state, candidate,
                             &request_binding)) {
      return kStatusOwnerMismatch;
    }

    typed_instance::restore_parent_result_v0 restore_result = {};
    typed_instance::enter_input_v0 enter_input = {};
    typed_instance::enter_result_v0 enter_result = {};
    enter_evaluation_v1 evaluation = {};
    evaluation.latency = state->config.instance_latency;
    // The old parent-frame restore is not the approved Context-B Return path.
    // Keep it unavailable to this candidate until its input route is migrated.
    if (state->config.custom_compute && restore_operation)
      return kStatusInvalidOperationPacket;
    if (restore_operation) {
      typed_instance::restore_parent_input_v0 input = {};
      input.profile_id = typed_instance::kGenRtDerivedProfileId;
      input.operation_kind = typed_instance::kRestoreParent;
      input.parent_frame = candidate.parent_frame;
      restore_result = typed_instance::execute_restore_parent(input);
      if (!typed_instance::validate_restore_parent_result(
              input, restore_result)) {
        return kStatusOperatorFailed;
      }
    } else {
      const auto prepare = domain_operation(candidate.operation_kind) ? result_sink->prepare_domain : result_sink->prepare_enter;
      if (!prepare || (domain_operation(candidate.operation_kind) && !state->config.custom_compute))
        return kStatusInvalidOperationPacket;
      const result_sink_kind provider_status = prepare(&candidate, &enter_input, result_sink->context);
      if (provider_status == kResultSinkBackpressure) {
        if (result_sink->hold_enter_offer) state->preparing_reservation_id=candidate.reservation_id;
        result->stall_mask = static_cast<uint8_t>(
            result->stall_mask | kStallResultSinkBackpressure);
        emit_attempt(
            candidate.owner, candidate.target_operation_seq,
            service_cycle, static_cast<uint16_t>(issued),
            stall_attribution::kStageInputPrepare,
            stall_attribution::kOutcomeStall,
            stall_attribution::kActionNone,
            stall_attribution::kReasonInputProvider);
        return kStatusOk;
      }
      if (provider_status != kResultSinkAccepted) {
        return kStatusResultSinkRejected;
      }
      emit_attempt(
          candidate.owner, candidate.target_operation_seq, service_cycle,
          static_cast<uint16_t>(issued),
          stall_attribution::kStageInputPrepare,
          stall_attribution::kOutcomeProgress,
          stall_attribution::kActionInputPrepareAccept,
          stall_attribution::kReasonNone);
      if (state->config.custom_compute) {
        const auto evaluate = domain_operation(candidate.operation_kind) ? result_sink->evaluate_domain : result_sink->evaluate_enter;
        if (!evaluate ||
            !evaluate(enter_input, &evaluation, result_sink->context) ||
            !evaluation.latency || evaluation.latency > UINT64_MAX - service_cycle ||
            evaluation.prepared_valid > 1)
          return kStatusOperatorFailed;
        enter_result = evaluation.result;
        if ((enter_result.result_kind == typed_instance::kEnterResultBlasRoot ||
             enter_result.result_kind == typed_instance::kEnterResultPreparedRay) !=
            (evaluation.prepared_valid != 0)) return kStatusOperatorFailed;
      } else {
        enter_result = typed_instance::execute_enter(enter_input);
      }
      if (enter_result.status != typed_instance::kStatusOk) {
        return kStatusOperatorFailed;
      }
    }
    fetch_target::operation_packet_v0 popped = {};
    const auto pop_status=state->preparing_reservation_id
        ? fetch_target::pop_ready_instance_offer(target_state,state->preparing_reservation_id,&popped)
        : fetch_target::pop_ready_operation_kind(target_state,fetch_target::kTargetInstance,
              static_cast<fetch_target::operation_kind>(candidate.operation_kind),true,&popped);
    if (pop_status != fetch_target::kStatusOk ||
        std::memcmp(&candidate, &popped, sizeof(candidate)) != 0) {
      return kStatusQueueInvariant;
    }

    state->preparing_reservation_id=0;
    pipeline_entry_v0 &pipeline = state->pipeline[pipeline_index];
    if (candidate.private139_input_reservation_valid != 0) {
      state->private139_pipeline_reserved[pipeline_index] = 0;
      state->private139_input_reservations[unit_index] =
          private139_input_reservation_v0();
    }
    pipeline = pipeline_entry_v0();
    pipeline.operation_packet = popped;
    pipeline.enter_input = enter_input;
    pipeline.enter_result = enter_result;
    pipeline.prepared_valid = evaluation.prepared_valid;
    pipeline.typed_result = restore_result;
    pipeline.issue_age = state->next_issue_age++;
    pipeline.issue_cycle = service_cycle;
    pipeline.result_ready_cycle =
        service_cycle + evaluation.latency;
    pipeline.valid = 1;
    if (state->backend_events_enabled) {state->compute_events.insert(pipeline_index,pipeline.result_ready_cycle);++state->replay_revision;}
    if (state->replay_events_enabled) { ++state->replay_revision; state->replay_pipeline.insert(pipeline_index, pipeline.result_ready_cycle); }
    pipeline.unit_index = static_cast<uint8_t>(unit_index);
    pipeline.operator_invocation_count = 1;
    state->units[unit_index].next_issue_cycle =
        service_cycle + state->config.instance_initiation_interval;
    issued_unit_mask = static_cast<uint8_t>(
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

config_v0 candidate_profile_config() {
  config_v0 config = {};
  config.instance_unit_count = 2;
  config.instance_latency = 4;
  config.instance_initiation_interval = 1;
  config.instance_issue_width = 2;
  config.pipeline_capacity = 8;
  return config;
}

status_kind initialize(state_v0 *state, const config_v0 &config) {
  if (state == NULL) return kStatusInvalidArgument;
  if (!valid_config(config)) return kStatusInvalidConfiguration;
  *state = state_v0();
  state->config = config;
  state->backend_events_enabled = config.post_capacity && backend_v1::events::mode()!=rtcore::replay_events::off;
  state->replay_events_enabled = !rtcore::simulator_profile::backend_requires_cycle_service() && rtcore::replay_events::mode() !=
      rtcore::replay_events::off &&
      storage_path_gate::context480_private139_bringup_active() && !config.post_capacity;
  state->next_issue_age = 1;
  state->initialized = 1;
  return kStatusOk;
}

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t service_cycle,
    const result_sink_v0 *result_sink, cycle_result_v0 *result) {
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

  // A reserved Private139 input does not require Instance work until the
  // corresponding target slot becomes ready.  Preserve cycle accounting,
  // but avoid the capture, issue, and final occupancy scans when neither an
  // in-flight pipeline entry nor a ready Instance packet exists.
  bool active_entry = state->replay_pipeline.live;
  if (!state->replay_events_enabled || rtcore::replay_events::mode() == rtcore::replay_events::shadow) {
    active_entry = active_post_count(*state) != 0;
  for (unsigned index = 0; index < state->config.pipeline_capacity;
       ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state->pipeline[index].valid != 0) {
      active_entry = true;
      break;
    }
  }
    if (state->replay_events_enabled && active_entry != bool(state->replay_pipeline.live))
      rtcore::replay_events::fail("calendar_residency_shadow");
  }
  if (!active_entry) {
    fetch_target::operation_packet_v0 ready = {};
    if (fetch_target::peek_ready_operation(
            *target_state, fetch_target::kTargetInstance, &ready) ==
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
  status = capture_matured(state, timing_state, service_cycle, result_sink, result);
  if (status != kStatusOk) return status;
  handoff_compute_outputs(state, service_cycle, result);
  status = issue_operations(state, target_state, *timing_state,
                            service_cycle, result_sink, result);
  if (status != kStatusOk) return status;
  result->active_pipeline_entries = active_pipeline_count(*state);
  result->ready_instance_entries = fetch_target::ready_slot_count(
      *target_state, fetch_target::kTargetInstance);
  ++state->total_service_cycles;
  state->total_issued += result->issued_count;
  state->total_stall_unit_unavailable +=
      (result->stall_mask & kStallUnitUnavailable) != 0;
  state->total_stall_pipeline_full +=
      (result->stall_mask & kStallPipelineFull) != 0;
  state->total_stall_result_sink_backpressure +=
      (result->stall_mask & kStallResultSinkBackpressure) != 0;
  state->total_result_sink_attempts +=
      result->result_sink_attempt_count;
  state->total_result_sink_backpressure_attempts +=
      result->result_sink_backpressure_count;
  state->total_oldest_result_sink_backpressure_attempts +=
      result->oldest_result_sink_backpressure_count;
  state->total_younger_result_sink_backpressure_attempts +=
      result->younger_result_sink_backpressure_count;
  state->total_result_sink_bypass_captures +=
      result->result_sink_bypass_capture_count;
  state->total_result_sink_bypass_cycles +=
      result->result_sink_bypass_capture_count != 0;
  state->total_issue_width_limited +=
      result->issued_count == state->config.instance_issue_width &&
      result->ready_instance_entries != 0 &&
      (result->stall_mask & kStallUnitUnavailable) == 0;
  if (result->active_pipeline_entries >
      state->max_active_pipeline_entries) {
    state->max_active_pipeline_entries =
        result->active_pipeline_entries;
  }
  if (result->ready_instance_entries >
      state->max_ready_instance_entries) {
    state->max_ready_instance_entries =
        result->ready_instance_entries;
  }
  if (result->matured_candidate_count >
      state->max_matured_pipeline_entries) {
    state->max_matured_pipeline_entries =
        result->matured_candidate_count;
  }
  if (result->max_result_sink_blocked_age >
      state->max_result_sink_blocked_age) {
    state->max_result_sink_blocked_age =
        result->max_result_sink_blocked_age;
  }
  if (result->max_result_sink_bypass_age >
      state->max_result_sink_bypass_age) {
    state->max_result_sink_bypass_age =
        result->max_result_sink_bypass_age;
  }
  return kStatusOk;
}

uint8_t active_post_count(const state_v0 &state) {
  uint8_t count = 0;
  for (unsigned i = 0; i < state.config.post_capacity; ++i)
    count += state.posts[i].value.valid != 0;
  return count;
}

uint8_t active_pipeline_count(const state_v0 &state) {
  if (state.replay_events_enabled && rtcore::replay_events::mode() == rtcore::replay_events::on)
    return __builtin_popcountll(state.replay_pipeline.live);

  uint8_t count = 0;
  if (state.initialized != 1) return count;
  for (unsigned index = 0; index < state.config.pipeline_capacity; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    count += state.pipeline[index].valid != 0;
  }
  return count;
}

namespace {
bool post_owner_matches(const post_entry_v1 &post,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq) {
  const auto &packet = post.value.operation_packet;
  return post.value.valid && operation_seq != 0 &&
      packet.target_operation_seq == operation_seq &&
      packet.owner.owner_hw_sid == owner.owner_hw_sid &&
      packet.owner.request_identity == owner.request_identity &&
      packet.owner.generation == owner.generation;
}
}

bool store_shared_result(state_v0 *state,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    const private_state_352::image_v1 &image, const uint8_t *sectors,
    uint8_t count, uint8_t *slot) {
  if (!state || !state->initialized || !slot || !sectors || !count ||
      count > private_state_352::kSectorCount) return false;
  uint16_t mask = 0;
  for (uint8_t i = 0; i < count; ++i) {
    if (sectors[i] >= private_state_352::kSectorCount ||
        (mask & (1u << sectors[i]))) return false;
    mask |= 1u << sectors[i];
  }
  for (uint8_t i = 0; i < state->config.post_capacity; ++i) {
    auto &post = state->posts[i];
    if (!post_owner_matches(post, owner, operation_seq)) continue;
    if (post.forwarded || post.private_result_valid || post.shared_pending_mask) return false;
    // Built-in member assignment starts the trivial array union member
    // lifetime before copying bytes (also valid in the C++11 test build).
    post.shared_result[0] = 0;
    for (uint8_t j = 0; j < count; ++j)
      std::memcpy(post.shared_result + 32 * sectors[j], image.bytes + 32 * sectors[j], 32);
    post.shared_pending_mask = mask;
    *slot = i;
    state->total_shared_sectors_stored += count;
    return true;
  }
  return false;
}
const uint8_t *shared_result_sector(const state_v0 &state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    uint8_t sector) {
  if (!state.initialized || slot >= state.config.post_capacity ||
      sector >= private_state_352::kSectorCount) return NULL;
  const auto &post = state.posts[slot];
  if (!post_owner_matches(post, owner, operation_seq) || !post.forwarded ||
      !(post.shared_pending_mask & (1u << sector))) return NULL;
  return post.shared_result + 32 * sector;
}
bool capture_shared_sector(state_v0 *state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    uint8_t sector) {
  if (!state || !shared_result_sector(*state, slot, owner, operation_seq, sector)) return false;
  auto &post = state->posts[slot];
  std::memset(post.shared_result + 32 * sector, 0, 32);
  post.shared_pending_mask &= ~(1u << sector);
  ++state->total_shared_sectors_captured;
  return true;
}

bool store_private_result(state_v0 *state,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    const private_state_139::image_v1 &image, uint8_t *slot,
    bool prepared) {
  if (!state || !state->initialized || !slot) return false;
  for (uint8_t i = 0; i < state->config.post_capacity; ++i) {
    auto &post = state->posts[i];
    if (!post_owner_matches(post, owner, operation_seq)) continue;
    if (post.forwarded || post.private_result_valid || post.shared_pending_mask) return false;
    post.private_result = image;
    post.private_prepared_valid = prepared;
    post.private_result_valid = 1;
    *slot = i;
    ++state->total_private_results_stored;
    return true;
  }
  return false;
}
const private_state_139::image_v1 *private_result(const state_v0 &state,
    uint8_t slot, const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq) {
  if (!state.initialized || slot >= state.config.post_capacity) return NULL;
  const auto &post = state.posts[slot];
  if (!post_owner_matches(post, owner, operation_seq) ||
      !post.forwarded || !post.private_result_valid) return NULL;
  return &post.private_result;
}
bool private_prepared_result(
    const state_v0 &state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq) {
  if (!private_result(state, slot, owner, operation_seq) ||
      !state.posts[slot].private_prepared_valid) return false;
  return true;
}
bool capture_private_result(state_v0 *state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq) {
  if (!state || !private_result(*state, slot, owner, operation_seq)) return false;
  auto &post = state->posts[slot];
  post.private_result = private_state_139::image_v1();
  post.private_result_valid = 0;
  post.private_prepared_valid = 0;
  ++state->total_private_results_captured;
  return true;
}

bool reserve_private139_input(state_v0 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint8_t *unit_id, uint64_t eligibility_cycle) {
  if (state == NULL || unit_id == NULL || state->initialized != 1 ||
      reservation_id == 0 || operation_seq == 0 ||
      (due_cycle == 0 && eligibility_cycle == UINT64_MAX))
    return false;
  // A held prepare offer owns the Instance input selection until accepted.
  // A different SRAM response cannot consume a grant while that offer is held.
  if (state->preparing_reservation_id != 0 &&
      state->preparing_reservation_id != reservation_id) return false;
  if (eligibility_cycle == UINT64_MAX) eligibility_cycle = due_cycle;
  if (due_cycle != 0 && eligibility_cycle > due_cycle) return false;
  for (unsigned index = 0; index < state->config.instance_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    const private139_input_reservation_v0 &existing =
        state->private139_input_reservations[index];
    if (existing.valid != 0 && existing.reservation_id == reservation_id &&
        existing.operation_seq == operation_seq)
      return false;
  }
  const int pipeline = find_free_pipeline(*state, eligibility_cycle);
  if (pipeline < 0) return false;
  int selected = -1;
  for (unsigned index = 0; index < state->config.instance_unit_count; ++index) {
    rtcore::replay_activity::add(rtcore::replay_activity::loop_iterations);
    if (state->private139_input_reservations[index].valid == 0 &&
        state->units[index].next_issue_cycle <= eligibility_cycle) {
      selected = static_cast<int>(index);
      break;
    }
  }
  if (selected < 0) return false;
  private139_input_reservation_v0 reservation = {};
  reservation.reservation_id = reservation_id;
  reservation.operation_seq = operation_seq;
  reservation.due_cycle = due_cycle;
  reservation.pipeline_index = static_cast<uint8_t>(pipeline);
  reservation.valid = 1;
  state->private139_input_reservations[selected] = reservation;
  state->private139_pipeline_reserved[pipeline] = 1;
  *unit_id = static_cast<uint8_t>(selected);
  if (state->replay_events_enabled || state->backend_events_enabled) ++state->replay_revision;
  return true;
}

bool commit_private139_input(state_v0 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t unit_id) {
  if (!state || state->initialized != 1 || !due_cycle ||
      unit_id >= state->config.instance_unit_count) return false;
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
      unit_id >= state->config.instance_unit_count)
    return false;
  const private139_input_reservation_v0 reservation =
      state->private139_input_reservations[unit_id];
  if (reservation.valid != 1 ||
      reservation.reservation_id != reservation_id ||
      reservation.operation_seq != operation_seq ||
      reservation.due_cycle != due_cycle ||
      reservation.pipeline_index >= state->config.pipeline_capacity ||
      state->private139_pipeline_reserved[reservation.pipeline_index] != 1)
    return false;
  state->private139_pipeline_reserved[reservation.pipeline_index] = 0;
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

const char *failure_point_name(failure_point_kind failure_point) {
  switch (failure_point) {
    case kFailurePointCaptureKind: return "capture_kind";
    case kFailurePointCaptureRestore: return "capture_restore";
    case kFailurePointCaptureEnter: return "capture_enter";
    case kFailurePointIssuePacket: return "issue_packet";
    case kFailurePointNone: break;
  }
  return "none";
}

}  // namespace instance_timing
}  // namespace v05
}  // namespace rtcore
