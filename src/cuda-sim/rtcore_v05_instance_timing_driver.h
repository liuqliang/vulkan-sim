#ifndef RTCORE_V05_INSTANCE_TIMING_DRIVER_H
#define RTCORE_V05_INSTANCE_TIMING_DRIVER_H

#include "rtcore_replay_events.h"
#include "rtcore_backend_v1_events.h"

#include <cstdint>

#include "rtcore_v05_fetch_target_queue.h"
#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_private139_result_order.h"
#include "rtcore_v05_timing_driver.h"
#include "rtcore_v05_typed_instance_kernel.h"

namespace rtcore {
namespace v05 {
namespace instance_timing {

static const uint8_t kMaxInstanceUnits = 8;
static const uint8_t kMaxPipelineEntries = 32;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidConfiguration,
  kStatusCycleRegression,
  kStatusInvalidOperationPacket,
  kStatusOwnerMismatch,
  kStatusOperatorFailed,
  kStatusTimingControlRejected,
  kStatusQueueInvariant,
  kStatusResultSinkRejected,
};

enum stall_bit : uint8_t {
  kStallNone = 0,
  kStallUnitUnavailable = 1u << 0,
  kStallPipelineFull = 1u << 1,
  kStallResultSinkBackpressure = 1u << 2,
};

enum failure_point_kind : uint8_t {
  kFailurePointNone = 0,
  kFailurePointCaptureKind,
  kFailurePointCaptureRestore,
  kFailurePointCaptureEnter,
  kFailurePointIssuePacket,
};

struct config_v0 {
  uint8_t instance_unit_count;
  uint8_t instance_latency;
  uint8_t instance_initiation_interval;
  uint8_t instance_issue_width;
  uint8_t pipeline_capacity;
  uint8_t post_capacity;  // M: topology selector; 0 old, 1 candidate, max 2.
  uint8_t custom_compute; // M: opt-in isolated-operation Custom evaluator.
  uint8_t reserved_zero[1];
};

struct unit_state_v0 {
  uint64_t next_issue_cycle;
};

struct private139_input_reservation_v0 {
  uint64_t reservation_id;
  uint64_t due_cycle;
  uint32_t operation_seq;
  uint8_t pipeline_index;
  uint8_t valid;
  uint8_t reserved_zero[2];
};

// M latency comes from stepping the component FSM, not a configured constant.
// H output is the existing ray fields plus the approved 72-bit companion.
struct enter_evaluation_v1 {
  typed_instance::enter_result_v0 result;
  private_state_139::prepared_ray_v1 prepared;
  uint64_t latency;
  uint8_t prepared_valid;
};
typedef bool (*enter_evaluate_fn)(const typed_instance::enter_input_v0 &input,
                                enter_evaluation_v1 *output, void *context);

struct pipeline_entry_v0 {
  fetch_target::operation_packet_v0 operation_packet;
  typed_instance::enter_input_v0 enter_input;
  typed_instance::enter_result_v0 enter_result;
  private_state_139::prepared_ray_v1 prepared;
  uint8_t prepared_valid;
  typed_instance::restore_parent_result_v0 typed_result;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint8_t valid;
  uint8_t unit_index;
  uint8_t operator_invocation_count;
  uint8_t reserved_zero[5];
};

struct completed_enter_receipt_v0 {
  fetch_target::operation_packet_v0 operation_packet;
  typed_instance::enter_input_v0 typed_input;
  typed_instance::enter_result_v0 typed_result;
  private_state_139::prepared_ray_v1 prepared;
  uint8_t prepared_valid;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint64_t capture_cycle;
  uint32_t producer_operation_seq;
  uint32_t commit_epoch;
  uint32_t target_operation_seq;
  uint8_t valid;
  uint8_t operator_invocation_count;
  uint8_t reserved_zero[6];
};

// Local post converts typed compute data into a final masked Private139 or
// Shared352 payload. RC/descriptors retain control and source selectors only.
// C++ typed carriers are not hardware bit counts; dead numeric fields are
// cleared on conversion and profile payload storage is mutually exclusive.
struct post_entry_v1 {
  pipeline_entry_v0 value;
  // H: final masked Private delta. Typed compute fields are dead after
  // conversion; software keeps separate carrier types, not separate credits.
  union { // Mutually exclusive storage profiles reuse the same final carrier.
    private_state_139::image_v1 private_result;
    uint8_t shared_result[private_state_352::kSlotBytes];
  };
  uint8_t private_result_valid;
  // H: paired Custom preparation in the same post result, not a new holder.
  private_state_139::prepared_ray_v1 private_prepared;
  uint8_t private_prepared_valid;
  uint16_t shared_pending_mask;
  uint64_t ready_cycle;       // M: one-cycle local conversion.
  uint64_t forwarded_cycle;   // M: do not release on registration's cycle.
  uint64_t released_cycle;    // M: freed position is reusable next cycle.
  uint8_t used;               // M: distinguishes never-used from cycle-zero free.
  uint8_t forwarded;          // H: RC has saved control/consumer obligations.
};

struct completed_restore_receipt_v0 {
  fetch_target::operation_packet_v0 operation_packet;
  typed_instance::restore_parent_result_v0 typed_result;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint64_t capture_cycle;
  uint32_t producer_operation_seq;
  uint32_t commit_epoch;
  uint32_t target_operation_seq;
  uint8_t valid;
  uint8_t operator_invocation_count;
  uint8_t reserved_zero[6];
};

enum result_sink_kind : uint8_t {
  kResultSinkAccepted = 0,
  kResultSinkBackpressure = 1,
  kResultSinkRejected = 2,
};

typedef result_sink_kind (*result_sink_accept_fn)(
    completed_restore_receipt_v0 *restore,
    timing_driver::state_v0 *staged_timing_state, void *context);

typedef result_sink_kind (*enter_input_prepare_fn)(
    const fetch_target::operation_packet_v0 *operation_packet,
    typed_instance::enter_input_v0 *input, void *context);

typedef result_sink_kind (*enter_result_sink_accept_fn)(
    completed_enter_receipt_v0 *enter,
    timing_driver::state_v0 *staged_timing_state, void *context);

typedef bool (*payload_captured_fn)(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq, uint64_t *last_capture_cycle, void *context);

struct result_sink_v0 {
  bool (*known_wait)(const private_frontier::owner_binding_v0 &owner,
                     uint32_t operation_seq, uint64_t cycle, bool account);
  result_sink_accept_fn accept;
  enter_input_prepare_fn prepare_enter;
  enter_result_sink_accept_fn accept_enter;
  void *context;
  private139_result_order::order_v0 *result_order;
  payload_captured_fn payload_captured;
  bool hold_enter_offer; // Provider owns an asynchronous input transaction.
  // M pure evaluation hook: no memory, RC, owner or scheduler mutation. The
  // driver retains the sole compute credit until the timed post handoff.
  enter_evaluate_fn evaluate_enter;
  // Initialize/Return consume the same queue, compute, post and RC lifetimes.
  enter_input_prepare_fn prepare_domain;
  enter_result_sink_accept_fn accept_domain;
  enter_evaluate_fn evaluate_domain;

};

struct cycle_result_v0 {
  completed_restore_receipt_v0 completed_restores[kMaxInstanceUnits];
  completed_enter_receipt_v0 completed_enters[kMaxInstanceUnits];
  uint8_t issued_count;
  uint8_t captured_result_count;
  uint8_t captured_restore_count;
  uint8_t captured_enter_count;
  uint8_t stall_mask;
  uint8_t active_pipeline_entries;
  uint8_t ready_instance_entries;
  uint8_t failure_point;
  uint8_t failure_packet_valid;
  uint8_t failure_target_kind;
  uint8_t failure_operation_kind;
  uint8_t failure_operator_invocation_count;
  uint8_t failure_typed_status;
  uint8_t failure_typed_result_kind;
  uint8_t reserved_zero[2];
  uint32_t failure_operation_seq;
  uint32_t failure_producer_operation_seq;
  uint32_t failure_producer_commit_epoch;
  uint64_t max_result_sink_blocked_age;
  uint64_t max_result_sink_bypass_age;
  uint8_t matured_candidate_count;
  uint8_t result_sink_attempt_count;
  uint8_t result_sink_backpressure_count;
  uint8_t oldest_result_sink_backpressure_count;
  uint8_t younger_result_sink_backpressure_count;
  uint8_t result_sink_bypass_capture_count;
  uint8_t reserved_arbitration_zero[2];
};

struct state_v0 {
  // M: host scheduling metadata, copied with speculative/staged state.
  uint8_t replay_events_enabled;
  uint8_t backend_events_enabled; // M only, independent of legacy retry caches.
  backend_v1::events::index compute_events, post_events;
  uint64_t replay_revision;
  mutable uint64_t replay_validated_revision;
  mutable uint8_t replay_validation_valid;
  mutable rtcore::replay_events::due_calendar replay_pipeline;

  config_v0 config;
  // Existing reservation identity is V/M, not a new H generation/tag.
  // H stable provider offer is valid + original input index (8 slots: 3 bits).
  uint64_t preparing_reservation_id;
  uint64_t next_issue_age;
  uint64_t last_service_cycle;
  uint64_t total_operator_invocations;
  uint64_t total_results_captured;
  uint64_t total_service_cycles;
  uint64_t total_issued;
  uint64_t total_stall_unit_unavailable;
  uint64_t total_stall_pipeline_full;
  uint64_t total_stall_result_sink_backpressure;
  uint64_t total_issue_width_limited;
  uint64_t total_result_sink_attempts;
  uint64_t total_result_sink_backpressure_attempts;
  uint64_t total_oldest_result_sink_backpressure_attempts;
  uint64_t total_younger_result_sink_backpressure_attempts;
  uint64_t total_result_sink_bypass_captures;
  uint64_t total_result_sink_bypass_cycles;
  uint64_t max_result_sink_blocked_age;
  uint64_t max_result_sink_bypass_age;
  uint8_t max_active_pipeline_entries;
  uint8_t max_ready_instance_entries;
  uint8_t max_matured_pipeline_entries;
  uint8_t initialized;
  uint8_t last_service_cycle_valid;
  uint8_t reserved_zero[3];
  unit_state_v0 units[kMaxInstanceUnits];
  private139_input_reservation_v0
      private139_input_reservations[kMaxInstanceUnits];
  uint8_t private139_pipeline_reserved[kMaxPipelineEntries];
  pipeline_entry_v0 pipeline[kMaxPipelineEntries];
  post_entry_v1 posts[2];
  uint64_t compute_released_cycle[kMaxPipelineEntries];
  uint8_t compute_used[kMaxPipelineEntries];
  // O: post handoff/release conservation. Not hardware PMU qualification.
  uint64_t total_shared_sectors_stored;
  uint64_t total_shared_sectors_captured;
  uint64_t total_private_results_stored;
  uint64_t total_private_results_captured;
  uint64_t total_post_handoffs;
  uint64_t total_post_releases;
  uint64_t total_post_blocked_cycles;
  uint8_t max_active_posts;
};

config_v0 candidate_profile_config();

status_kind initialize(state_v0 *state, const config_v0 &config);

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t service_cycle,
    const result_sink_v0 *result_sink, cycle_result_v0 *result);

uint8_t active_pipeline_count(const state_v0 &state);
uint8_t active_post_count(const state_v0 &state);

// Bounded local final storage. Owner/operation comparisons are software
// validation; the physical route is the producer's post-slot selector.
bool store_shared_result(state_v0 *state,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    const private_state_352::image_v1 &image, const uint8_t *sectors,
    uint8_t count, uint8_t *slot);
const uint8_t *shared_result_sector(const state_v0 &state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    uint8_t sector);
bool capture_shared_sector(state_v0 *state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    uint8_t sector);

bool store_private_result(state_v0 *state,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    const private_state_139::image_v1 &image, uint8_t *slot,
    const private_state_139::prepared_ray_v1 *prepared = nullptr);
const private_state_139::prepared_ray_v1 *private_prepared_result(
    const state_v0 &state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq);
const private_state_139::image_v1 *private_result(const state_v0 &state,
    uint8_t slot, const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq);
bool capture_private_result(state_v0 *state, uint8_t slot,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq);

bool reserve_private139_input(state_v0 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint8_t *unit_id,
                              uint64_t eligibility_cycle = UINT64_MAX);
// eligibility_cycle is the selection edge; due_cycle is the reserved response edge.
// The default preserves compatibility callers, not candidate early issue.
// due_cycle==0 with an explicit eligibility edge reserves a stable Private
// offer before SRAM acceptance. Only acceptance may commit the response edge.
bool commit_private139_input(state_v0 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t unit_id);
bool cancel_private139_input(state_v0 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t unit_id);

const char *status_name(status_kind status);
const char *failure_point_name(failure_point_kind failure_point);

}  // namespace instance_timing
}  // namespace v05
}  // namespace rtcore

#endif
