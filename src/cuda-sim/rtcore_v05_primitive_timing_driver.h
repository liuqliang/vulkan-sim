#ifndef RTCORE_V05_PRIMITIVE_TIMING_DRIVER_H
#define RTCORE_V05_PRIMITIVE_TIMING_DRIVER_H

#include "rtcore_replay_events.h"
#include "rtcore_backend_v1_events.h"

#include <cstdint>

#include "rtcore_v05_functional_driver.h"
#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_private139_result_order.h"
#include "rtcore_v05_timing_driver.h"

namespace rtcore {
namespace v05 {
namespace primitive_timing {

static const uint8_t kMaxPrimitiveUnits = 16;
static const uint8_t kMaxPrimitivePipelineEntries = 64;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidConfiguration,
  kStatusCycleRegression,
  kStatusCounterExhausted,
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
  kStallResultSinkBackpressure = 1u << 1,
  kStallPipelineFull = 1u << 2,
};

enum unit_phase_kind : uint8_t {
  kUnitIdle = 0,
  kUnitExecutingLeaf = 1,
  kUnitOutputPending = 2,
};

struct config_v0 {
  uint8_t primitive_unit_count;
  uint8_t primitive_first_batch_latency;
  uint8_t primitive_batch_width;
  uint8_t primitive_batch_interval;
  uint8_t primitive_issue_width;
  uint8_t primitive_initiation_interval;
  uint8_t pipeline_capacity;
  uint8_t elastic_pipeline;
  uint8_t physical_payload_kind; // M: 0 legacy, otherwise independent Triangle/Procedural instance.
  uint8_t post_capacity; // M: 0 compatibility; candidate 1, configurable up to 2.
  uint8_t custom_compute; // M: explicit numerical candidate, Triangle only.
  uint8_t full_pipeline; // M: bounded II=1 elastic Triangle, explicit opt-in.
};

struct unit_state_v0 {
  fetch_target::operation_packet_v0 operation_packet;
  typed_primitive::route_input_v0 typed_input;
  typed_primitive::route_result_v0 typed_result;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint64_t next_issue_cycle;
  uint8_t phase;
  uint8_t operator_invocation_count;
  uint8_t reserved_zero[6];
};

struct private139_input_reservation_v0 {
  uint64_t reservation_id;
  uint64_t due_cycle;
  uint32_t operation_seq;
  uint8_t pipeline_index;
  uint8_t valid;
  uint8_t reserved_zero[2];
};

struct pipeline_entry_v0 {
  fetch_target::operation_packet_v0 operation_packet;
  typed_primitive::route_input_v0 typed_input;
  typed_primitive::route_result_v0 typed_result;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint8_t valid;
  uint8_t unit_index;
  uint8_t operator_invocation_count;
  uint8_t reserved_zero[5];
};

// Dedicated terminal post registers; no additional result queue follows these.
// M bounded serialization carrier; 28 is the existing RC logical write limit.
// Actual H field packing is profile/branch-specific, not sizeof this structure.
static const unsigned kMaxFinalFragments = 28;
struct post_entry_v1 {
  pipeline_entry_v0 value;
  private_state_139::image_v1 private_result;
  uint8_t memory_result[kMaxFinalFragments][32];
  uint32_t memory_pending_mask;
  uint8_t private_result_valid;
  uint64_t ready_cycle;       // M: one-cycle conversion.
  uint64_t forwarded_cycle;   // M: control registration is not data capture.
  uint64_t released_cycle;    // M: next-cycle reuse.
  uint8_t used;
  uint8_t forwarded;          // H: RC owns remaining action control.
};

struct completed_receipt_v0 {
  fetch_target::operation_packet_v0 operation_packet;
  typed_primitive::route_input_v0 typed_input;
  typed_primitive::route_result_v0 typed_result;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint64_t capture_cycle;
  uint32_t producer_operation_seq;
  uint32_t commit_epoch;
  uint32_t target_operation_seq;
  uint8_t valid;
  uint8_t operator_invocation_count;
  uint8_t unit_index;
  uint8_t reserved_zero[5];
};

enum result_sink_kind : uint8_t {
  kResultSinkAccepted = 0,
  kResultSinkBackpressure = 1,
  kResultSinkRejected = 2,
};

typedef result_sink_kind (*result_sink_accept_fn)(
    completed_receipt_v0 *receipt,
    timing_driver::state_v0 *staged_timing_state, void *context);

typedef bool (*payload_captured_fn)(
    const private_frontier::owner_binding_v0 &, uint32_t operation_seq,
    uint64_t *last_capture_cycle, void *context);

struct result_sink_v0 {
  result_sink_accept_fn accept;
  void *context;
  private139_result_order::order_v0 *result_order;
  payload_captured_fn payload_captured;
  // Pure evaluation, returning component latency; may serve multiple owners. The
  // callback obtains paired preparation by the packet's existing owner binding.
  bool (*evaluate)(const fetch_target::operation_packet_v0 &,
                   const typed_primitive::route_input_v0 &,
                   typed_primitive::route_result_v0 *, uint64_t *, void *);

};

struct cycle_result_v0 {
  completed_receipt_v0 completed[kMaxPrimitiveUnits];
  uint8_t issued_count;
  uint8_t captured_result_count;
  uint8_t stall_mask;
  uint8_t active_unit_count;
  uint8_t executing_unit_count;
  uint8_t output_pending_count;
  uint8_t ready_primitive_entries;
  uint8_t typed_operator_status;
};

struct state_v0 {
  // M: host scheduling metadata, copied with speculative/staged state.
  uint8_t replay_events_enabled;
  uint8_t backend_events_enabled; // M only, independent of legacy retry caches.
  backend_v1::events::index compute_events, post_events;
  uint64_t replay_revision;
  mutable rtcore::replay_events::due_calendar replay_pipeline;

  config_v0 config;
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
  uint8_t max_active_unit_count;
  uint8_t max_executing_unit_count;
  uint8_t max_output_pending_count;
  uint8_t max_ready_primitive_entries;
  uint8_t initialized;
  uint8_t last_service_cycle_valid;
  uint8_t reserved_zero[2];
  unit_state_v0 units[kMaxPrimitiveUnits];
  private139_input_reservation_v0
      private139_input_reservations[kMaxPrimitiveUnits];
  uint8_t private139_pipeline_reserved[kMaxPrimitivePipelineEntries];
  pipeline_entry_v0 pipeline[kMaxPrimitivePipelineEntries];
  post_entry_v1 posts[2];
  uint64_t compute_released_cycle; // M: single-position reuse guard (not full_pipeline).
  uint8_t compute_used;
  uint64_t total_private_stored;
  uint64_t total_private_captured;
  uint64_t total_memory_stored;
  uint64_t total_memory_captured;
  uint64_t total_post_handoffs; // O, actual handshakes.
  uint64_t total_post_releases;
  uint64_t total_post_blocked_cycles;
  uint8_t max_active_posts;
};

uint8_t active_post_count(const state_v0 &state);

// V owner checks are separate from the H local slot/fragment selectors.
bool store_final_result(state_v0 *, const private_frontier::owner_binding_v0 &, uint32_t,
    const private_state_139::image_v1 *, const uint8_t (*)[32], uint8_t count, uint8_t *slot);
const private_state_139::image_v1 *private_result(const state_v0 &, uint8_t slot,
    const private_frontier::owner_binding_v0 &, uint32_t);
bool capture_private_result(state_v0 *, uint8_t slot,
    const private_frontier::owner_binding_v0 &, uint32_t);
const uint8_t *memory_result(const state_v0 &, uint8_t slot,
    const private_frontier::owner_binding_v0 &, uint32_t, uint8_t fragment);
bool capture_memory_result(state_v0 *, uint8_t slot,
    const private_frontier::owner_binding_v0 &, uint32_t, uint8_t fragment);

config_v0 candidate_profile_config();
// Configure one physical II=1 Triangle pipeline with latency-sized credits.
// Returns false rather than truncating the current 64-entry implementation limit.
bool configure_full_pipeline(config_v0 *, unsigned latency);

status_kind initialize(state_v0 *state, const config_v0 &config);

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t service_cycle,
    const result_sink_v0 *result_sink, cycle_result_v0 *result,
    bool test_issue_refused = false); // M/V: bounded test receiver refusal only.

uint8_t active_unit_count(const state_v0 &state);
uint8_t executing_unit_count(const state_v0 &state);
uint8_t output_pending_count(const state_v0 &state);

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

}  // namespace primitive_timing
}  // namespace v05
}  // namespace rtcore

#endif
