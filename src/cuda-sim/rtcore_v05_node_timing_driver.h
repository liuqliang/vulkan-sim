#ifndef RTCORE_V05_NODE_TIMING_DRIVER_H
#define RTCORE_V05_NODE_TIMING_DRIVER_H

#include "rtcore_replay_events.h"

#include <cstddef>
#include <cstdint>

#include "rtcore_v05_functional_driver.h"
#include "rtcore_backend_v1_node_schedule.h"
#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_private139_result_order.h"
#include "rtcore_v05_timing_driver.h"

namespace rtcore {
namespace v05 {
namespace node_timing {

static const uint8_t kMaxNodeUnits = 32;
static const uint8_t kMaxNodePipelineEntries = 64;
static const uint8_t kMaxResultCommitEntries = 64;
static const uint8_t kMaxCycleRouteReceipts = 64;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidConfiguration,
  kStatusCycleRegression,
  kStatusInvalidOperationPacket,
  kStatusOwnerMismatch,
  kStatusOperatorFailed,
  kStatusResultIdentityMismatch,
  kStatusSemanticApplyFailed,
  kStatusTimingControlRejected,
  kStatusQueueInvariant,
  kStatusRouteSinkRejected,
};

enum stall_bit : uint8_t {
  kStallNone = 0,
  kStallNodeUnitUnavailable = 1u << 0,
  kStallNodePipelineFull = 1u << 1,
  kStallResultCommitFull = 1u << 2,
  kStallResultCommitNotAccepted = 1u << 3,
  kStallRouteSinkBackpressure = 1u << 4,
};

struct config_v0 {
  uint8_t node_unit_count;
  uint8_t node_latency;
  uint8_t node_initiation_interval;
  uint8_t node_issue_width;
  uint8_t result_commit_capacity;
  uint8_t result_commit_width;
  uint8_t pipeline_capacity;
  uint8_t reserved_zero;
  // Zero preserves the historical independent pipeline/result capacities.
  uint8_t operation_credit_capacity;
  uint8_t return_restore_latency;
  uint8_t shared_backend_schedule; // M: default-off candidate topology.
  uint8_t retain_final_payload;
  uint8_t custom_compute; // M: actual multi-owner numeric handshakes.
};

struct result_identity_envelope_v0 {
  private_frontier::owner_binding_v0 owner;
  uint64_t reservation_id;
  uint32_t target_operation_seq;
  uint32_t slot_generation;
  uint8_t private_storage_profile;
  uint8_t reserved_zero[3];
};

struct node_unit_state_v0 {
  uint64_t next_issue_cycle;
};

struct private139_input_reservation_v0 {
  uint64_t reservation_id;
  uint64_t due_cycle;
  uint32_t operation_seq;
  uint8_t pipeline_index;
  uint8_t result_index;
  uint8_t valid;
  uint8_t reserved_zero;
};

struct node_pipeline_entry_v0 {
  fetch_target::operation_packet_v0 operation_packet;
  typed_node::route_result_v0 typed_result;
  result_identity_envelope_v0 result_identity;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint8_t valid;
  uint8_t unit_index;
  uint8_t operator_invocation_count;
  uint8_t private139_reserved_result_index;
  uint8_t private139_result_reserved;
  uint8_t reserved_zero[3];
};

struct result_commit_entry_v0 {
  result_identity_envelope_v0 result_identity;
  result_semantic::node_commit_plan_v0 semantic_plan;
  typed_node::ray_policy_v0 ray_policy;
  fetch_target::target_reference_v0 current_target_reference;
  typed_blas::as_decode_context_v0 current_decode_context;
  short_stack::entry_v0 pending_parent_resume;
  uint64_t issue_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint64_t capture_cycle;
  uint32_t commit_epoch;
  uint32_t current_traversal_bound_bits;
  uint8_t valid;
  uint8_t operator_invocation_count;
  uint8_t pending_parent_resume_valid;
  uint8_t reserved_zero[1];
};

struct committed_route_receipt_v0 {
  result_identity_envelope_v0 result_identity;
  typed_node::route_result_v0 typed_result;
  result_semantic::node_commit_plan_v0 semantic_plan;
  typed_node::ray_policy_v0 ray_policy;
  fetch_target::target_reference_v0 current_target_reference;
  typed_blas::as_decode_context_v0 current_decode_context;
  short_stack::entry_v0 pending_parent_resume;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint64_t capture_cycle;
  uint64_t commit_cycle;
  uint32_t commit_epoch;
  uint32_t current_traversal_bound_bits;
  uint32_t next_target_operation_seq;
  uint8_t valid;
  uint8_t operator_invocation_count;
  uint8_t next_target_kind;
  uint8_t next_target_materialized;
  uint8_t pending_parent_resume_valid;
};

enum route_sink_result_kind : uint8_t {
  kRouteSinkAccepted = 0,
  kRouteSinkBackpressure = 1,
  kRouteSinkRejected = 2,
};

enum materialized_route_target_kind : uint8_t {
  kMaterializedRouteTargetInvalid = 0,
  kMaterializedRouteTargetStackOperation = 4,
};

typedef route_sink_result_kind (*route_sink_accept_fn)(
    committed_route_receipt_v0 *route,
    timing_driver::state_v0 *staged_timing_state, void *context);

struct route_sink_v0 {
  bool (*known_wait)(const private_frontier::owner_binding_v0 &owner,
                     uint32_t operation_seq, uint64_t cycle, bool account);
  route_sink_accept_fn accept;
  void *context;
  private139_result_order::order_v0 *result_order;
  bool (*payload_captured)(const private_frontier::owner_binding_v0 &, uint32_t, uint64_t *, void *);
  // Optional input collector. Backpressure delays Final, not Numeric/Prep.
  route_sink_result_kind (*prepare_final)(const fetch_target::operation_packet_v0 &, void *);
  bool (*numeric_step)(uint64_t cycle, uint8_t *completed,
                       typed_node::route_result_v0 results[3], void *);
  bool (*numeric_start)(unsigned slot, const fetch_target::operation_packet_v0 &, void *);

};

struct cycle_result_v0 {
  committed_route_receipt_v0
      committed_routes[kMaxCycleRouteReceipts];
  uint8_t issued_count;
  uint8_t captured_result_count;
  uint8_t committed_route_count;
  uint8_t stall_mask;
  uint8_t active_pipeline_entries;
  uint8_t active_result_entries;
  uint8_t ready_node_entries;
  uint8_t reserved_zero;
};

static const uint8_t kMaxFinalFragments = 28;
// M serialization carrier for a shared position in its final phase, NOT an
// additional queue or a hardware bit-packing decision. H masks identify still
// needed fields; source binding is the existing result_identity (V checks).
struct final_payload_v1 {
  private_state_139::image_v1 private_result;
  uint8_t memory_result[kMaxFinalFragments][32];
  uint32_t memory_pending_mask;
  uint64_t forwarded_cycle; // M
  uint8_t private_valid, prepared, forwarded;
};

// Simulator-only observation of the earliest cycle at which the current
// Node pipeline/result state can advance without an external wakeup. This is
// validation/model metadata, not an RTcore packet or hardware-visible field.
struct event_frontier_v0 {
  uint64_t next_due_cycle;
  uint8_t valid;
  uint8_t next_due_valid;
  uint8_t active_pipeline_entries;
  uint8_t active_result_entries;
  uint8_t reserved_zero[4];
};

struct state_v0 {
  // M: host scheduling metadata, copied with speculative/staged state.
  uint8_t replay_events_enabled;
  uint64_t replay_revision;
  mutable rtcore::replay_events::due_calendar replay_pipeline;
  mutable rtcore::replay_events::due_calendar replay_results;

  config_v0 config;
  rtcore::backend_v1::node_schedule shared_schedule;
  final_payload_v1 final_payloads[3];
  uint64_t total_payload_releases, total_private_stored, total_private_captured;
  uint64_t total_memory_stored, total_memory_captured;
  uint64_t next_issue_age;
  uint64_t last_service_cycle;
  uint64_t total_operator_invocations;
  uint64_t total_routes_committed;
  uint64_t total_service_cycles;
  uint64_t total_issued;
  uint64_t total_results_captured;
  uint64_t total_stall_unit_unavailable;
  uint64_t total_stall_pipeline_full;
  uint64_t total_stall_result_commit_full;
  uint64_t total_stall_result_commit_not_accepted;
  uint64_t total_stall_route_sink_backpressure;
  uint64_t total_issue_width_limited;
  uint64_t total_result_width_limited;
  uint8_t max_active_pipeline_entries;
  uint8_t max_active_result_entries;
  uint8_t max_ready_node_entries;
  uint8_t initialized;
  uint8_t last_service_cycle_valid;
  uint8_t reserved_zero[3];
  node_unit_state_v0 node_units[kMaxNodeUnits];
  private139_input_reservation_v0
      private139_input_reservations[kMaxNodeUnits];
  // H: RTL held prepare input selector/valid and 2-bit work index.
  // V: existing operation identity below represents that protected input.
  uint64_t private139_prepare_id;
  uint32_t private139_prepare_seq;
  uint8_t private139_prepare_valid, private139_prepare_work;
  uint8_t private139_pipeline_reserved[kMaxNodePipelineEntries];
  uint8_t private139_result_reserved[kMaxResultCommitEntries];
  node_pipeline_entry_v0
      node_pipeline[kMaxNodePipelineEntries];
  result_commit_entry_v0
      result_commits[kMaxResultCommitEntries];
};

static_assert(sizeof(result_commit_entry_v0) <= 448,
              "Node Result Commit entry exceeds candidate 448-byte profile");

// M/V read-only projection of a held result, sharing actual receipt preparation.
status_kind peek_result_receipt(const state_v0 &, unsigned index,
    const timing_driver::state_v0 &, uint64_t cycle, committed_route_receipt_v0 *);

bool store_final_result(state_v0 *, const private_frontier::owner_binding_v0 &, uint32_t,
    const private_state_139::image_v1 *, const uint8_t (*)[32], uint8_t, uint8_t *);
const private_state_139::image_v1 *private_result(const state_v0 &, uint8_t,
    const private_frontier::owner_binding_v0 &, uint32_t);
bool capture_private_result(state_v0 *, uint8_t, const private_frontier::owner_binding_v0 &, uint32_t);
const uint8_t *memory_result(const state_v0 &, uint8_t,
    const private_frontier::owner_binding_v0 &, uint32_t, uint8_t);
bool capture_memory_result(state_v0 *, uint8_t, const private_frontier::owner_binding_v0 &, uint32_t, uint8_t);

uint8_t occupied_operation_credits(const state_v0 &state);

config_v0 candidate_profile_config();

status_kind initialize(state_v0 *state, const config_v0 &config);

bool validate_result_identity(
    const result_identity_envelope_v0 &identity,
    const fetch_target::operation_packet_v0 &packet);

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t service_cycle,
    bool result_commit_accepts, cycle_result_v0 *result);

status_kind service_cycle(
    state_v0 *state, fetch_target::engine_state_v0 *target_state,
    timing_driver::state_v0 *timing_state, uint64_t service_cycle,
    bool result_commit_accepts, const route_sink_v0 *route_sink,
    cycle_result_v0 *result);

uint8_t active_pipeline_count(const state_v0 &state);
uint8_t active_result_count(const state_v0 &state);

bool prepare_private139_input(state_v0 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint64_t grant_cycle = uint64_t(-1));
bool cancel_private139_prepare(state_v0 *state, uint64_t reservation_id,
                               uint32_t operation_seq);
status_kind observe_event_frontier(const state_v0 &state,
                                   uint64_t completed_service_cycle,
                                   event_frontier_v0 *frontier);

bool reserve_private139_input(state_v0 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint8_t *unit_id, uint64_t grant_cycle = uint64_t(-1));
bool cancel_private139_input(state_v0 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t unit_id, uint64_t service_cycle = uint64_t(-1));

const char *status_name(status_kind status);

}  // namespace node_timing
}  // namespace v05
}  // namespace rtcore

#endif
