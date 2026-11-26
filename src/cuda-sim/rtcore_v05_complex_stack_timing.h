#ifndef RTCORE_V05_COMPLEX_STACK_TIMING_H
#define RTCORE_V05_COMPLEX_STACK_TIMING_H

#include "rtcore_replay_events.h"
#include "rtcore_backend_v1_events.h"

#include <cstdint>
#include "rtcore_v05_private_state_139_codec.h"

namespace rtcore {
namespace v05 {
namespace complex_stack_timing {

static const uint8_t kMaxUnits = 8;
static const uint8_t kMaxOperations = 32;

enum operation_kind : uint8_t {
  kOperationInvalid = 0,
  kOperationNodeMultiChild,
  kOperationInstanceEnter,
  kOperationFrontierControl,
  kOperationShaderResume,
  kOperationCount,
};

enum phase_kind : uint8_t {
  kPhaseInvalid = 0,
  kPhaseReserved,
  kPhaseIssued,
  kPhaseResultReady,
};

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidConfiguration,
  kStatusCycleRegression,
  kStatusOperationCapacity,
  kStatusInputBandwidth,
  kStatusDuplicateReservation,
  kStatusReservationNotFound,
  kStatusOperandsAlreadyReady,
  kStatusResultNotReady,
};

struct config_v1 {
  uint8_t operation_capacity;
  uint8_t unit_count;
  uint8_t latency;
  uint8_t initiation_interval;
  uint8_t issue_width;
  uint8_t pipeline_capacity;
  uint8_t reserved_zero[2];
  // Opt-in independent-unit calibration, not a model of the shared RTL bridge.
  uint8_t rtl_operation_timing;
  uint8_t input_width; // H: common capture budget, both shared sources.
  uint8_t input_capacity; // H: independent slots; zero selects legacy topology.
  uint8_t result_capacity; // H: output positions reserved before execution.
};

struct operation_v1 {
  uint64_t reservation_id;
  uint64_t reservation_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint64_t private139_due_cycle;
  uint8_t operation_kind;
  uint8_t phase;
  uint8_t operands_ready;
  uint8_t unit_index;
  uint8_t private139_input_reserved;
  uint8_t private139_input_accepted;
  uint8_t private139_attempt;
  uint8_t valid;
  uint8_t result_slot; // H: reserved output index for the split topology.
};

struct operation_receipt_v1 {
  uint64_t reservation_id;
  uint64_t reservation_age;
  uint64_t issue_cycle;
  uint64_t result_ready_cycle;
  uint8_t operation_kind;
  uint8_t phase;
  uint8_t valid;
  uint8_t reserved_zero[5];
};

struct cycle_result_v1 {
  operation_receipt_v1 issued[kMaxUnits];
  uint8_t issued_count;
  uint8_t matured_count;
  uint8_t reserved_operations;
  uint8_t active_pipeline_operations;
  uint8_t result_ready_operations;
  uint8_t ready_waiting_operations;
  uint8_t no_ready_operation;
  uint8_t unit_or_ii_busy;
};

// M: bounded serialization of the existing result position, not an extra queue
// or an H bit-packing specification. H private-valid / fragment masks track
// consumers; reservation identity and absolute cycles remain M/V.
static const uint8_t kMaxFinalFragments = 28;
struct final_payload_v1 {
  private_state_139::image_v1 private_result;
  uint8_t memory_result[kMaxFinalFragments][32];
  uint32_t memory_pending_mask;
  uint64_t forwarded_cycle;
  uint8_t private_valid, forwarded;
};

struct state_v1 {
  // M: producer-maintained host memberships and due calendar.
  uint8_t replay_events_enabled;
  uint8_t backend_events_enabled;
  backend_v1::events::index backend_issued;
  uint64_t replay_revision;
  uint64_t replay_input_next_due;
  uint64_t replay_live, replay_reserved, replay_operands, replay_input, replay_ready;
  mutable rtcore::replay_events::due_calendar replay_issued;

  config_v1 config;
  final_payload_v1 final_payloads[kMaxUnits];
  uint64_t total_private_stored, total_private_captured; // O
  uint64_t total_memory_stored, total_memory_captured; // O
  uint64_t total_payload_forwarded; // O
  uint64_t next_reservation_age;
  uint64_t last_service_cycle;
  uint64_t last_queue_full_cycle;
  uint64_t last_result_backpressure_cycle;
  uint64_t total_service_cycles;
  uint64_t total_reserved;
  uint64_t total_issued;
  uint64_t total_result_accepted;
  uint64_t total_retired;
  uint64_t observed_input_handoffs; // O input lease released at actual split maturity.
  uint8_t observed_flow_invalid;
  uint64_t total_queue_full_cycles;
  uint64_t total_no_ready_operation_cycles;
  uint64_t total_unit_or_ii_busy_cycles;
  uint64_t total_result_commit_backpressure_cycles;
  uint64_t total_issued_by_kind[kOperationCount];
  uint64_t total_capacity_backpressure_attempts_by_kind[kOperationCount];
  uint64_t total_capacity_backpressure_cycles_by_kind[kOperationCount];
  uint64_t last_capacity_backpressure_cycle_by_kind[kOperationCount];
  uint64_t total_result_not_ready_attempts_by_kind[kOperationCount];
  uint64_t total_result_not_ready_cycles_by_kind[kOperationCount];
  uint64_t last_result_not_ready_cycle_by_kind[kOperationCount];
  uint64_t unit_next_issue_cycle[kMaxUnits];
  operation_v1 operations[kMaxOperations];
  uint8_t initialized;
  uint8_t last_service_cycle_valid;
  uint8_t last_queue_full_cycle_valid;
  uint8_t last_result_backpressure_cycle_valid;
  uint8_t max_reserved_operations;
  uint8_t max_active_pipeline_operations;
  uint8_t last_capacity_backpressure_cycle_valid_by_kind[kOperationCount];
  uint8_t last_result_not_ready_cycle_valid_by_kind[kOperationCount];
  uint8_t reserved_zero[2];
  uint64_t last_input_cycle; // M
  uint64_t total_input_bandwidth_refusals; // O
  uint8_t input_cycle_valid, input_used; // M bookkeeping for H edge budget
  uint8_t input_rr; // H: ready-input RR, advanced only on execution.
  uint8_t result_reserved_mask; // H: includes executing and held results.
  uint64_t reusable_after[kMaxOperations]; // M: next-cycle reuse edges.
};

bool store_final_result(state_v1 *, uint64_t reservation_id,
    const private_state_139::image_v1 *, const uint8_t (*)[32], uint8_t,
    uint64_t forwarded_cycle);
const final_payload_v1 *final_payload(const state_v1 &, uint64_t reservation_id);
const private_state_139::image_v1 *private_result(const state_v1 &, uint64_t reservation_id);
bool capture_private_result(state_v1 *, uint64_t reservation_id);
const uint8_t *memory_result(const state_v1 &, uint64_t reservation_id, uint8_t fragment);
bool capture_memory_result(state_v1 *, uint64_t reservation_id, uint8_t fragment);

bool input_available(const state_v1 &, uint64_t cycle);

config_v1 production_config();
config_v1 split_config();

status_kind initialize(state_v1 *state, const config_v1 &config);

status_kind reserve_operation(state_v1 *state, uint64_t reservation_id,
                              operation_kind operation,
                              bool operands_ready,
                              uint64_t service_cycle);

status_kind mark_operands_ready(state_v1 *state, uint64_t reservation_id);

bool reserve_private139_input(state_v1 *state, uint64_t reservation_id,
                              uint32_t operation_seq, uint64_t due_cycle,
                              uint8_t attempt, uint8_t *unit_id);
bool accept_private139_input(state_v1 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t attempt, uint8_t unit_id,
                             uint64_t service_cycle);
bool cancel_private139_input(state_v1 *state, uint64_t reservation_id,
                             uint32_t operation_seq, uint64_t due_cycle,
                             uint8_t attempt, uint8_t unit_id);

status_kind service_cycle(state_v1 *state, uint64_t service_cycle,
                          cycle_result_v1 *result,
                          uint32_t external_operand_ready_mask = UINT32_MAX);

status_kind result_ready(const state_v1 &state, uint64_t reservation_id,
                         operation_receipt_v1 *receipt);

status_kind promote_result_ready(state_v1 *state, uint64_t reservation_id,
                                 uint64_t service_cycle,
                                 operation_receipt_v1 *receipt);

status_kind accept_result(state_v1 *state, uint64_t reservation_id,
                          uint64_t service_cycle = UINT64_MAX);

// Accounting only for a producer whose registered dependency is unchanged.
void account_result_not_ready(state_v1 *state, operation_kind operation,
                              uint64_t service_cycle);
void note_operation_capacity_backpressure(state_v1 *state,
                                          operation_kind operation,
                                          uint64_t service_cycle);

void note_result_commit_backpressure(state_v1 *state,
                                     uint64_t service_cycle);

uint8_t reserved_operation_count(const state_v1 &state);
uint8_t active_pipeline_count(const state_v1 &state);
uint8_t result_ready_count(const state_v1 &state);

// M: visit each registered, unforwarded result once, in physical order.
// A refusal does not hide other outputs; this is independent of the input port.
template<class Consumer>
bool visit_results(const state_v1 &state, operation_kind kind, Consumer consume) {
  uint64_t ids[kMaxOperations]{};
  for(unsigned slot=0;slot<state.config.result_capacity;++slot)
    for(const auto &op:state.operations)
      if(op.valid && op.phase==kPhaseResultReady && op.operation_kind==kind &&
         op.result_slot==slot && !state.final_payloads[slot].forwarded)
        ids[slot]=op.reservation_id;
  bool progress=false;
  for(unsigned slot=0;slot<state.config.result_capacity;++slot)
    if(ids[slot])progress=consume(ids[slot]) || progress;
  return progress;
}

const char *operation_name(operation_kind operation);
const char *status_name(status_kind status);

}  // namespace complex_stack_timing
}  // namespace v05
}  // namespace rtcore

#endif
