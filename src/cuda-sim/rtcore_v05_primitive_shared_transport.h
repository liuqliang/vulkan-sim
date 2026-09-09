#ifndef RTCORE_V05_PRIMITIVE_SHARED_TRANSPORT_H
#define RTCORE_V05_PRIMITIVE_SHARED_TRANSPORT_H

#include <cstdint>

#include "rtcore_v05_primitive_result_semantic_applier.h"
#include "rtcore_v05_private_shared_backing.h"
#include "rtcore_v05_private_state_384_live_bridge.h"
#include "rtcore_v05_private_storage_profile.h"

namespace rtcore {
namespace v05 {
namespace primitive_shared {

static const uint8_t kMaxResultCommitEntries = 64;
static const uint8_t kMaxCommitTrackers = 64;
static const uint8_t kMaxBoundaryReceipts = 64;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidConfiguration,
  kStatusCounterExhausted,
  kStatusResultBackpressure,
  kStatusTrackerBackpressure,
  kStatusBoundaryBackpressure,
  kStatusDuplicateOperation,
  kStatusSemanticPlanRejected,
  kStatusNoWriteOffer,
  kStatusWriteOfferMismatch,
  kStatusSharedQueueBackpressure,
  kStatusSharedWriteRejected,
  kStatusNoAckReady,
  kStatusUnknownAck,
  kStatusStaleAck,
  kStatusAckBeforeTransfer,
  kStatusDuplicateAck,
  kStatusSharedAckRejected,
  kStatusNoReadyEvent,
  kStatusNoBoundaryReceipt,
  kStatusInvalidRoute,
  kStatusPrivateState384Rejected,
};

struct config_v0 {
  uint8_t result_commit_capacity;
  uint8_t tracker_capacity;
  uint8_t boundary_capacity;
  uint8_t reserved_zero[5];
};

struct write_offer_v0 {
  private_frontier::owner_binding_v0 owner;
  uint32_t operation_seq;
  uint32_t commit_epoch;
  uint16_t memory_operation_seq;
  uint16_t write_count;
  uint8_t reserved_zero[4];
  primitive_semantic::private_write_fragment_v0 fragment;
};

struct capture_receipt_v0 {
  uint32_t producer_operation_seq;
  uint32_t target_operation_seq;
  uint32_t commit_epoch;
  uint16_t write_count;
  uint8_t route_kind;
  uint8_t valid;
};

struct transfer_receipt_v0 {
  bool valid;
  uint8_t reserved_zero[7];
  write_offer_v0 primitive_offer;
  private_shared::shared_write_v0 shared_write;
};

struct ack_receipt_v0 {
  bool valid;
  uint8_t reserved_zero[7];
  private_shared::runtime_write_ack_v0 shared_ack;
};

struct ready_event_v0 {
  private_frontier::owner_binding_v0 owner;
  typed_blas::as_decode_context_v0 active_decode_context;
  uint32_t producer_operation_seq;
  uint32_t target_operation_seq;
  uint32_t commit_epoch;
  uint8_t valid;
  uint8_t route_kind;
  uint8_t private_storage_profile;
  uint8_t reserved_zero;
  primitive_semantic::semantic_plan_v0 semantic_plan;
};

typedef ready_event_v0 boundary_receipt_v0;

struct result_commit_entry_v0 {
  private_frontier::owner_binding_v0 owner;
  uint64_t issue_age;
  uint32_t operation_seq;
  uint32_t target_operation_seq;
  uint32_t commit_epoch;
  uint16_t write_count;
  uint16_t next_write_index;
  uint8_t tracker_slot;
  uint8_t valid;
  uint8_t reserved_zero[2];
  primitive_semantic::private_write_fragment_v0
      writes[primitive_semantic::kMaxWriteFragmentCount];
};

struct commit_tracker_v0 {
  private_frontier::owner_binding_v0 owner;
  typed_blas::as_decode_context_v0 active_decode_context;
  uint64_t issue_age;
  uint32_t operation_seq;
  uint32_t target_operation_seq;
  uint32_t commit_epoch;
  uint16_t expected_write_count;
  uint16_t accepted_write_mask;
  uint16_t acknowledged_write_mask;
  uint8_t valid;
  uint8_t ready;
  uint8_t route_kind;
  uint8_t private_storage_profile;
  primitive_semantic::semantic_plan_v0 semantic_plan;
  private_state_384::live_bridge::pending_sparse_commit_v1
      private_state_384_commit;
};

struct engine_state_v0 {
  config_v0 config;
  uint64_t next_issue_age;
  uint8_t initialized;
  uint8_t boundary_count;
  uint8_t reserved_zero[6];
  result_commit_entry_v0 result_entries[kMaxResultCommitEntries];
  commit_tracker_v0 trackers[kMaxCommitTrackers];
  boundary_receipt_v0 boundary_receipts[kMaxBoundaryReceipts];
};

status_kind initialize(engine_state_v0 *state, const config_v0 &config);

status_kind capture_result(
    engine_state_v0 *state,
    const private_frontier::owner_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq,
    const private_frontier::region_binding_v0 &region,
    const private_frontier::shadow_slot_v0 &canonical_slot,
    const typed_primitive::route_input_v0 &input,
    const typed_primitive::route_result_v0 &result,
    capture_receipt_v0 *receipt);

status_kind capture_result_with_private_state_384(
    engine_state_v0 *state,
    const private_frontier::owner_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq,
    uint64_t private_slot_base_address,
    const private_frontier::region_binding_v0 &region,
    const private_frontier::shadow_slot_v0 &compatibility_slot,
    const typed_primitive::route_input_v0 &input,
    const typed_primitive::route_result_v0 &result,
    capture_receipt_v0 *receipt);

status_kind capture_result_global384(
    engine_state_v0 *state,
    const private_frontier::owner_binding_v0 &owner,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq,
    uint64_t private_slot_base_address,
    const typed_primitive::route_input_v0 &input,
    const typed_primitive::route_result_v0 &result,
    capture_receipt_v0 *receipt);

status_kind capture_semantic_plan(
    engine_state_v0 *state,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq,
    const private_frontier::region_binding_v0 &region,
    const private_frontier::shadow_slot_v0 &canonical_slot,
    const primitive_semantic::semantic_plan_v0 &semantic_plan,
    capture_receipt_v0 *receipt);

status_kind capture_resubmit_semantic_plan_with_private_state_384(
    engine_state_v0 *state,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq,
    uint64_t private_slot_base_address,
    const private_frontier::region_binding_v0 &region,
    const private_frontier::shadow_slot_v0 &compatibility_slot,
    const primitive_semantic::semantic_plan_v0 &semantic_plan,
    capture_receipt_v0 *receipt);

status_kind capture_resubmit_semantic_plan_global384(
    engine_state_v0 *state,
    uint32_t producer_operation_seq, uint32_t commit_epoch,
    uint32_t target_operation_seq,
    uint64_t private_slot_base_address,
    const primitive_semantic::semantic_plan_v0 &semantic_plan,
    capture_receipt_v0 *receipt);

status_kind peek_write_offer(const engine_state_v0 &state,
                             write_offer_v0 *offer);

status_kind transfer_next_write(
    engine_state_v0 *state, private_shared::backing_state_v0 *shared_state,
    uint64_t enqueue_cycle, transfer_receipt_v0 *receipt);

status_kind transfer_next_global_write(
    engine_state_v0 *state, uint64_t enqueue_cycle,
    private_shared::shared_write_v0 *write);

bool owns_ack(const engine_state_v0 &state,
              const private_shared::runtime_write_ack_v0 &ack);

bool profile_for_write(
    const engine_state_v0 &state,
    const private_shared::shared_write_v0 &write,
    uint8_t *private_storage_profile);

status_kind service_next_ack(
    engine_state_v0 *state, private_shared::backing_state_v0 *shared_state,
    uint64_t service_cycle, ack_receipt_v0 *receipt);

status_kind service_next_ack_with_private_state_384(
    engine_state_v0 *state,
    private_shared::backing_state_v0 *shared_state,
    private_state_384::backing::state_v1 *private_state_384_backing,
    uint64_t service_cycle, ack_receipt_v0 *receipt);

status_kind accept_global_write_ack(
    engine_state_v0 *state,
    const private_shared::shared_write_v0 &write,
    const private_shared::runtime_write_ack_v0 &ack);

status_kind accept_external_write_ack(
    engine_state_v0 *state,
    const private_shared::shared_write_v0 &write,
    const private_shared::runtime_write_ack_v0 &ack);

status_kind pop_ready_event(engine_state_v0 *state,
                            ready_event_v0 *event);

status_kind enqueue_boundary_receipt(
    engine_state_v0 *state, const ready_event_v0 &event);

status_kind peek_boundary_receipt(
    const engine_state_v0 &state, boundary_receipt_v0 *receipt);

status_kind pop_boundary_receipt(
    engine_state_v0 *state, boundary_receipt_v0 *receipt);

uint8_t active_result_entry_count(const engine_state_v0 &state);
uint8_t active_tracker_count(const engine_state_v0 &state);
uint8_t boundary_receipt_count(const engine_state_v0 &state);

const char *status_name(status_kind status);

}  // namespace primitive_shared
}  // namespace v05
}  // namespace rtcore

#endif
