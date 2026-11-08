#ifndef RTCORE_V05_FETCH_TARGET_QUEUE_H
#define RTCORE_V05_FETCH_TARGET_QUEUE_H

#include "rtcore_replay_events.h"

#include <cstddef>
#include <cstdint>

#include "rtcore_v05_short_stack_replay.h"
#include "rtcore_v05_stack_result_commit.h"
#include "rtcore_v05_private_state_384_live_bridge.h"
#include "rtcore_v05_private_state_352_live_bridge.h"

namespace rtcore {
namespace v05 {
namespace fetch_target {

static const uint8_t kDefaultNodeSlots = 8;
static const uint8_t kDefaultPrimitiveSlots = 16;
static const uint8_t kDefaultInstanceSlots = 8;
static const uint8_t kMaxNodeSlots = 128;
static const uint8_t kMaxPrimitiveSlots = 64;
static const uint8_t kMaxInstanceSlots = 32;
static const uint16_t kNodeRawPayloadBytes = 64;
static const uint16_t kPrimitiveRawPayloadBytes = 64;
static const uint16_t kInstanceRawPayloadBytes = 128;
static const uint16_t kMaxRawPayloadBytes = kInstanceRawPayloadBytes;
static const uint8_t kStackSpillRecoveryChunks = 5;
static const uint8_t kPrivateState384TransitionRecoveryChunks = 2;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidConfiguration,
  kStatusInvalidSelectedFetch,
  kStatusCapacityBackpressure,
  kStatusReservationBudgetBackpressure,
  kStatusReservationSequenceExhausted,
  kStatusUnknownReservation,
  kStatusStaleReservation,
  kStatusPayloadShapeMismatch,
  kStatusDuplicateRawPayload,
  kStatusChunkShapeMismatch,
  kStatusDuplicateRawChunk,
  kStatusPrivateOperandShapeMismatch,
  kStatusDuplicatePrivateChunk,
  kStatusRecoveryDescriptorShapeMismatch,
  kStatusDuplicateRecoveryDescriptorChunk,
  kStatusRecoveryDescriptorKindMismatch,
  kStatusDuplicateRecoveryRayPolicy,
  kStatusUnknownProducerCommit,
  kStatusDuplicateProducerCommit,
  kStatusReadyFifoInvariant,
  kStatusNoReadyOperation,
  kStatusUnitInputBackpressure,
  kStatusPrivate384PlanMismatch,
  kStatusPrivate384ResponseRejected,
  kStatusPrivate384MaterializeRejected,
  kStatusPrivate352PlanMismatch,
  kStatusPrivate352ResponseRejected,
  kStatusPrivate352MaterializeRejected,
};

enum target_kind : uint8_t {
  kTargetInvalid = 0,
  kTargetNode = 1,
  kTargetPrimitive = 2,
  kTargetInstance = 3,
};

enum slot_state_kind : uint8_t {
  kSlotFree = 0,
  kSlotReservedWaitDataOrCommit = 1,
  kSlotReady = 2,
  kSlotIssued = 3,
};

enum operand_valid_bit : uint8_t {
  kOperandTargetReferenceValid = 1u << 0,
  kOperandRawPayloadValid = 1u << 1,
  kOperandMutableRayValid = 1u << 2,
  kOperandRayPolicyValid = 1u << 3,
  kOperandDecodeContextValid = 1u << 4,
  kOperandCommittedHitValid = 1u << 5,
  kOperandParentFrameValid = 1u << 6,
  kOperandCurrentInstanceValid = 1u << 7,
};

enum operation_kind : uint8_t {
  kOperationFetchTarget = 0,
  kOperationInstanceRestoreParent = 1,
  kOperationInstanceInitialize = 2,
  kOperationInstanceReturn = 3,
};

enum target_reference_source_kind : uint8_t {
  kTargetReferenceInvalid = 0,
  kTargetReferenceRootCompatibilityProxy = 1,
  kTargetReferenceSelectedFetchCompatibilityAdapter = 2,
  kTargetReferenceInstanceBlasRootProducer = 3,
};

struct target_reference_v0 {
  uint64_t payload_offset;
  uint32_t near_t_bits;
  uint32_t build_generation;
  uint16_t payload_byte_count;
  uint8_t payload_kind;
  uint8_t level;
  uint8_t source_kind;
  uint8_t proxy_delegated;
  uint8_t replay_control;
  uint8_t reserved_zero[1];
};

static_assert(sizeof(target_reference_v0) == 24,
              "target reference carrier must remain 24 bytes");

struct reservation_input_v0 {
  private_frontier::owner_binding_v0 owner;
  target_reference_v0 target_reference;
  typed_node::ray_policy_v0 forwarded_ray_policy;
  uint64_t raw_payload_base_address;
  uint32_t target_operation_seq;
  uint32_t producer_operation_seq;
  uint32_t producer_commit_epoch;
  uint16_t raw_payload_bytes;
  uint8_t target_kind;
  uint8_t producer_commit_required;
  uint8_t required_operand_mask;
  uint8_t forwarded_operand_mask;
  uint8_t pending_parent_resume_valid;
  uint8_t reserved_zero[5];
  short_stack::entry_v0 pending_parent_resume;
};

struct selected_fetch_reservation_input_v0 {
  private_frontier::owner_binding_v0 owner;
  typed_node::selected_child_fetch_work_item_v0 selected_fetch;
  typed_node::ray_policy_v0 forwarded_ray_policy;
  uint32_t target_operation_seq;
  uint32_t producer_operation_seq;
  uint32_t producer_commit_epoch;
  uint32_t build_generation;
  uint8_t producer_commit_required;
  uint8_t required_operand_mask;
  uint8_t forwarded_operand_mask;
  uint8_t replay_control;
  uint8_t pending_parent_resume_valid;
  uint8_t reserved_zero[1];
  short_stack::entry_v0 pending_parent_resume;
};

struct instance_blas_root_reservation_input_v0 {
  private_frontier::owner_binding_v0 owner;
  typed_node::selected_child_fetch_work_item_v0 root_fetch;
  typed_node::ray_policy_v0 forwarded_ray_policy;
  uint32_t target_operation_seq;
  uint32_t producer_operation_seq;
  uint32_t producer_commit_epoch;
  uint32_t build_generation;
  uint8_t reserved_zero[4];
};

struct recovery_reservation_input_v0 {
  private_frontier::owner_binding_v0 owner;
  uint32_t target_operation_seq;
  uint32_t build_generation;
  uint8_t target_kind;
  uint8_t required_operand_mask;
  uint8_t private_storage_profile;
  uint8_t reserved_zero[5];
};

struct instance_restore_reservation_input_v0 {
  private_frontier::owner_binding_v0 owner;
  uint32_t target_operation_seq;
  uint8_t required_operand_mask;
  uint8_t reserved_zero[3];
};

struct config_v0 {
  uint8_t node_capacity;
  uint8_t node_reservation_width;
  uint8_t primitive_capacity;
  uint8_t primitive_reservation_width;
  uint8_t instance_capacity;
  uint8_t instance_reservation_width;
  uint8_t reserved_zero[2];
  // M configuration: zero/zero preserves the legacy shared Primitive pool.
  // Nonzero values partition storage into independent physical input pools.
  uint8_t triangle_capacity;
  uint8_t procedural_capacity;
};

struct reservation_receipt_v0 {
  private_frontier::owner_binding_v0 owner;
  uint64_t reservation_id;
  uint64_t reservation_age;
  uint64_t raw_payload_base_address;
  uint32_t target_operation_seq;
  uint32_t producer_operation_seq;
  uint32_t producer_commit_epoch;
  uint32_t slot_generation;
  uint32_t private_layout_profile_id;
  uint32_t bvh_format_profile_id;
  uint16_t raw_payload_bytes;
  uint8_t target_kind;
  uint8_t slot_index;
  uint8_t raw_chunk_count;
  uint8_t private_chunk_count;
  uint8_t producer_commit_required;
  uint8_t valid;
  uint8_t operation_kind;
  uint8_t private_storage_profile;
  uint8_t reserved_zero[1];
};

struct operation_packet_v0 {
  private_frontier::owner_binding_v0 owner;
  uint64_t reservation_id;
  uint64_t reservation_age;
  uint64_t raw_payload_base_address;
  uint32_t target_operation_seq;
  uint32_t producer_operation_seq;
  uint32_t producer_commit_epoch;
  uint32_t slot_generation;
  uint32_t private_layout_profile_id;
  uint32_t bvh_format_profile_id;
  uint16_t raw_payload_bytes;
  uint8_t target_kind;
  uint8_t valid;
  uint8_t operation_kind;
  uint8_t private_storage_profile;
  uint8_t private139_direct_target;
  uint8_t private139_input_reservation_valid;
  uint8_t private139_reserved_unit_id;
  uint8_t private139_read_attempt;
  uint8_t reserved_zero[2];
  uint64_t private139_operand_due_cycle;
  target_reference_v0 target_reference;
  short_stack::entry_v0 pending_parent_resume;
  uint8_t pending_parent_resume_valid;
  uint8_t reserved_zero_parent[7];
  typed_node::ray_policy_v0 ray_policy;
  private_frontier::root_private_operands_v0 private_operands;
  private_frontier::instance_shader_projection_v0 current_instance;
  private_frontier::traversal_frame_projection_v0 parent_frame;
  uint8_t raw_payload[kMaxRawPayloadBytes];
};

struct slot_metadata_v0 {
  uint8_t context_install_pending; // H: Initialize waits for companion SRAM install.
  private_frontier::owner_binding_v0 owner;
  uint64_t reservation_id;
  uint64_t reservation_age;
  uint64_t raw_payload_base_address;
  uint32_t target_operation_seq;
  uint32_t producer_operation_seq;
  uint32_t producer_commit_epoch;
  uint32_t slot_generation;
  uint32_t private_layout_profile_id;
  uint32_t bvh_format_profile_id;
  uint16_t raw_payload_bytes;
  uint8_t target_kind;
  uint8_t state;
  uint8_t valid_operand_mask;
  uint8_t required_operand_mask;
  uint8_t pending_raw_response_count;
  uint8_t expected_raw_chunk_count;
  uint8_t received_raw_chunk_mask;
  uint8_t pending_private_response_count;
  uint8_t expected_private_chunk_count;
  uint16_t received_private_chunk_mask;
  uint8_t producer_commit_required;
  uint8_t producer_commit_complete;
  uint8_t ready_enqueued;
  uint8_t recovery_descriptor_pending;
  uint8_t pending_recovery_descriptor_response_count;
  uint8_t received_recovery_descriptor_chunk_mask;
  uint8_t operation_kind;
  uint8_t private_storage_profile;
  uint8_t private_state_384_projection_valid;
  uint8_t private_state_352_projection_valid;
  uint8_t private139_required;
  uint8_t private139_ready;
  uint8_t private139_direct_root;
  uint8_t private139_root_b_ready;
  uint8_t private139_root_projection_valid;
  uint8_t private139_direct_target;
  uint8_t private139_target_projection_valid;
  uint8_t private139_input_reservation_valid;
  uint8_t private139_reserved_unit_id;
  uint8_t private139_read_attempt;
  uint8_t reserved_zero_private139_input[3];
  uint64_t private139_operand_due_cycle;
  target_reference_v0 target_reference;
  short_stack::entry_v0 pending_parent_resume;
  uint8_t pending_parent_resume_valid;
  uint8_t reserved_zero_parent[7];
  typed_node::ray_policy_v0 ray_policy;
  uint8_t mutable_ray_bytes[private_frontier::kMutableRayStateBytes];
  uint8_t decode_context_bytes[private_frontier::kAsDecodeContextBytes];
  uint8_t committed_hit_bytes[private_frontier::kCommittedHitBytes];
  uint8_t current_instance_bytes[private_frontier::kCurrentInstanceBytes];
  uint8_t parent_frame_bytes[private_frontier::kParentFrameBytes];
  uint8_t recovery_descriptor_bytes[
      private_frontier::kStackTransitionSpillBytes];
  private_state_384::live_bridge::live_operation_key_v1
      private_state_384_key;
  private_state_384::operand_materializer::response_collector_v1
      private_state_384_collector;
  private_frontier::root_private_operands_v0
      private_state_384_root_projection;
  private_frontier::instance_shader_projection_v0
      private_state_384_current_instance_projection;
  rtcore::v05::private_state_352::live_bridge::live_operation_key_v1
      private_state_352_key;
  rtcore::v05::private_state_352::live_bridge::collector_v1
      private_state_352_collector;
  private_frontier::root_private_operands_v0
      private_state_352_root_projection;
  private_frontier::root_private_operands_v0
      private139_root_projection;
  private_frontier::root_private_operands_v0
      private139_target_projection;
  typed_blas::as_decode_context_v0 private139_pinned_as;
  private_frontier::instance_shader_projection_v0
      private139_target_instance_projection;
  private_frontier::instance_shader_projection_v0
      private_state_352_current_instance_projection;
  uint8_t private_state_352_hot_only;
  uint8_t reserved_zero_generation2[7];
};

struct node_slot_v0 {
  slot_metadata_v0 metadata;
  uint8_t raw_payload[kNodeRawPayloadBytes];
};

struct primitive_slot_v0 {
  slot_metadata_v0 metadata;
  uint8_t raw_payload[kPrimitiveRawPayloadBytes];
};

struct instance_slot_v0 {
  slot_metadata_v0 metadata;
  uint8_t raw_payload[kInstanceRawPayloadBytes];
};

struct ready_fifo_v0 {
  uint8_t indices[kMaxNodeSlots];
  uint64_t reservation_ages[kMaxNodeSlots];
  uint8_t count;
  uint8_t reserved_zero[7];
};

struct reservation_window_v0 {
  uint64_t last_cycle;
  uint8_t last_cycle_valid;
  uint8_t accepted_this_cycle;
  uint8_t reserved_zero[6];
};

struct reservation_counters_v0 {
  uint64_t attempts;
  uint64_t accepted;
  uint64_t capacity_backpressure;
  uint64_t reservation_budget_backpressure;
};

struct engine_state_v0 {
  // M: pending prepared-operand discoveries, consumed at the existing phase.
  uint8_t replay_events_enabled;
  mutable rtcore::replay_events::slot_set<kMaxNodeSlots> replay_prepared[3];
  config_v0 config;
  uint64_t next_reservation_id;
  uint64_t next_reservation_age;
  uint8_t initialized;
  uint8_t reserved_zero[7];
  reservation_window_v0 node_window;
  reservation_window_v0 primitive_window;
  reservation_window_v0 triangle_window;
  reservation_window_v0 procedural_window;
  uint8_t triangle_ready_cursor;
  uint8_t procedural_ready_cursor;
  uint64_t leaf_released_cycle[kMaxPrimitiveSlots]; // M: clock-edge reuse, not hardware timestamps.
  uint64_t leaf_used_mask;
  reservation_window_v0 instance_window;
  reservation_counters_v0 node_counters;
  reservation_counters_v0 primitive_counters;
  reservation_counters_v0 triangle_counters;
  reservation_counters_v0 procedural_counters;
  reservation_counters_v0 instance_counters;
  node_slot_v0 node_slots[kMaxNodeSlots];
  primitive_slot_v0 primitive_slots[kMaxPrimitiveSlots];
  instance_slot_v0 instance_slots[kMaxInstanceSlots];
  ready_fifo_v0 node_ready;
  ready_fifo_v0 primitive_ready;
  ready_fifo_v0 instance_ready;
};

// O-only callback at an EXISTING failed reservation check. Default null; the
// observer must not mutate the model, select a request or allocate a resource.
// Input owner/slot-generation below are existing V identities, not new H tags.
typedef void (*reservation_refusal_observer)(const engine_state_v0 &,
    const reservation_input_v0 &, target_kind, uint64_t, status_kind,
    uint8_t first_slot, uint8_t end_slot);
void set_reservation_refusal_observer(reservation_refusal_observer);

bool encode_replay_cursor(const typed_node::replay_cursor_v0 &cursor,
                          uint8_t *control);
bool decode_replay_cursor(uint8_t control,
                          typed_node::replay_cursor_v0 *cursor);

status_kind initialize(engine_state_v0 *state, const config_v0 &config);

// Copy the architecturally active portion of an initialized engine.  Slots
// beyond the configured capacities are unreachable and intentionally left
// unchanged in dst so transactional snapshots do not copy the maximum-sized
// backing arrays on every operation.
status_kind copy_active_state(engine_state_v0 *dst,
                              const engine_state_v0 &src);

// Read-only check for the two retryable reservation limits.  It does not
// consume per-cycle width, allocate a slot, or update diagnostic counters.
status_kind preflight_reservation_capacity(const engine_state_v0 &state,
                                            target_kind target,
                                            uint64_t reservation_cycle);

status_kind classify_selected_fetch(
    const typed_node::selected_child_fetch_work_item_v0 &selected_fetch,
    target_kind *target, uint16_t *raw_payload_bytes);

status_kind lower_selected_fetch(
    const selected_fetch_reservation_input_v0 &selected_input,
    reservation_input_v0 *input);

status_kind lower_instance_blas_root(
    const instance_blas_root_reservation_input_v0 &root_input,
    reservation_input_v0 *input);

// Context B input shares the ordinary Instance eight-slot queue. It is 64B,
// sector-addressed, and does not carry an Instance RAW descriptor. The existing
// operand provider supplies control/late-Private fields before compute accepts.
status_kind complete_context_install(engine_state_v0 *, unsigned private_row);

status_kind try_reserve_instance_domain(engine_state_v0 *,
    const reservation_input_v0 &, operation_kind, uint64_t cycle,
    reservation_receipt_v0 *);

status_kind try_reserve(
    engine_state_v0 *state, const reservation_input_v0 &input,
    uint64_t reservation_cycle, reservation_receipt_v0 *receipt);

// Whole-mask staged admission may span reservation cycles. This helper uses
// the earliest cycle at or after earliest_cycle without weakening capacity or
// identity checks; ordinary runtime requests must continue to use try_reserve.
status_kind try_reserve_staged_admission(
    engine_state_v0 *state, const reservation_input_v0 &input,
    uint64_t earliest_cycle, uint64_t *accepted_cycle,
    reservation_receipt_v0 *receipt);

status_kind try_reserve_selected_fetch(
    engine_state_v0 *state,
    const selected_fetch_reservation_input_v0 &input,
    uint64_t reservation_cycle, reservation_receipt_v0 *receipt);

status_kind try_reserve_instance_blas_root(
    engine_state_v0 *state,
    const instance_blas_root_reservation_input_v0 &input,
    uint64_t reservation_cycle, reservation_receipt_v0 *receipt);

status_kind try_reserve_recovery(
    engine_state_v0 *state,
    const recovery_reservation_input_v0 &input,
    uint64_t reservation_cycle, reservation_receipt_v0 *receipt);

status_kind try_reserve_instance_restore_parent(
    engine_state_v0 *state,
    const instance_restore_reservation_input_v0 &input,
    uint64_t reservation_cycle, reservation_receipt_v0 *receipt);

status_kind try_reserve_prefill(
    engine_state_v0 *state,
    const stack_commit::forwarding_decision_input_v0 &decision,
    uint64_t reservation_cycle, reservation_receipt_v0 *receipt);

status_kind fill_raw_payload(engine_state_v0 *state,
                             const reservation_receipt_v0 &reservation,
                             const uint8_t *raw_payload,
                             uint16_t raw_payload_bytes);

status_kind fill_raw_payload_chunk(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation, uint8_t chunk_id,
    uint8_t chunk_count, const uint8_t *raw_payload_chunk,
    uint8_t chunk_bytes);

status_kind fill_private_operand_chunk(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation, uint8_t chunk_id,
    uint8_t chunk_count, uint8_t field_kind, uint16_t slot_chunk_offset,
    uint32_t byte_mask,
    const uint8_t payload[private_frontier::kSharedAccessChunkBytes]);

status_kind configure_private_state_384_slot(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation,
    const private_state_384::live_bridge::live_operation_key_v1 &key,
    const private_state_384::operand_materializer::response_collector_v1
        &collector,
    reservation_receipt_v0 *updated_reservation);

status_kind publish_private_state_384_projection(
    engine_state_v0 *state,
    const private_state_384::live_bridge::live_operation_key_v1 &key,
    const private_state_384::operand_materializer::response_collector_v1
        &collector,
    const typed_node::ray_policy_v0 &ray_policy,
    const private_frontier::root_private_operands_v0 &root_projection,
    const private_frontier::instance_shader_projection_v0
        &current_instance_projection);

status_kind configure_private_state_352_slot(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation,
    const rtcore::v05::private_state_352::live_bridge::
        read_request_plan_v1 &plan,
    reservation_receipt_v0 *updated_reservation);

status_kind configure_private_state_352_slot_in_place(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation,
    const rtcore::v05::private_state_352::live_bridge::
        read_request_plan_v1 &plan,
    reservation_receipt_v0 *updated_reservation);

status_kind accept_private_state_352_response(
    engine_state_v0 *state,
    const rtcore_memory_unit_request_snapshot &request,
    const uint8_t *payload, size_t payload_byte_count,
    reservation_receipt_v0 *reservation,
    bool require_private139 = false);

status_kind accept_private_state_352_response_in_place(
    engine_state_v0 *state,
    const rtcore_memory_unit_request_snapshot &request,
    const uint8_t *payload, size_t payload_byte_count,
    reservation_receipt_v0 *reservation,
    bool require_private139 = false);

status_kind fill_recovery_descriptor_chunk(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation, uint8_t chunk_id,
    uint8_t chunk_count, uint16_t slot_chunk_offset,
    uint32_t byte_mask,
    const uint8_t payload[private_frontier::kSharedAccessChunkBytes],
    reservation_receipt_v0 *updated_reservation,
    typed_node::selected_child_fetch_work_item_v0 *selected_fetch);

status_kind fill_private_state_384_transition_chunk(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation, uint8_t chunk_id,
    uint8_t chunk_count, uint16_t slot_chunk_offset,
    uint32_t byte_mask,
    const uint8_t payload[private_frontier::kSharedAccessChunkBytes],
    reservation_receipt_v0 *updated_reservation,
    typed_node::selected_child_fetch_work_item_v0 *selected_fetch);

status_kind fill_recovery_ray_policy(
    engine_state_v0 *state,
    const reservation_receipt_v0 &reservation,
    const typed_node::ray_policy_v0 &ray_policy);

status_kind complete_producer_commit(
    engine_state_v0 *state,
    const private_frontier::owner_binding_v0 &owner, uint32_t operation_seq,
    uint32_t commit_epoch, reservation_receipt_v0 *reservation);

// Enumerate targets whose Private352 plan or B-gated direct Private139 root
// projection is prepared and whose local SRAM read has not completed.
bool next_prepared_private139_read(
    const engine_state_v0 &state, uint64_t after_reservation_age,
    reservation_receipt_v0 *reservation);

// Requirement must be installed before the final private response can make
// the target ready.
status_kind require_private139_read(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation);
status_kind complete_private139_read(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation);
status_kind configure_private139_root_slot(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    reservation_receipt_v0 *updated);
status_kind mark_private139_root_b_ready(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    const target_reference_v0 &target_reference,
    uint64_t raw_payload_base_address,
    const typed_node::ray_policy_v0 &ray_policy,
    reservation_receipt_v0 *updated);
status_kind fill_private139_root_projection(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    const private_frontier::root_private_operands_v0 &operands,
    const typed_node::ray_policy_v0 &policy);
status_kind configure_private139_target_slot(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    const typed_blas::as_decode_context_v0 &pinned_as,
    reservation_receipt_v0 *updated);
status_kind configure_private139_target_slot_in_place(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    const typed_blas::as_decode_context_v0 &pinned_as,
    reservation_receipt_v0 *updated);
status_kind fill_private139_target_projection(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    const private_frontier::root_private_operands_v0 &operands,
    const private_frontier::instance_shader_projection_v0 &instance,
    const typed_node::ray_policy_v0 &policy);
status_kind configure_private139_input_reservation(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    uint8_t unit_id, uint8_t attempt, uint64_t due_cycle);
status_kind configure_private139_input_reservation_in_place(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    uint8_t unit_id, uint8_t attempt, uint64_t due_cycle);
status_kind discard_private139_input_response(
    engine_state_v0 *state, const reservation_receipt_v0 &reservation,
    uint8_t attempt, uint64_t due_cycle);

status_kind build_ready_operation_packet(
    const reservation_input_v0 &input, uint64_t reservation_id,
    uint64_t reservation_age, uint32_t slot_generation,
    const private_frontier::root_private_operands_v0 &private_operands,
    const private_frontier::instance_shader_projection_v0 &current_instance,
    const uint8_t *raw_payload, operation_packet_v0 *packet);

bool validate_target_reference_shape(
    const target_reference_v0 &reference, target_kind target,
    uint16_t payload_bytes, uint64_t raw_payload_base_address);

status_kind build_ready_node_operation_packet(
    const reservation_input_v0 &input, uint64_t reservation_id,
    uint64_t reservation_age, uint32_t slot_generation,
    const private_frontier::root_private_operands_v0 &private_operands,
    const uint8_t *raw_payload, operation_packet_v0 *packet);

status_kind pop_ready_operation(engine_state_v0 *state, target_kind target,
                                bool unit_input_accepts,
                                operation_packet_v0 *packet);

status_kind peek_ready_operation(const engine_state_v0 &state,
                                 target_kind target,
                                 operation_packet_v0 *packet);

// Physical leaf selectors. The serialized/compatibility target remains
// Primitive; payload kind selects Triangle or Procedural without a shared HOL.
status_kind peek_ready_leaf(const engine_state_v0 &state, uint8_t payload_kind,
                           operation_packet_v0 *packet);
status_kind pop_ready_leaf(engine_state_v0 *state, uint8_t payload_kind,
                          bool accepts, uint64_t cycle, operation_packet_v0 *packet);
uint8_t active_leaf_slot_count(const engine_state_v0 &state, uint8_t payload_kind);

status_kind pop_ready_operation_kind(
    engine_state_v0 *state, target_kind target,
    operation_kind required_operation_kind, bool unit_input_accepts,
    operation_packet_v0 *packet);

status_kind peek_ready_operation_kind(
    const engine_state_v0 &state, target_kind target,
    operation_kind required_operation_kind, operation_packet_v0 *packet);

// Continue an already selected asynchronous Instance input offer. Reservation
// identity is existing Simulator validation; hardware retains the input index.
status_kind peek_ready_instance_offer(const engine_state_v0 &, uint64_t reservation_id,
                                     operation_packet_v0 *);
status_kind pop_ready_instance_offer(engine_state_v0 *, uint64_t reservation_id,
                                    operation_packet_v0 *);

status_kind peek_ready_reservation(
    const engine_state_v0 &state,
    const reservation_receipt_v0 &reservation,
    operation_packet_v0 *packet);

status_kind find_private_state_384_reservation(
    const engine_state_v0 &state,
    const private_state_384::live_bridge::live_operation_key_v1 &key,
    reservation_receipt_v0 *reservation);

uint8_t active_slot_count(const engine_state_v0 &state, target_kind target);
uint8_t ready_slot_count(const engine_state_v0 &state, target_kind target);

const char *status_name(status_kind status);

}  // namespace fetch_target
}  // namespace v05
}  // namespace rtcore

#endif
