#ifndef RTCORE_V05_OPERATION_FIELD_CONTRACT_H
#define RTCORE_V05_OPERATION_FIELD_CONTRACT_H

#include <cstdint>

#include "rtcore_v05_request_control.h"

namespace rtcore {
namespace v05 {
namespace operation_field_contract {

namespace private_state = rtcore::v05::private_state_352;
namespace request_control = rtcore::v05::request_control;
namespace short_stack = rtcore::v05::short_stack;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidOperation,
  kStatusInvalidControl,
  kStatusMissingExecutionField,
  kStatusInvalidCarrier,
  kStatusInvalidPrivateEncoding,
  kStatusParentLookupRequired,
  kStatusInvalidParentEdge,
  kStatusInvalidDelta,
};

enum field_role_kind : uint8_t {
  kRoleExecutionRequired = 0,
  kRoleTransitionRequired,
  kRolePreserveOnly,
  kRoleValidationOnly,
};

enum field_kind : uint8_t {
  kFieldMutableRay = 0,
  kFieldActiveAs,
  kFieldCurrentInstance,
  kFieldCommittedHot,
  kFieldRayFlags,
  kFieldTlasGeneration,
  kFieldBlasGeneration,
  kFieldCurrentFrontierEntry,
  kFieldRemainingFrontierEntries,
  kFieldBoundaryTransition,
  kFieldParentRestore,
  kFieldCount,
};

enum operation_kind : uint8_t {
  kOperationNodeOrdinary = 0,
  kOperationPrimitiveOrdinary,
  kOperationInstanceOrdinary,
  kOperationNodeMultiChild,
  kOperationInstanceEnterBlas,
  kOperationFrontierConsume,
  kOperationFrontierParentBailout,
  kOperationFrontierCrossAsReturn,
  kOperationFrontierRecoveryComplete,
  kOperationSoftwareResume,
  kOperationTerminalPublication,
  kOperationCount,
};

struct operation_contract_v1 {
  uint8_t operation;
  uint8_t roles[kFieldCount];
};

struct sparse_read_plan_v1 {
  uint16_t sector_mask;
  uint8_t read_count;
  uint8_t operation;
  uint8_t reserved_zero[4];
};

struct private_snapshot_v1 {
  uint16_t valid_sector_mask;
  uint8_t reserved_zero[6];
  uint8_t sectors[private_state::kSectorCount][private_state::kSectorBytes];
};

struct route_carrier_v1 {
  short_stack::entry_v0 selected_entry;
  rtcore::v05::typed_blas::as_decode_context_v0 active_decode_context;
  rtcore::v05::typed_node::ray_policy_v0 ray_policy;
  private_state::hot_hit_v1 committed_hot;
  uint32_t active_build_generation;
  uint32_t tlas_build_generation;
  uint8_t selected_entry_valid;
  uint8_t active_context_valid;
  uint8_t ray_policy_valid;
  uint8_t committed_hot_projection_valid;
  uint8_t active_build_generation_valid;
  uint8_t tlas_build_generation_valid;
  uint8_t reserved_zero[2];
};

struct parent_lookup_v1 {
  rtcore::v05::typed_blas::as_decode_context_v0 decode_context;
  uint64_t payload_offset;
  uint32_t build_generation;
  uint8_t payload_kind;
  uint8_t valid;
  uint8_t reserved_zero[2];
};

struct private_delta_v1 {
  uint8_t sector_index;
  uint8_t reserved_zero[3];
  uint32_t byte_mask;
  uint8_t payload[private_state::kSectorBytes];
};

struct private_delta_plan_v1 {
  private_delta_v1 writes[4];
  uint8_t write_count;
  uint8_t reserved_zero[7];
};

struct complex_transition_input_v1 {
  private_state::request_control_v1 pre_control;
  private_state::request_control_v1 reserved_control;
  route_carrier_v1 carrier;
  private_state::shared_layout::parent_restore_state_v1 parent_restore;
  short_stack::parent_edge_v0 parent_edge;
  uint8_t operation;
  uint8_t parent_restore_valid;
  uint8_t parent_edge_valid;
  uint8_t reserved_zero[5];
  uint8_t parent_restore_sectors[2][private_state::kSectorBytes];
};

struct complex_transition_result_v1 {
  private_state::request_control_v1 next_control;
  rtcore::v05::typed_node::selected_child_fetch_work_item_v0 selected_fetch;
  rtcore::v05::typed_node::replay_cursor_v0 replay_cursor;
  short_stack::entry_v0 next_target_entry;
  short_stack::entry_v0 pending_parent_resume;
  rtcore::v05::typed_node::ray_policy_v0 successor_ray_policy;
  private_state::hot_hit_v1 committed_hot;
  private_delta_plan_v1 private_delta;
  uint32_t next_build_generation;
  uint8_t selected_valid;
  uint8_t terminal;
  uint8_t pending_parent_resume_valid;
  uint8_t reserved_zero[5];
};

const operation_contract_v1 *contract(operation_kind operation);
field_role_kind role(operation_kind operation, field_kind field);
uint8_t delta_sector(field_kind field);
uint32_t authorized_write_byte_mask(operation_kind operation,
                                    field_kind field);
bool validate_contract_table();

status_kind classify_complex_operation(
    const private_state::request_control_v1 &control,
    const route_carrier_v1 &carrier, operation_kind *operation);

status_kind make_sparse_read_plan(
    operation_kind operation,
    const private_state::request_control_v1 &control,
    const route_carrier_v1 &carrier, sparse_read_plan_v1 *plan);

status_kind hydrate_route_carrier(
    operation_kind operation,
    const private_state::request_control_v1 &control,
    const private_snapshot_v1 &snapshot, route_carrier_v1 *carrier,
    private_state::shared_layout::parent_restore_state_v1 *parent_restore,
    uint8_t parent_restore_sectors[2][private_state::kSectorBytes]);

status_kind make_parent_lookup(
    operation_kind operation,
    const private_state::request_control_v1 &control,
    const route_carrier_v1 &carrier,
    const private_state::shared_layout::parent_restore_state_v1 &parent_restore,
    uint8_t parent_restore_valid, parent_lookup_v1 *lookup);

status_kind execute_complex_transition(
    const complex_transition_input_v1 &input,
    complex_transition_result_v1 *result);

const char *operation_name(operation_kind operation);
const char *field_name(field_kind field);
const char *role_name(field_role_kind role);
const char *status_name(status_kind status);

}  // namespace operation_field_contract
}  // namespace v05
}  // namespace rtcore

#endif
