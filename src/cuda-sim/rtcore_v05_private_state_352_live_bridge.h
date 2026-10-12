#ifndef RTCORE_V05_PRIVATE_STATE_352_LIVE_BRIDGE_H
#define RTCORE_V05_PRIVATE_STATE_352_LIVE_BRIDGE_H

#include <cstddef>
#include <cstdint>

#include "rtcore_replay_interface.h"
#include "rtcore_v05_private_frontier_layout.h"
#include "rtcore_v05_private_state_384_operand_materializer.h"
#include "rtcore_v05_private_state_384_operand_plan.h"
#include "rtcore_v05_private_state_352_codec.h"
#include "rtcore_v05_operation_field_contract.h"

namespace rtcore {
namespace v05 {
namespace private_state_352 {
namespace live_bridge {

namespace operand_plan = rtcore::v05::private_state_384::operand_plan;
namespace private_frontier = rtcore::v05::private_frontier;

// Cross-AS restore can consume P0-P3, all route-selected frontier sectors,
// and P9-P10.  Keep the collector bounded by the physical image rather than
// the ordinary-unit maximum.
static const uint8_t kMaxReadRequests = kSectorCount;

enum semantic_carrier_field_mask : uint8_t {
  kSemanticCarrierSelectedEntry = 1u << 0,
  kSemanticCarrierActiveContext = 1u << 1,
  kSemanticCarrierRayPolicy = 1u << 2,
  kSemanticCarrierCommittedHot = 1u << 3,
  kSemanticCarrierActiveGeneration = 1u << 4,
  kSemanticCarrierTlasGeneration = 1u << 5,
};

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidOwner,
  kStatusInvalidOperation,
  kStatusInvalidDestination,
  kStatusInvalidPlan,
  kStatusMalformedTransport,
  kStatusResponseRejected,
  kStatusIncompleteResponses,
  kStatusInvalidEncoding,
};

struct operation_identity_v1 {
  uint32_t owner_hw_sid;
  uint32_t resident_warp_id;
  uint32_t request_identity;
  uint32_t request_generation;
  uint32_t private_slot_id;
  uint32_t operation_sequence;
  uint8_t lane_id;
  uint8_t reserved_zero[3];
};

struct live_operation_key_v1 {
  operation_identity_v1 identity;
  uint64_t private_slot_base_address;
  uint32_t private_layout_profile_id;
  uint32_t bvh_format_profile_id;
  uint32_t reservation_generation;
  uint8_t storage_profile;
  uint8_t consumer;
  uint8_t operation;
  uint8_t completion_reason;
};

struct read_input_v1 {
  // M configuration: zero preserves the old profile; explicit candidate ID otherwise.
  uint32_t private_layout_profile_id;
  private_frontier::owner_binding_v0 owner;
  uint64_t private_slot_base_address;
  uint64_t issue_cycle;
  uint32_t operation_sequence;
  uint32_t bvh_format_profile_id;
  uint32_t reservation_generation;
  uint8_t storage_profile;
  uint8_t consumer;
  uint8_t operation;
  uint8_t completion_reason;
  uint8_t destination;
  uint8_t memory_op_seq_base;
  uint8_t frontier_sector_mask;
  uint8_t optional_base_sector_mask;
  // PMU-only information.  It lets dense compatibility reads distinguish
  // bytes actually required from Shared from fields already supplied by the
  // producer-result carrier.  A zero valid flag preserves existing callers.
  uint8_t semantic_contract_operation;
  uint8_t semantic_contract_operation_valid;
  uint8_t semantic_carrier_field_mask;
  // Physical sector plus one; zero means no selected frontier sector must be
  // obtained from Shared.
  uint8_t semantic_selected_frontier_sector_plus_one;
};

struct collector_v1 {
  live_operation_key_v1 key;
  uint16_t required_sector_mask;
  uint16_t received_sector_mask;
  uint8_t required_count;
  uint8_t received_count;
  uint8_t initialized;
  uint8_t failed;
  uint8_t sector_payloads[kMaxReadRequests][kSectorBytes];
  uint8_t sector_indices[kMaxReadRequests];
  uint8_t reserved_zero[4];
};

struct read_request_plan_v1 {
  live_operation_key_v1 key;
  read_plan_v1 operand_plan;
  collector_v1 collector;
  rtcore_memory_unit_request_snapshot requests[kMaxReadRequests];
  uint8_t request_count;
  uint8_t valid;
  uint8_t reserved_zero[6];
};

struct materialized_projection_v1 {
  private_frontier::root_private_operands_v0 root;
  private_frontier::instance_shader_projection_v0 current_instance;
  rtcore::v05::typed_node::ray_policy_v0 ray_policy;
  uint32_t tlas_build_generation;
  uint32_t blas_build_generation;
  uint8_t ray_policy_from_private;
  uint8_t committed_hot_only;
  uint8_t reserved_zero[2];
};

// Shader return only consumes the retained boundary plus the hot committed
// projection.  It must not fabricate the missing P0/P1/P3/P4-P6/P9-P10
// sectors in order to decode a complete persistent image.
struct software_resume_projection_v1 {
  rtcore::v05::private_state_384::operand_materializer::software_boundary_v1
      boundary;
  hot_hit_v1 committed_hot;
  uint8_t current_instance_hot_sector[kSectorBytes];
};

status_kind prepare_read_requests(const read_input_v1 &input,
                                  read_request_plan_v1 *plan);
// Candidate-only explicit sector plan.  The operation/identity transport is
// unchanged; the caller must derive sector_mask from the reviewed V0.5 field
// contract rather than from a legacy consumer-wide read template.
status_kind prepare_explicit_sector_reads(
    const read_input_v1 &input, uint16_t sector_mask,
    read_request_plan_v1 *plan);
status_kind accept_read_response_bytes(
    const rtcore_memory_unit_request_snapshot &request,
    const uint8_t *payload, size_t payload_byte_count,
    collector_v1 *collector);
bool responses_complete(const collector_v1 &collector);
status_kind materialize(const collector_v1 &collector,
                        materialized_projection_v1 *projection);
status_kind materialize_persistent(
    const collector_v1 &collector,
    const request_control_v1 &control,
    persistent_state_v1 *state);
status_kind export_collected_snapshot(
    const collector_v1 &collector,
    rtcore::v05::operation_field_contract::private_snapshot_v1 *snapshot);
status_kind materialize_software_resume(
    const collector_v1 &collector, uint8_t completion_reason,
    software_resume_projection_v1 *projection);
bool keys_equal(const live_operation_key_v1 &left,
                const live_operation_key_v1 &right);
const char *status_name(status_kind status);

}  // namespace live_bridge
}  // namespace private_state_352
}  // namespace v05
}  // namespace rtcore

#endif
