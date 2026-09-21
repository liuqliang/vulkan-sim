#ifndef RTCORE_V05_PRIVATE139_FIELD_CONTRACT_H
#define RTCORE_V05_PRIVATE139_FIELD_CONTRACT_H

#include <cstdint>

#include "rtcore_v05_private_state_139_codec.h"

namespace rtcore {
namespace v05 {
namespace private139_field_contract {

namespace private_state = rtcore::v05::private_state_139;

// Bit positions are schema field identities, not host-struct offsets.
enum ray_field : uint8_t {
  kRayOrigin = 0,
  kRayDirection,
  kRayInverseDirection,
  kRayTMin,
  kRayCurrentTMax,
  kRayFlags,
  kRayCullMask,
  kRayInstancePolicy,
  kRayHotValid,
  kRayFieldCount,
};
enum instance_field : uint8_t {
  kInstanceMetadataAddress = 0,
  kInstanceIndex,
  kInstanceCustomIndex,
  kInstanceSbtContribution,
  kInstanceFieldCount,
};

static const uint16_t kRayAll = (1u << kRayFieldCount) - 1u;
static const uint16_t kAsAll = 1u;
static const uint16_t kInstanceAll = (1u << kInstanceFieldCount) - 1u;
static const uint16_t kFrontierAll = 0x3fu;

enum operation_kind : uint8_t {
  kOperationNode = 0,
  kOperationPrimitive,
  kOperationInstanceEnter,
  kOperationFrontierConsume,
  kOperationFrontierMultiChild,
  kOperationCrossAsReturn,
  kOperationHitAccept,
  kOperationCheckpoint,
  kOperationCount,
};

enum external_dependency_kind : uint8_t {
  kExternalNone = 0,
  kExternalWorldRayAndTlas = 1u << 0,
  kExternalInstanceParent = 1u << 1,
  kExternalCommittedHit = 1u << 2,
  kExternalCheckpoint = 1u << 3,
  kExternalInstanceDescriptor = 1u << 4,
};

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidOperation,
  kStatusInvalidMask,
  kStatusMissingSelectedEntry,
  kStatusInvalidCarrier,
};

struct request_v1 {
  operation_kind operation;
  uint8_t frontier_valid_mask;
  uint8_t selected_entry_index;
  uint8_t instance_valid;
  // Node route merge, Frontier consume prune, and missing-carrier fallback
  // are supplied by the typed operation, not inferred from a whole image.
  uint8_t merge_frontier;
  uint8_t need_current_bound;
  uint8_t need_ray_policy;
  uint8_t need_active_as;
  // The initial root is published by admission and has not occupied F.
  uint8_t bootstrap_target;
  uint8_t reserved_zero;
  uint16_t carrier_fields[private_state::kGroupCount];
};

struct plan_v1 {
  uint16_t semantic_reads[private_state::kGroupCount];
  uint16_t carrier_hits[private_state::kGroupCount];
  uint16_t private_reads[private_state::kGroupCount];
  // Authorization ceiling; only the actual result delta becomes a write.
  uint16_t write_ceiling[private_state::kGroupCount];
  uint8_t external_dependencies;
  uint8_t reserved_zero[3];
};

status_kind make_plan(const request_v1 &request, plan_v1 *plan);
uint16_t full_field_mask(private_state::group_kind group);
uint16_t field_bytes(private_state::group_kind group, uint16_t mask);
const char *operation_name(operation_kind operation);

}  // namespace private139_field_contract
}  // namespace v05
}  // namespace rtcore

#endif
