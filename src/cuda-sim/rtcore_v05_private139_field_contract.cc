#include "rtcore_v05_private139_field_contract.h"

namespace rtcore {
namespace v05 {
namespace private139_field_contract {
namespace {

uint16_t bit(unsigned index) { return uint16_t{1} << index; }

bool valid_boolean(uint8_t value) { return value <= 1; }

}  // namespace

uint16_t full_field_mask(private_state::group_kind group) {
  switch (group) {
    case private_state::kGroupRay: return kRayAll;
    case private_state::kGroupAs: return kAsAll;
    case private_state::kGroupInstance: return kInstanceAll;
    case private_state::kGroupFrontier: return kFrontierAll;
    default: return 0;
  }
}

uint16_t field_bytes(private_state::group_kind group, uint16_t mask) {
  if ((mask & ~full_field_mask(group)) != 0) return 0;
  uint16_t bytes = 0;
  if (group == private_state::kGroupRay) {
    const uint8_t widths[] = {12, 12, 12, 4, 4, 4, 1, 1, 1};
    for (unsigned i = 0; i != kRayFieldCount; ++i)
      if ((mask & bit(i)) != 0) bytes += widths[i];
  } else if (group == private_state::kGroupAs) {
    bytes = (mask & 1u) != 0 ? 8 : 0;
  } else if (group == private_state::kGroupInstance) {
    const uint8_t widths[] = {8, 4, 4, 4};
    for (unsigned i = 0; i != kInstanceFieldCount; ++i)
      if ((mask & bit(i)) != 0) bytes += widths[i];
  } else if (group == private_state::kGroupFrontier) {
    for (unsigned i = 0; i != 6; ++i)
      if ((mask & bit(i)) != 0) bytes += 10;
  }
  return bytes;
}

status_kind make_plan(const request_v1 &request, plan_v1 *plan) {
  if (plan == NULL) return kStatusInvalidArgument;
  if (request.operation >= kOperationCount) return kStatusInvalidOperation;
  if ((request.frontier_valid_mask & ~uint8_t{0x3f}) != 0 ||
      request.selected_entry_index >= 6 ||
      !valid_boolean(request.instance_valid) ||
      !valid_boolean(request.merge_frontier) ||
      !valid_boolean(request.need_current_bound) ||
      !valid_boolean(request.need_ray_policy) ||
      !valid_boolean(request.need_active_as) ||
      !valid_boolean(request.bootstrap_target) ||
      request.reserved_zero != 0)
    return kStatusInvalidMask;
  const bool selected =
      (request.frontier_valid_mask & bit(request.selected_entry_index)) != 0;
  if ((request.operation == kOperationNode ||
       request.operation == kOperationPrimitive ||
       request.operation == kOperationInstanceEnter) &&
      !request.bootstrap_target && !selected)
    return kStatusMissingSelectedEntry;
  if (request.operation == kOperationFrontierConsume &&
      (request.bootstrap_target || !selected))
    return kStatusMissingSelectedEntry;

  plan_v1 next = {};
  switch (request.operation) {
    case kOperationNode:
      next.semantic_reads[private_state::kGroupRay] =
          bit(kRayOrigin) | bit(kRayDirection) |
          bit(kRayInverseDirection) | bit(kRayTMin) |
          bit(kRayCurrentTMax) | bit(kRayFlags) |
          bit(kRayCullMask) | bit(kRayInstancePolicy) |
          bit(kRayHotValid);
      next.semantic_reads[private_state::kGroupAs] = 1;
      next.semantic_reads[private_state::kGroupFrontier] =
          request.merge_frontier ? request.frontier_valid_mask
                                 : (request.bootstrap_target ? 0
                                    : bit(request.selected_entry_index));
      next.write_ceiling[private_state::kGroupFrontier] = kFrontierAll;
      break;
    case kOperationPrimitive:
      next.semantic_reads[private_state::kGroupRay] = kRayAll;
      next.semantic_reads[private_state::kGroupAs] = 1;
      next.semantic_reads[private_state::kGroupInstance] =
          request.instance_valid ? kInstanceAll : 0;
      next.semantic_reads[private_state::kGroupFrontier] =
          request.bootstrap_target ? 0 : bit(request.selected_entry_index);
      break;
    case kOperationInstanceEnter:
      next.semantic_reads[private_state::kGroupRay] =
          bit(kRayOrigin) | bit(kRayDirection) |
          bit(kRayTMin) | bit(kRayCurrentTMax) |
          bit(kRayFlags) | bit(kRayCullMask) |
          bit(kRayInstancePolicy) | bit(kRayHotValid);
      next.semantic_reads[private_state::kGroupAs] = 1;
      next.semantic_reads[private_state::kGroupFrontier] =
          request.bootstrap_target ? 0 : bit(request.selected_entry_index);
      next.write_ceiling[private_state::kGroupRay] =
          bit(kRayOrigin) | bit(kRayDirection) |
          bit(kRayInverseDirection) | bit(kRayHotValid);
      next.write_ceiling[private_state::kGroupAs] = 1;
      next.write_ceiling[private_state::kGroupInstance] = kInstanceAll;
      next.write_ceiling[private_state::kGroupFrontier] = kFrontierAll;
      next.external_dependencies = kExternalInstanceDescriptor;
      break;
    case kOperationFrontierConsume:
      next.semantic_reads[private_state::kGroupFrontier] =
          bit(request.selected_entry_index);
      if (request.need_current_bound)
        next.semantic_reads[private_state::kGroupRay] =
            bit(kRayCurrentTMax);
      if (request.need_ray_policy)
        next.semantic_reads[private_state::kGroupRay] |=
            bit(kRayFlags) | bit(kRayCullMask) |
            bit(kRayInstancePolicy);
      if (request.need_active_as)
        next.semantic_reads[private_state::kGroupAs] = 1;
      // Pop changes RequestControl count/top/valid, not the F data array.
      break;
    case kOperationFrontierMultiChild:
      next.semantic_reads[private_state::kGroupFrontier] =
          request.frontier_valid_mask;
      next.write_ceiling[private_state::kGroupFrontier] = kFrontierAll;
      break;
    case kOperationCrossAsReturn:
      next.semantic_reads[private_state::kGroupRay] =
          bit(kRayCurrentTMax) | bit(kRayFlags) |
          bit(kRayCullMask) | bit(kRayInstancePolicy) |
          bit(kRayHotValid);
      next.semantic_reads[private_state::kGroupFrontier] =
          request.frontier_valid_mask;
      next.write_ceiling[private_state::kGroupRay] =
          bit(kRayOrigin) | bit(kRayDirection) |
          bit(kRayInverseDirection) | bit(kRayCurrentTMax) |
          bit(kRayHotValid);
      next.write_ceiling[private_state::kGroupAs] = 1;
      next.write_ceiling[private_state::kGroupInstance] = kInstanceAll;
      next.write_ceiling[private_state::kGroupFrontier] = kFrontierAll;
      next.external_dependencies =
          kExternalWorldRayAndTlas | kExternalInstanceParent;
      break;
    case kOperationHitAccept:
      next.semantic_reads[private_state::kGroupRay] =
          bit(kRayCurrentTMax) | bit(kRayHotValid);
      next.write_ceiling[private_state::kGroupRay] =
          bit(kRayCurrentTMax) | bit(kRayHotValid);
      next.external_dependencies = kExternalCommittedHit;
      break;
    case kOperationCheckpoint:
      next.semantic_reads[private_state::kGroupRay] = kRayAll;
      next.semantic_reads[private_state::kGroupAs] = 1;
      next.semantic_reads[private_state::kGroupInstance] =
          request.instance_valid ? kInstanceAll : 0;
      next.semantic_reads[private_state::kGroupFrontier] =
          request.frontier_valid_mask;
      next.external_dependencies = kExternalCheckpoint;
      break;
    default: return kStatusInvalidOperation;
  }
  for (unsigned group = 0; group != private_state::kGroupCount; ++group) {
    const uint16_t carried = request.carrier_fields[group];
    if ((carried & ~next.semantic_reads[group]) != 0)
      return kStatusInvalidCarrier;
    next.carrier_hits[group] = carried;
    next.private_reads[group] = next.semantic_reads[group] & ~carried;
  }
  *plan = next;
  return kStatusOk;
}

const char *operation_name(operation_kind operation) {
  switch (operation) {
    case kOperationNode: return "node";
    case kOperationPrimitive: return "primitive";
    case kOperationInstanceEnter: return "instance_enter";
    case kOperationFrontierConsume: return "frontier_consume";
    case kOperationFrontierMultiChild: return "frontier_multi_child";
    case kOperationCrossAsReturn: return "cross_as_return";
    case kOperationHitAccept: return "hit_accept";
    case kOperationCheckpoint: return "checkpoint";
    default: return "invalid";
  }
}

}  // namespace private139_field_contract
}  // namespace v05
}  // namespace rtcore
