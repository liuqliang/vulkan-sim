#include "rtcore_v05_private_state_352_live_bridge.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "rtcore_v05_canonical_ray.h"
#include "rtcore_v05_private_storage_profile.h"
#include "rtcore_v05_typed_instance_kernel.h"

namespace rtcore {
namespace v05 {
namespace private_state_352 {
namespace live_bridge {
namespace {

static const uint8_t kResponseTargetRtcore = 1;

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool valid_instance_policy(uint8_t policy) {
  return (policy &
          ~rtcore::v05::typed_primitive::kSupportedInstancePolicyMask) == 0 &&
         !((policy &
            rtcore::v05::typed_primitive::kInstanceForceOpaque) != 0 &&
           (policy &
            rtcore::v05::typed_primitive::kInstanceForceNoOpaque) != 0);
}

uint32_t load_u32(const uint8_t *bytes) {
  uint32_t value = 0;
  for (uint8_t index = 0; index < 4; ++index) {
    value |= static_cast<uint32_t>(bytes[index]) << (index * 8);
  }
  return value;
}

uint64_t load_u64(const uint8_t *bytes) {
  uint64_t value = 0;
  for (uint8_t index = 0; index < 8; ++index) {
    value |= static_cast<uint64_t>(bytes[index]) << (index * 8);
  }
  return value;
}

float load_fp32(const uint8_t *bytes) {
  const uint32_t bits = load_u32(bytes);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

bool identity_valid(const operation_identity_v1 &identity) {
  return identity.request_identity != 0 &&
         identity.request_generation != 0 &&
         identity.operation_sequence != 0 && identity.lane_id < 32 &&
         bytes_are_zero(identity.reserved_zero,
                        sizeof(identity.reserved_zero));
}

bool identities_equal(const operation_identity_v1 &left,
                      const operation_identity_v1 &right) {
  return identity_valid(left) && identity_valid(right) &&
         left.owner_hw_sid == right.owner_hw_sid &&
         left.resident_warp_id == right.resident_warp_id &&
         left.request_identity == right.request_identity &&
         left.request_generation == right.request_generation &&
         left.private_slot_id == right.private_slot_id &&
         left.operation_sequence == right.operation_sequence &&
         left.lane_id == right.lane_id;
}

bool owner_valid(const private_frontier::owner_binding_v0 &owner) {
  return owner.request_identity != 0 && owner.generation != 0 &&
         owner.resident_warp_id < 32 && owner.private_slot_id < 256 &&
         owner.lane_id < 32 &&
         bytes_are_zero(owner.reserved_zero, sizeof(owner.reserved_zero));
}

operation_identity_v1 make_identity(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_sequence) {
  operation_identity_v1 identity = {};
  identity.owner_hw_sid = owner.owner_hw_sid;
  identity.resident_warp_id = owner.resident_warp_id;
  identity.request_identity = owner.request_identity;
  identity.request_generation = owner.generation;
  identity.private_slot_id = owner.private_slot_id;
  identity.operation_sequence = operation_sequence;
  identity.lane_id = owner.lane_id;
  return identity;
}

bool key_valid(const live_operation_key_v1 &key) {
  return identity_valid(key.identity) &&
         key.private_slot_base_address != 0 &&
         key.private_slot_base_address % kSectorBytes == 0 &&
         supported_layout(key.private_layout_profile_id) &&
         key.bvh_format_profile_id == kGenRtBvhFormatProfileId &&
         key.reservation_generation != 0 &&
         key.storage_profile ==
             rtcore::v05::private_storage::kProfileGeneration2Shared352 &&
         key.completion_reason == operand_plan::kCompletionReasonNone &&
         key.consumer >= operand_plan::kConsumerNode &&
         key.consumer <= operand_plan::kConsumerResubmitApply &&
         ((key.consumer >= operand_plan::kConsumerNode &&
           key.consumer <= operand_plan::kConsumerInstance &&
           key.operation == operand_plan::kOperationDefault) ||
          (key.consumer == operand_plan::kConsumerStack &&
           (key.operation == operand_plan::kOperationStackEntries ||
            key.operation ==
                operand_plan::kOperationStackCrossAsReturn)) ||
          (key.consumer == operand_plan::kConsumerCompletionPublisher &&
           key.operation == operand_plan::kOperationStackTerminal) ||
          (key.consumer == operand_plan::kConsumerResubmitApply &&
           key.operation == operand_plan::kOperationPrimitiveResume));
}

uint8_t candidate_consumer(uint8_t shared_consumer,
                           uint8_t operation) {
  switch (shared_consumer) {
    case operand_plan::kConsumerNode: return kConsumerNode;
    case operand_plan::kConsumerPrimitive: return kConsumerPrimitive;
    case operand_plan::kConsumerInstance: return kConsumerInstance;
    case operand_plan::kConsumerStack:
      return operation == operand_plan::kOperationStackCrossAsReturn
                 ? kConsumerCrossAs
                 : kConsumerFrontierControl;
    case operand_plan::kConsumerCompletionPublisher:
      return kConsumerTerminal;
    case operand_plan::kConsumerResubmitApply:
      return kConsumerSoftwareResume;
    default: return kConsumerInvalid;
  }
}

uint8_t old_semantic_useful_bytes_for_read(const read_input_v1 &input,
                                       uint8_t consumer,
                                       uint8_t sector) {
  // These counts describe operation-consumed payload, not merely nonzero
  // storage.  Validation-only fields and persistent frontier entries that do
  // not leave Shared are deliberately excluded.
  switch (consumer) {
    case kConsumerNode:
      return sector == 0 ? 32u : sector == 1 ? 30u : sector == 2 ? 5u : 0u;
    case kConsumerPrimitive:
      return sector == 0 ? 32u
             : sector == 1 ? 30u
             : sector == 2 ? 25u
             : sector == 3 ? 12u
                           : 0u;
    case kConsumerInstance:
      return sector == 0 ? 32u
             : sector == 1 ? 30u
             : sector == 2 ? 5u
             : sector == 3 ? 8u
                           : 0u;
    case kConsumerSoftwareResume:
      return sector == 0 ? 32u
             : sector == 1 ? 30u
             : sector == 2 ? 5u
             : sector == 3 ? 12u
             : sector == 7 || sector == 8 ? 32u
                                           : 0u;
    case kConsumerTerminal:
      return sector == 2 ? 5u : 0u;
    case kConsumerFrontierControl:
    case kConsumerCrossAs:
      break;
    default:
      return 0u;
  }

  const uint8_t carrier = input.semantic_carrier_field_mask;
  const bool cross_as = consumer == kConsumerCrossAs;
  const bool recovery =
      input.semantic_contract_operation_valid != 0 &&
      input.semantic_contract_operation ==
          operation_field_contract::kOperationFrontierRecoveryComplete;
  if (sector == 1 && !cross_as && !recovery &&
      (carrier & kSemanticCarrierActiveContext) == 0) {
    return 30u;
  }
  if (sector == 2 &&
      (carrier & kSemanticCarrierCommittedHot) == 0) {
    return 5u;
  }
  if (sector == 3 && !recovery) {
    uint8_t useful = 0;
    if ((carrier & kSemanticCarrierRayPolicy) == 0) useful += 4u;
    if ((carrier & kSemanticCarrierTlasGeneration) == 0) useful += 4u;
    if (!cross_as &&
        (carrier & kSemanticCarrierActiveGeneration) == 0) {
      useful += 4u;
    }
    return useful;
  }
  if (cross_as && sector == 9) return 32u;
  if (cross_as && sector == 10) return 30u;
  if (!recovery && sector >= 4 && sector <= 6 &&
      (carrier & kSemanticCarrierSelectedEntry) == 0 &&
      input.semantic_selected_frontier_sector_plus_one == sector + 1u) {
    return 16u;
  }
  return 0u;
}

uint8_t semantic_useful_bytes_for_read(const read_input_v1 &input,
                                       uint8_t consumer, uint8_t sector) {
  unsigned count = old_semantic_useful_bytes_for_read(input, consumer, sector);
  if (input.private_layout_profile_id == kInverseLayoutProfileId) {
    if (sector == 3 && consumer != kConsumerTerminal && consumer != kConsumerSoftwareResume) count += 12;
    if (consumer == kConsumerCrossAs) count += sector == 2 ? 4 : sector == 3 ? 8 : 0;
  }
  return static_cast<uint8_t>(count > 32 ? 32 : count);
}

const uint8_t *find_sector(const collector_v1 &collector,
                           uint8_t sector) {
  for (uint8_t index = 0; index < collector.required_count; ++index) {
    if (collector.sector_indices[index] == sector &&
        (collector.received_sector_mask & (uint16_t{1} << sector)) != 0) {
      return collector.sector_payloads[index];
    }
  }
  return NULL;
}

bool decode_ray(const uint8_t *bytes, const uint8_t *inverse,
                private_frontier::mutable_ray_state_v0 *ray) {
  if (bytes == NULL || ray == NULL) return false;
  private_frontier::mutable_ray_state_v0 decoded = {};
  for (uint8_t component = 0; component < 3; ++component) {
    decoded.origin[component] = load_fp32(bytes + component * 4);
    decoded.direction[component] = load_fp32(bytes + 12 + component * 4);
    if (!std::isfinite(decoded.origin[component]) ||
        !std::isfinite(decoded.direction[component])) {
      return false;
    }
    decoded.inverse_direction[component] = inverse ? load_fp32(inverse + 4 * component) :
        rtcore::v05::canonical_ray::inverse_direction(decoded.direction[component]);
    if (!std::isfinite(decoded.inverse_direction[component])) return false;
  }
  decoded.t_min = load_fp32(bytes + 24);
  decoded.t_max = load_fp32(bytes + 28);
  if (!std::isfinite(decoded.t_min) || !std::isfinite(decoded.t_max) ||
      decoded.t_min > decoded.t_max) {
    return false;
  }
  *ray = decoded;
  return true;
}

bool decode_as(const uint8_t *bytes,
               rtcore::v05::typed_blas::as_decode_context_v0 *context,
               uint8_t *cull_mask, uint8_t *as_type) {
  if (bytes == NULL || context == NULL || cull_mask == NULL ||
      as_type == NULL) {
    return false;
  }
  rtcore::v05::typed_blas::as_decode_context_v0 decoded = {};
  decoded.bvh_format_profile_id = kGenRtBvhFormatProfileId;
  decoded.as_object.object_id = load_u64(bytes + 0);
  decoded.device_base = load_u64(bytes + 8);
  decoded.device_range_bytes = load_u64(bytes + 16);
  decoded.as_object.generation = load_u32(bytes + 24);
  decoded.as_object.as_type = bytes[28];
  if (decoded.as_object.object_id == 0 || decoded.device_base == 0 ||
      decoded.device_range_bytes == 0 ||
      decoded.as_object.generation == 0 ||
      (decoded.as_object.as_type != rtcore::v05::typed_instance::kAsTypeTlas &&
       decoded.as_object.as_type != rtcore::v05::typed_blas::kAsTypeBlas) ||
      decoded.device_range_bytes >
          std::numeric_limits<uint64_t>::max() - decoded.device_base ||
      bytes[30] != 0 || bytes[31] != 0) {
    return false;
  }
  *cull_mask = bytes[29];
  *as_type = decoded.as_object.as_type;
  *context = decoded;
  return true;
}

bool decode_hot_and_instance(
    const uint8_t *bytes, uint8_t as_type, bool stored_inverse,
    private_frontier::committed_hit_projection_v0 *hit,
    private_frontier::instance_shader_projection_v0 *instance) {
  if (bytes == NULL || hit == NULL || instance == NULL ||
      (!stored_inverse && !bytes_are_zero(bytes + 20, 4)) || bytes[24] > 1 ||
      !bytes_are_zero(bytes + 25, 3)) {
    return false;
  }
  private_frontier::committed_hit_projection_v0 hot = {};
  hot.valid = bytes[24];
  hot.hit_t = load_fp32(bytes + 28);
  if ((hot.valid != 0 && !std::isfinite(hot.hit_t)) ||
      (hot.valid == 0 && load_u32(bytes + 28) != 0)) {
    return false;
  }
  private_frontier::instance_shader_projection_v0 current = {};
  current.instance_metadata_ref = load_u64(bytes + 0);
  current.instance_index = load_u32(bytes + 8);
  current.instance_custom_index = load_u32(bytes + 12);
  const uint32_t packed = load_u32(bytes + 16);
  current.instance_sbt_contribution = packed & 0x00ffffffu;
  current.instance_policy_flags = static_cast<uint8_t>(packed >> 24);
  const bool policy_valid =
      (current.instance_policy_flags &
       ~rtcore::v05::typed_primitive::kSupportedInstancePolicyMask) == 0 &&
      !((current.instance_policy_flags &
         rtcore::v05::typed_primitive::kInstanceForceOpaque) != 0 &&
        (current.instance_policy_flags &
         rtcore::v05::typed_primitive::kInstanceForceNoOpaque) != 0);
  const bool instance_valid =
      policy_valid &&
      ((as_type == rtcore::v05::typed_blas::kAsTypeBlas &&
        current.instance_metadata_ref != 0) ||
       (as_type == rtcore::v05::typed_instance::kAsTypeTlas &&
        current.instance_metadata_ref == 0 && current.instance_index == 0 &&
        current.instance_custom_index == 0 &&
        current.instance_sbt_contribution == 0 &&
        current.instance_policy_flags == 0));
  if (!instance_valid) return false;
  *hit = hot;
  *instance = current;
  return true;
}

}  // namespace

bool keys_equal(const live_operation_key_v1 &left,
                const live_operation_key_v1 &right) {
  return key_valid(left) && key_valid(right) &&
         identities_equal(left.identity, right.identity) &&
         left.private_slot_base_address == right.private_slot_base_address &&
         left.private_layout_profile_id == right.private_layout_profile_id &&
         left.bvh_format_profile_id == right.bvh_format_profile_id &&
         left.reservation_generation == right.reservation_generation &&
         left.storage_profile == right.storage_profile &&
         left.consumer == right.consumer && left.operation == right.operation &&
         left.completion_reason == right.completion_reason;
}

status_kind prepare_read_requests(const read_input_v1 &input,
                                  read_request_plan_v1 *plan) {
  if (plan == NULL) return kStatusInvalidArgument;
  *plan = read_request_plan_v1();
  if (!owner_valid(input.owner) ||
      (input.frontier_sector_mask & ~0x7u) != 0) {
    return kStatusInvalidOwner;
  }
  if (input.private_slot_base_address == 0 ||
      input.private_slot_base_address % kSectorBytes != 0 ||
      input.operation_sequence == 0 || input.reservation_generation == 0 ||
      input.bvh_format_profile_id != kGenRtBvhFormatProfileId ||
      input.storage_profile !=
          rtcore::v05::private_storage::kProfileGeneration2Shared352 ||
      input.completion_reason != operand_plan::kCompletionReasonNone ||
      input.memory_op_seq_base == 0) {
    return kStatusInvalidOperation;
  }
  const bool target_fill =
      input.destination == RTCORE_MEMORY_DESTINATION_TARGET_QUEUE_FILL;
  const bool software_resume_fill =
      input.consumer == operand_plan::kConsumerResubmitApply &&
      input.operation == operand_plan::kOperationPrimitiveResume &&
      input.destination ==
          RTCORE_MEMORY_DESTINATION_PRIVATE_BOUNDARY_FILL;
  if (!target_fill && !software_resume_fill) {
    return kStatusInvalidDestination;
  }
  read_request_v1 request = {};
  request.consumer = candidate_consumer(input.consumer, input.operation);
  request.frontier_sector_mask = input.frontier_sector_mask;
  request.optional_base_sector_mask =
      input.optional_base_sector_mask;
  read_request_plan_v1 prepared = {};
  if (request.consumer == kConsumerInvalid ||
      make_read_plan(input.private_layout_profile_id ? input.private_layout_profile_id : kPrivateLayoutProfileId, request,
                     &prepared.operand_plan) !=
          private_state_352::kStatusOk ||
      prepared.operand_plan.read_count == 0 ||
      prepared.operand_plan.read_count > kMaxReadRequests) {
    return kStatusInvalidPlan;
  }
  prepared.key.identity = make_identity(input.owner,
                                        input.operation_sequence);
  prepared.key.private_slot_base_address = input.private_slot_base_address;
  prepared.key.private_layout_profile_id = input.private_layout_profile_id ? input.private_layout_profile_id : kPrivateLayoutProfileId;
  prepared.key.bvh_format_profile_id = input.bvh_format_profile_id;
  prepared.key.reservation_generation = input.reservation_generation;
  prepared.key.storage_profile = input.storage_profile;
  prepared.key.consumer = input.consumer;
  prepared.key.operation = input.operation;
  prepared.key.completion_reason = input.completion_reason;
  if (!key_valid(prepared.key)) return kStatusInvalidPlan;
  prepared.collector.key = prepared.key;
  prepared.collector.required_count = prepared.operand_plan.read_count;
  prepared.collector.initialized = 1;
  for (uint8_t index = 0; index < prepared.operand_plan.read_count; ++index) {
    const sector_read_v1 &read = prepared.operand_plan.reads[index];
    prepared.collector.sector_indices[index] = read.sector_index;
    prepared.collector.required_sector_mask = static_cast<uint16_t>(
        prepared.collector.required_sector_mask |
        (uint16_t{1} << read.sector_index));
    rtcore_memory_unit_request_snapshot &memory = prepared.requests[index];
    memory.valid = true;
    memory.address_space = RTCORE_MEMORY_ADDRESS_SPACE_SHARED;
    memory.operation = RTCORE_MEMORY_OPERATION_READ;
    memory.destination = input.destination;
    memory.response_target = kResponseTargetRtcore;
    memory.owner_hw_sid = input.owner.owner_hw_sid;
    memory.rt_request_id = input.owner.request_identity;
    memory.lane_id = input.owner.lane_id;
    memory.resident_warp_id = input.owner.resident_warp_id;
    memory.request_generation = input.owner.generation;
    memory.private_slot_id = input.owner.private_slot_id;
    memory.memory_op_seq = input.memory_op_seq_base + index;
    memory.chunk_id = index;
    memory.chunk_count = prepared.operand_plan.read_count;
    memory.access_kind = RTCORE_MEMORY_ACCESS_PRIVATE_STATE_352_READ;
    memory.aligned_32b_addr =
        input.private_slot_base_address + read.slot_byte_offset;
    memory.byte_mask = 0xffffffffu;
    memory.semantic_useful_byte_count =
        semantic_useful_bytes_for_read(input, request.consumer,
                                       read.sector_index);
    memory.semantic_useful_byte_count_valid = 1;
    memory.is_write = false;
    memory.issue_cycle = input.issue_cycle;
    rtcore_v05_private_state_384_read_transport_snapshot &transport =
        memory.v05_private_state_384_read;
    transport.private_slot_base_address = input.private_slot_base_address;
    transport.operation_sequence = input.operation_sequence;
    transport.private_layout_profile_id = input.private_layout_profile_id ? input.private_layout_profile_id : kPrivateLayoutProfileId;
    transport.bvh_format_profile_id = input.bvh_format_profile_id;
    transport.reservation_generation = input.reservation_generation;
    transport.consumer = input.consumer;
    transport.operation_kind = input.operation;
    transport.completion_reason = input.completion_reason;
    transport.read_index = index;
    transport.read_count = prepared.operand_plan.read_count;
    transport.storage_profile = input.storage_profile;
    transport.valid = 1;
    transport.memory_op_seq_base = input.memory_op_seq_base;
  }
  prepared.request_count = prepared.operand_plan.read_count;
  prepared.valid = 1;
  *plan = prepared;
  return kStatusOk;
}

status_kind prepare_explicit_sector_reads(
    const read_input_v1 &input, uint16_t sector_mask,
    read_request_plan_v1 *plan) {
  if (plan == NULL) return kStatusInvalidArgument;
  *plan = read_request_plan_v1();
  if (!owner_valid(input.owner) || sector_mask == 0 ||
      (sector_mask & ~uint16_t{0x07ff}) != 0 ||
      input.private_slot_base_address == 0 ||
      input.private_slot_base_address % kSectorBytes != 0 ||
      input.operation_sequence == 0 || input.reservation_generation == 0 ||
      input.bvh_format_profile_id != kGenRtBvhFormatProfileId ||
      input.storage_profile !=
          rtcore::v05::private_storage::kProfileGeneration2Shared352 ||
      input.completion_reason != operand_plan::kCompletionReasonNone ||
      input.memory_op_seq_base == 0 ||
      input.destination != RTCORE_MEMORY_DESTINATION_TARGET_QUEUE_FILL ||
      input.consumer != operand_plan::kConsumerStack ||
      (input.operation != operand_plan::kOperationStackEntries &&
       input.operation != operand_plan::kOperationStackCrossAsReturn)) {
    return kStatusInvalidOperation;
  }
  read_request_plan_v1 prepared = {};
  prepared.key.identity = make_identity(input.owner,
                                        input.operation_sequence);
  prepared.key.private_slot_base_address = input.private_slot_base_address;
  prepared.key.private_layout_profile_id = input.private_layout_profile_id ? input.private_layout_profile_id : kPrivateLayoutProfileId;
  prepared.key.bvh_format_profile_id = input.bvh_format_profile_id;
  prepared.key.reservation_generation = input.reservation_generation;
  prepared.key.storage_profile = input.storage_profile;
  prepared.key.consumer = input.consumer;
  prepared.key.operation = input.operation;
  prepared.key.completion_reason = input.completion_reason;
  if (!key_valid(prepared.key)) return kStatusInvalidPlan;
  prepared.operand_plan.private_layout_profile_id = input.private_layout_profile_id ? input.private_layout_profile_id : kPrivateLayoutProfileId;
  prepared.operand_plan.consumer = kConsumerFrontierControl;
  prepared.collector.key = prepared.key;
  prepared.collector.initialized = 1;
  for (uint8_t sector = 0; sector < kSectorCount; ++sector) {
    if ((sector_mask & (uint16_t{1} << sector)) == 0) continue;
    const uint8_t index = prepared.operand_plan.read_count++;
    sector_read_v1 &read = prepared.operand_plan.reads[index];
    read.sector_index = sector;
    read.slot_byte_offset = static_cast<uint16_t>(sector * kSectorBytes);
    read.byte_count = kSectorBytes;
    prepared.collector.sector_indices[index] = sector;
    prepared.collector.required_sector_mask = static_cast<uint16_t>(
        prepared.collector.required_sector_mask | (uint16_t{1} << sector));
    rtcore_memory_unit_request_snapshot &memory = prepared.requests[index];
    memory.valid = true;
    memory.address_space = RTCORE_MEMORY_ADDRESS_SPACE_SHARED;
    memory.operation = RTCORE_MEMORY_OPERATION_READ;
    memory.destination = input.destination;
    memory.response_target = kResponseTargetRtcore;
    memory.owner_hw_sid = input.owner.owner_hw_sid;
    memory.rt_request_id = input.owner.request_identity;
    memory.lane_id = input.owner.lane_id;
    memory.resident_warp_id = input.owner.resident_warp_id;
    memory.request_generation = input.owner.generation;
    memory.private_slot_id = input.owner.private_slot_id;
    memory.memory_op_seq = input.memory_op_seq_base + index;
    memory.chunk_id = index;
    memory.access_kind = RTCORE_MEMORY_ACCESS_PRIVATE_STATE_352_READ;
    memory.aligned_32b_addr = input.private_slot_base_address +
                              static_cast<uint64_t>(sector) * kSectorBytes;
    memory.byte_mask = 0xffffffffu;
    memory.semantic_useful_byte_count =
        semantic_useful_bytes_for_read(
            input, input.operation == operand_plan::kOperationStackCrossAsReturn
                       ? kConsumerCrossAs
                       : kConsumerFrontierControl,
            sector);
    memory.semantic_useful_byte_count_valid = 1;
    memory.is_write = false;
    memory.issue_cycle = input.issue_cycle;
    rtcore_v05_private_state_384_read_transport_snapshot &transport =
        memory.v05_private_state_384_read;
    transport.private_slot_base_address = input.private_slot_base_address;
    transport.operation_sequence = input.operation_sequence;
    transport.private_layout_profile_id = input.private_layout_profile_id ? input.private_layout_profile_id : kPrivateLayoutProfileId;
    transport.bvh_format_profile_id = input.bvh_format_profile_id;
    transport.reservation_generation = input.reservation_generation;
    transport.consumer = input.consumer;
    transport.operation_kind = input.operation;
    transport.completion_reason = input.completion_reason;
    transport.read_index = index;
    transport.storage_profile = input.storage_profile;
    transport.valid = 1;
    transport.memory_op_seq_base = input.memory_op_seq_base;
  }
  prepared.operand_plan.read_count =
      static_cast<uint8_t>(__builtin_popcount(sector_mask));
  prepared.collector.required_count = prepared.operand_plan.read_count;
  prepared.request_count = prepared.operand_plan.read_count;
  for (uint8_t index = 0; index < prepared.request_count; ++index) {
    prepared.requests[index].chunk_count = prepared.request_count;
    prepared.requests[index].v05_private_state_384_read.read_count =
        prepared.request_count;
  }
  prepared.valid = 1;
  *plan = prepared;
  return kStatusOk;
}

status_kind accept_read_response_bytes(
    const rtcore_memory_unit_request_snapshot &request,
    const uint8_t *payload, size_t payload_byte_count,
    collector_v1 *collector) {
  if (payload == NULL || collector == NULL ||
      payload_byte_count != kSectorBytes || collector->initialized != 1 ||
      collector->failed != 0 || !key_valid(collector->key) ||
      !request.valid ||
      request.address_space != RTCORE_MEMORY_ADDRESS_SPACE_SHARED ||
      request.operation != RTCORE_MEMORY_OPERATION_READ ||
      (request.destination != RTCORE_MEMORY_DESTINATION_TARGET_QUEUE_FILL &&
       !(collector->key.consumer ==
             operand_plan::kConsumerResubmitApply &&
         collector->key.operation ==
             operand_plan::kOperationPrimitiveResume &&
         request.destination ==
             RTCORE_MEMORY_DESTINATION_PRIVATE_BOUNDARY_FILL)) ||
      request.access_kind != RTCORE_MEMORY_ACCESS_PRIVATE_STATE_352_READ ||
      request.is_write || request.byte_mask != 0xffffffffu ||
      request.v05_private_state_384_read.valid != 1 ||
      request.v05_private_state_384_read.private_layout_profile_id !=
          collector->key.private_layout_profile_id ||
      request.v05_private_state_384_read.read_index >=
          collector->required_count ||
      request.v05_private_state_384_read.read_count !=
          collector->required_count) {
    return kStatusMalformedTransport;
  }
  live_operation_key_v1 observed = {};
  observed.identity.owner_hw_sid = request.owner_hw_sid;
  observed.identity.resident_warp_id = request.resident_warp_id;
  observed.identity.request_identity = request.rt_request_id;
  observed.identity.request_generation = request.request_generation;
  observed.identity.private_slot_id = request.private_slot_id;
  observed.identity.operation_sequence =
      request.v05_private_state_384_read.operation_sequence;
  observed.identity.lane_id = static_cast<uint8_t>(request.lane_id);
  observed.private_slot_base_address =
      request.v05_private_state_384_read.private_slot_base_address;
  observed.private_layout_profile_id =
      request.v05_private_state_384_read.private_layout_profile_id;
  observed.bvh_format_profile_id =
      request.v05_private_state_384_read.bvh_format_profile_id;
  observed.reservation_generation =
      request.v05_private_state_384_read.reservation_generation;
  observed.storage_profile =
      request.v05_private_state_384_read.storage_profile;
  observed.consumer = request.v05_private_state_384_read.consumer;
  observed.operation = request.v05_private_state_384_read.operation_kind;
  observed.completion_reason =
      request.v05_private_state_384_read.completion_reason;
  if (!keys_equal(observed, collector->key)) {
    return kStatusResponseRejected;
  }
  const uint8_t read_index =
      request.v05_private_state_384_read.read_index;
  const uint8_t sector = collector->sector_indices[read_index];
  const uint16_t bit = static_cast<uint16_t>(uint16_t{1} << sector);
  if ((collector->required_sector_mask & bit) == 0 ||
      (collector->received_sector_mask & bit) != 0 ||
      request.aligned_32b_addr !=
          collector->key.private_slot_base_address +
              static_cast<uint64_t>(sector) * kSectorBytes ||
      request.chunk_id != read_index ||
      request.chunk_count != collector->required_count) {
    return kStatusResponseRejected;
  }
  std::memcpy(collector->sector_payloads[read_index], payload,
              kSectorBytes);
  collector->received_sector_mask = static_cast<uint16_t>(
      collector->received_sector_mask | bit);
  ++collector->received_count;
  return kStatusOk;
}

bool responses_complete(const collector_v1 &collector) {
  return collector.initialized == 1 && collector.failed == 0 &&
         collector.required_count != 0 &&
         collector.received_count == collector.required_count &&
         collector.received_sector_mask == collector.required_sector_mask;
}

status_kind materialize(const collector_v1 &collector,
                        materialized_projection_v1 *projection) {
  if (projection == NULL) return kStatusInvalidArgument;
  *projection = materialized_projection_v1();
  if (!responses_complete(collector)) return kStatusIncompleteResponses;
  const uint8_t *p0 = find_sector(collector, 0);
  const uint8_t *p1 = find_sector(collector, 1);
  const uint8_t *p2 = find_sector(collector, 2);
  const uint8_t *p3 = find_sector(collector, 3);
  const bool stored_inverse = collector.key.private_layout_profile_id == kInverseLayoutProfileId;
  if (p0 == NULL || p1 == NULL || (stored_inverse && p3 == NULL)) return kStatusIncompleteResponses;
  materialized_projection_v1 decoded = {};
  uint8_t cull_mask = 0;
  uint8_t as_type = 0;
  if (!decode_ray(p0, stored_inverse ? p3 + 12 : NULL, &decoded.root.mutable_ray) ||
      !decode_as(p1, &decoded.root.decode_context, &cull_mask, &as_type)) {
    return kStatusInvalidEncoding;
  }
  if (p2 != NULL) {
    if (!decode_hot_and_instance(
            p2, as_type, stored_inverse, &decoded.root.committed_hit,
            &decoded.current_instance) ||
        (decoded.root.committed_hit.valid != 0 &&
         (decoded.root.committed_hit.hit_t <
              decoded.root.mutable_ray.t_min ||
          decoded.root.committed_hit.hit_t >
              decoded.root.mutable_ray.t_max))) {
      return kStatusInvalidEncoding;
    }
    decoded.committed_hot_only = 1;
  }
  if (p3 != NULL) {
    decoded.ray_policy.ray_flags = load_u32(p3 + 0);
    decoded.tlas_build_generation = load_u32(p3 + 4);
    decoded.blas_build_generation = load_u32(p3 + 8);
    decoded.ray_policy.cull_mask = cull_mask;
    if ((!stored_inverse && !bytes_are_zero(p3 + 12, 20)) ||
        decoded.tlas_build_generation == 0 ||
        (as_type == rtcore::v05::typed_blas::kAsTypeBlas
             ? decoded.blas_build_generation == 0
             : decoded.blas_build_generation != 0) ||
        (decoded.ray_policy.ray_flags &
         ~rtcore::v05::typed_primitive::kSupportedRayFlagMask) != 0) {
      return kStatusInvalidEncoding;
    }
    decoded.ray_policy_from_private = 1;
  }
  if (collector.key.consumer == operand_plan::kConsumerNode) {
    if (p2 == NULL || (!stored_inverse && p3 != NULL)) return kStatusInvalidEncoding;
  } else if (collector.key.consumer == operand_plan::kConsumerPrimitive) {
    if (p2 == NULL || p3 == NULL ||
        as_type != rtcore::v05::typed_blas::kAsTypeBlas ||
        decoded.current_instance.instance_metadata_ref == 0) {
      return kStatusInvalidEncoding;
    }
  } else if (collector.key.consumer == operand_plan::kConsumerInstance) {
    if (p2 == NULL || p3 == NULL ||
        as_type != rtcore::v05::typed_instance::kAsTypeTlas) {
      return kStatusInvalidEncoding;
    }
  } else {
    return kStatusInvalidEncoding;
  }
  if (stored_inverse && rtcore::simulator_profile::gate_enabled("VULKAN_SIM_RTCORE_TEST_MEMORY_EFFECTS")) {
    std::printf("GPGPU-Sim SHARED_INVERSE_OPERAND owner_hw_sid=%u request=%u operation_seq=%u consumer=%u mask=0x%03x d0=0x%08x d1=0x%08x d2=0x%08x i0=0x%08x i1=0x%08x i2=0x%08x\n",
      collector.key.identity.owner_hw_sid, collector.key.identity.request_identity,
      collector.key.identity.operation_sequence, collector.key.consumer, collector.required_sector_mask,
      load_u32(p0+12),load_u32(p0+16),load_u32(p0+20),load_u32(p3+12),load_u32(p3+16),load_u32(p3+20));
  }
  *projection = decoded;
  return kStatusOk;
}

status_kind materialize_persistent(
    const collector_v1 &collector,
    const request_control_v1 &control,
    persistent_state_v1 *state) {
  if (state == NULL) return kStatusInvalidArgument;
  *state = persistent_state_v1();
  if (!responses_complete(collector)) return kStatusIncompleteResponses;
  image_v1 image = {};
  for (uint8_t index = 0; index < collector.required_count; ++index) {
    const uint8_t sector = collector.sector_indices[index];
    if (sector >= kSectorCount ||
        (collector.received_sector_mask &
         (uint16_t{1} << sector)) == 0) {
      return kStatusIncompleteResponses;
    }
    std::memcpy(image.bytes + sector * kSectorBytes,
                collector.sector_payloads[index], kSectorBytes);
  }
  return decode_image(collector.key.private_layout_profile_id,
                      kGenRtBvhFormatProfileId, image, control, state) ==
                 private_state_352::kStatusOk
             ? kStatusOk
             : kStatusInvalidEncoding;
}

status_kind export_collected_snapshot(
    const collector_v1 &collector,
    rtcore::v05::operation_field_contract::private_snapshot_v1 *snapshot) {
  if (snapshot == NULL) return kStatusInvalidArgument;
  *snapshot =
      rtcore::v05::operation_field_contract::private_snapshot_v1();
  if (!responses_complete(collector)) return kStatusIncompleteResponses;
  for (uint8_t index = 0; index < collector.required_count; ++index) {
    const uint8_t sector = collector.sector_indices[index];
    if (sector >= kSectorCount ||
        (collector.received_sector_mask &
         (uint16_t{1} << sector)) == 0) {
      return kStatusIncompleteResponses;
    }
    std::memcpy(snapshot->sectors[sector],
                collector.sector_payloads[index], kSectorBytes);
    snapshot->valid_sector_mask = static_cast<uint16_t>(
        snapshot->valid_sector_mask | (uint16_t{1} << sector));
  }
  return kStatusOk;
}

status_kind materialize_software_resume(
    const collector_v1 &collector, uint8_t completion_reason,
    software_resume_projection_v1 *projection) {
  namespace materializer =
      rtcore::v05::private_state_384::operand_materializer;
  namespace typed_primitive = rtcore::v05::typed_primitive;
  if (projection == NULL) return kStatusInvalidArgument;
  *projection = software_resume_projection_v1();
  if (!responses_complete(collector) ||
      collector.key.consumer != operand_plan::kConsumerResubmitApply ||
      collector.key.operation != operand_plan::kOperationPrimitiveResume ||
      (completion_reason !=
           operand_plan::kCompletionReasonAnyHitRequired &&
       completion_reason !=
           operand_plan::kCompletionReasonIntersectionRequired) ||
      collector.required_sector_mask !=
          static_cast<uint16_t>((uint16_t{1} << 2) |
                                (uint16_t{1} << 7) |
                                (uint16_t{1} << 8))) {
    return kStatusInvalidEncoding;
  }
  const uint8_t *p2 = find_sector(collector, 2);
  const uint8_t *p7 = find_sector(collector, 7);
  const uint8_t *p8 = find_sector(collector, 8);
  if (p2 == NULL || p7 == NULL || p8 == NULL ||
      (collector.key.private_layout_profile_id != kInverseLayoutProfileId && !bytes_are_zero(p2 + 20, 4)) || p2[24] > 1 ||
      !bytes_are_zero(p2 + 25, 3)) {
    return kStatusInvalidEncoding;
  }

  software_resume_projection_v1 decoded = {};
  std::memcpy(decoded.current_instance_hot_sector, p2, kSectorBytes);
  decoded.committed_hot.valid = p2[24];
  decoded.committed_hot.hit_t = load_fp32(p2 + 28);
  if ((decoded.committed_hot.valid != 0 &&
       !std::isfinite(decoded.committed_hot.hit_t)) ||
      (decoded.committed_hot.valid == 0 && load_u32(p2 + 28) != 0)) {
    return kStatusInvalidEncoding;
  }

  materializer::software_boundary_v1 &boundary = decoded.boundary;
  boundary.reason = completion_reason;
  typed_primitive::primitive_identity_policy_facts_v0 &identity =
      boundary.identity_and_policy;
  identity.instance_metadata_ref = load_u64(p7 + 0);
  identity.primitive_index = load_u32(p7 + 8);
  identity.geometry_index = load_u32(p7 + 12);
  identity.instance_index = load_u32(p7 + 16);
  identity.instance_custom_index = load_u32(p7 + 20);
  identity.instance_sbt_contribution = load_u32(p7 + 24);
  identity.geometry_type = p7[28];
  identity.geometry_policy_flags = p7[29];
  identity.instance_policy_flags = p7[30];
  identity.effective_policy_flags = p7[31];
  if (identity.instance_metadata_ref == 0 ||
      identity.geometry_type == typed_primitive::kGeometryTypeInvalid ||
      identity.geometry_type > typed_primitive::kGeometryTypeProcedural ||
      (identity.geometry_policy_flags & ~uint8_t{0x1}) != 0 ||
      !valid_instance_policy(identity.instance_policy_flags) ||
      (identity.effective_policy_flags & ~uint8_t{0x1}) != 0 ||
      (identity.instance_sbt_contribution & 0xff000000u) != 0) {
    return kStatusInvalidEncoding;
  }
  if (completion_reason ==
      operand_plan::kCompletionReasonAnyHitRequired) {
    if (identity.geometry_type != typed_primitive::kGeometryTypeTriangle) {
      return kStatusInvalidEncoding;
    }
    typed_primitive::triangle_hit_facts_v0 &hit =
        boundary.reason_facts.triangle_hit;
    hit.hit_t_bits = load_u32(p8 + 0);
    hit.bary_vertex1_bits = load_u32(p8 + 4);
    hit.bary_vertex2_bits = load_u32(p8 + 8);
    hit.hit_kind = p8[12];
    std::memcpy(hit.reserved_zero, p8 + 13, 3);
    if (!std::isfinite(load_fp32(p8 + 0)) ||
        (hit.hit_kind != typed_primitive::kHitKindFrontFacing &&
         hit.hit_kind != typed_primitive::kHitKindBackFacing) ||
        !bytes_are_zero(hit.reserved_zero, sizeof(hit.reserved_zero))) {
      return kStatusInvalidEncoding;
    }
  } else {
    if (identity.geometry_type != typed_primitive::kGeometryTypeProcedural) {
      return kStatusInvalidEncoding;
    }
    typed_primitive::intersection_boundary_facts_v0 &intersection =
        boundary.reason_facts.intersection;
    intersection.boundary_ray_tmax_bits = load_u32(p8 + 0);
    intersection.reserved_zero = load_u32(p8 + 4);
    if (!std::isfinite(load_fp32(p8 + 0)) ||
        intersection.reserved_zero != 0 ||
        !bytes_are_zero(p8 + 8, 8)) {
      return kStatusInvalidEncoding;
    }
  }
  boundary.primitive_resume.leaf_fetch_address = load_u64(p8 + 16);
  boundary.primitive_resume.remaining_slot_mask = load_u64(p8 + 24);
  if (boundary.primitive_resume.remaining_slot_mask == 0) {
    if (boundary.primitive_resume.leaf_fetch_address != 0) {
      return kStatusInvalidEncoding;
    }
  } else if (boundary.primitive_resume.leaf_fetch_address == 0 ||
             (boundary.primitive_resume.leaf_fetch_address &
              uint64_t{0x3f}) != 0) {
    return kStatusInvalidEncoding;
  }
  *projection = decoded;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusInvalidOwner: return "invalid_owner";
    case kStatusInvalidOperation: return "invalid_operation";
    case kStatusInvalidDestination: return "invalid_destination";
    case kStatusInvalidPlan: return "invalid_plan";
    case kStatusMalformedTransport: return "malformed_transport";
    case kStatusResponseRejected: return "response_rejected";
    case kStatusIncompleteResponses: return "incomplete_responses";
    case kStatusInvalidEncoding: return "invalid_encoding";
  }
  return "unknown";
}

}  // namespace live_bridge
}  // namespace private_state_352
}  // namespace v05
}  // namespace rtcore
