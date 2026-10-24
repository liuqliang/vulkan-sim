#include "rtcore_bvh_parent32.h"
#include "rtcore_v05_operation_field_contract.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace rtcore {
namespace v05 {
namespace operation_field_contract {
namespace {

static const uint8_t E = kRoleExecutionRequired;
static const uint8_t T = kRoleTransitionRequired;
static const uint8_t P = kRolePreserveOnly;
static const uint8_t V = kRoleValidationOnly;

static const operation_contract_v1 kContracts[kOperationCount] = {
    {kOperationNodeOrdinary, {E, E, V, E, T, T, T, T, T, P, P}},
    {kOperationPrimitiveOrdinary, {E, E, E, E, E, T, T, T, T, P, P}},
    {kOperationInstanceOrdinary, {E, E, V, T, E, E, V, T, T, P, P}},
    {kOperationNodeMultiChild, {T, T, P, T, T, T, T, E, E, P, P}},
    {kOperationInstanceEnterBlas, {E, E, E, T, T, E, E, E, P, P, E}},
    {kOperationFrontierConsume, {P, T, P, T, T, T, T, E, P, P, P}},
    {kOperationFrontierParentBailout, {P, E, P, T, T, E, E, E, P, P, P}},
    {kOperationFrontierCrossAsReturn, {T, T, T, T, T, E, T, E, P, P, E}},
    {kOperationFrontierRecoveryComplete, {P, P, P, T, P, P, P, V, P, P, P}},
    {kOperationSoftwareResume, {V, T, V, E, T, T, T, P, P, E, P}},
    {kOperationTerminalPublication, {P, P, P, T, P, P, P, P, P, P, P}},
};

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

uint32_t load_u32(const uint8_t *bytes) {
  uint32_t value = 0;
  for (uint8_t index = 0; index < 4; ++index) {
    value |= static_cast<uint32_t>(bytes[index]) << (8 * index);
  }
  return value;
}

uint64_t load_u64(const uint8_t *bytes) {
  uint64_t value = 0;
  for (uint8_t index = 0; index < 8; ++index) {
    value |= static_cast<uint64_t>(bytes[index]) << (8 * index);
  }
  return value;
}

float load_fp32(const uint8_t *bytes) {
  const uint32_t bits = load_u32(bytes);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

bool decode_as(const uint8_t *bytes,
               rtcore::v05::typed_blas::as_decode_context_v0 *context,
               uint8_t *cull_mask) {
  if (bytes == NULL || context == NULL || cull_mask == NULL) return false;
  rtcore::v05::typed_blas::as_decode_context_v0 decoded = {};
  decoded.bvh_format_profile_id = private_state::kGenRtBvhFormatProfileId;
  decoded.as_object.object_id = load_u64(bytes + 0);
  decoded.device_base = load_u64(bytes + 8);
  decoded.device_range_bytes = load_u64(bytes + 16);
  decoded.as_object.generation = load_u32(bytes + 24);
  decoded.as_object.as_type = bytes[28];
  if (decoded.as_object.object_id == 0 || decoded.device_base == 0 ||
      decoded.device_range_bytes == 0 || decoded.as_object.generation == 0 ||
      (decoded.as_object.as_type != rtcore::v05::typed_blas::kAsTypeBlas &&
       decoded.as_object.as_type != 1) ||
      decoded.device_range_bytes >
          std::numeric_limits<uint64_t>::max() - decoded.device_base ||
      bytes[30] != 0 || bytes[31] != 0) {
    return false;
  }
  *cull_mask = bytes[29];
  *context = decoded;
  return true;
}

bool decode_parent_restore(
    const uint8_t sectors[2][private_state::kSectorBytes],
    private_state::shared_layout::parent_restore_state_v1 *parent) {
  if (sectors == NULL || parent == NULL) return false;
  private_state::shared_layout::parent_restore_state_v1 decoded = {};
  for (uint8_t component = 0; component < 3; ++component) {
    decoded.ray.origin[component] = load_fp32(sectors[0] + component * 4);
    decoded.ray.direction[component] =
        load_fp32(sectors[0] + 12 + component * 4);
  }
  decoded.ray.t_min = load_fp32(sectors[0] + 24);
  decoded.ray.t_max = load_fp32(sectors[0] + 28);
  rtcore::v05::typed_blas::as_decode_context_v0 context = {};
  uint8_t cull_mask = 0;
  if (!std::isfinite(decoded.ray.t_min) ||
      !std::isfinite(decoded.ray.t_max) ||
      decoded.ray.t_min > decoded.ray.t_max ||
      !decode_as(sectors[1], &context, &cull_mask) ||
      context.as_object.as_type != 1) {
    return false;
  }
  for (uint8_t component = 0; component < 3; ++component) {
    if (!std::isfinite(decoded.ray.origin[component]) ||
        !std::isfinite(decoded.ray.direction[component])) {
      return false;
    }
  }
  decoded.tlas_context.as_object_id = context.as_object.object_id;
  decoded.tlas_context.device_base = context.device_base;
  decoded.tlas_context.device_range_bytes = context.device_range_bytes;
  decoded.tlas_context.as_object_generation = context.as_object.generation;
  decoded.tlas_context.as_type = context.as_object.as_type;
  decoded.tlas_context.cull_mask = cull_mask;
  uint8_t canonical[private_state::shared_layout::kParentRestoreProjectionBytes] = {};
  if (private_state::shared_layout::encode_parent_restore_sparse_projection(
          decoded, canonical) != private_state::shared_layout::kStatusOk ||
      std::memcmp(canonical, sectors,
                  private_state::shared_layout::kParentRestoreProjectionBytes) !=
          0) {
    return false;
  }
  *parent = decoded;
  return true;
}

bool carrier_reserved_zero(const route_carrier_v1 &carrier) {
  return bytes_are_zero(carrier.reserved_zero,
                        sizeof(carrier.reserved_zero)) &&
         bytes_are_zero(carrier.committed_hot.reserved_zero,
                        sizeof(carrier.committed_hot.reserved_zero)) &&
         bytes_are_zero(carrier.ray_policy.reserved_zero,
                        sizeof(carrier.ray_policy.reserved_zero));
}

bool valid_hot(const private_state::hot_hit_v1 &hot) {
  return hot.valid <= 1 &&
         (hot.valid == 0 ? hot.hit_t == 0.0f : std::isfinite(hot.hit_t));
}

uint8_t frontier_sector(const private_state::request_control_v1 &control) {
  return control.stack_count == 0 ||
                 control.stack_top_ptr >= short_stack::kLogicalCapacity
             ? 0xffu
             : static_cast<uint8_t>(4 + control.stack_top_ptr / 2);
}

uint8_t active_ordinary_count(
    const private_state::request_control_v1 &control) {
  return control.stack_count < control.cross_as
             ? 0xffu
             : static_cast<uint8_t>(control.stack_count - control.cross_as);
}

bool active_context_matches_domain(
    const route_carrier_v1 &carrier,
    const private_state::request_control_v1 &control) {
  const uint8_t expected =
      control.active_domain == short_stack::kDomainBlas
          ? rtcore::v05::typed_blas::kAsTypeBlas
          : 1;
  return carrier.active_context_valid == 1 &&
         carrier.active_decode_context.bvh_format_profile_id ==
             private_state::kGenRtBvhFormatProfileId &&
         carrier.active_decode_context.as_object.as_type == expected &&
         carrier.active_decode_context.as_object.object_id != 0 &&
         carrier.active_decode_context.as_object.generation != 0 &&
         carrier.active_decode_context.device_base != 0 &&
         carrier.active_decode_context.device_range_bytes != 0;
}

bool carrier_valid_for_selected(
    const route_carrier_v1 &carrier,
    const private_state::request_control_v1 &control) {
  if (!carrier_reserved_zero(carrier) ||
      carrier.selected_entry_valid != 1 ||
      !short_stack::validate_entry(carrier.selected_entry) ||
      carrier.ray_policy_valid != 1 ||
      carrier.committed_hot_projection_valid != 1 ||
      !valid_hot(carrier.committed_hot) ||
      carrier.active_build_generation_valid != 1 ||
      carrier.active_build_generation == 0 ||
      carrier.tlas_build_generation_valid != 1 ||
      carrier.tlas_build_generation == 0 ||
      !active_context_matches_domain(carrier, control)) {
    return false;
  }
  const short_stack::entry_kind kind =
      short_stack::control_kind(carrier.selected_entry.control);
  return kind != short_stack::kEntryCrossAsReturn &&
         short_stack::control_domain(carrier.selected_entry.control) ==
             static_cast<short_stack::domain_kind>(control.active_domain) &&
         (control.active_domain != short_stack::kDomainTlas ||
          carrier.active_build_generation ==
              carrier.tlas_build_generation) &&
         (carrier.ray_policy.ray_flags &
          ~rtcore::v05::typed_primitive::kSupportedRayFlagMask) == 0;
}

bool reserved_control_matches(
    const private_state::request_control_v1 &pre,
    const private_state::request_control_v1 &reserved) {
  private_state::request_control_v1 expected = pre;
  expected.producer_operation_seq = reserved.producer_operation_seq;
  expected.lifecycle_state = private_state::kLifecycleOperandWait;
  expected.selected_slot_class = private_state::kSlotClassInvalid;
  expected.current_target_from_bootstrap = 0;
  expected.current_target_physical_index = 0;
  expected.current_target_valid = 0;
  return std::memcmp(&expected, &reserved, sizeof(expected)) == 0;
}

bool parent_edge_valid(const short_stack::parent_edge_v0 &edge) {
  return edge.root <= 1 &&
         bytes_are_zero(edge.reserved_zero, sizeof(edge.reserved_zero)) &&
         (edge.root != 0 ||
          (edge.parent_payload_offset != 0 &&
           (edge.parent_payload_offset & uint64_t{0x3f}) == 0 &&
           edge.parent_child_slot < rtcore::v05::typed_node::kMaxChildren));
}

short_stack::entry_v0 make_direct_entry(
    const short_stack::entry_v0 &selected,
    short_stack::domain_kind domain) {
  short_stack::entry_v0 direct = selected;
  direct.control = short_stack::make_control(
      short_stack::kEntryDirectTarget, domain,
      short_stack::control_child_anchor(selected.control), true, false);
  return direct;
}

bool make_selected_fetch(
    const short_stack::entry_v0 &selected,
    const rtcore::v05::typed_blas::as_decode_context_v0 &context,
    rtcore::v05::typed_node::selected_child_fetch_work_item_v0 *fetch,
    rtcore::v05::typed_node::replay_cursor_v0 *cursor) {
  if (fetch == NULL || cursor == NULL ||
      !short_stack::validate_entry(selected) ||
      short_stack::control_kind(selected.control) ==
          short_stack::kEntryCrossAsReturn) {
    return false;
  }
  *fetch = rtcore::v05::typed_node::selected_child_fetch_work_item_v0();
  fetch->child.payload_offset = selected.payload_offset;
  fetch->child.near_t_bits = selected.near_t_bits;
  fetch->child.payload_byte_count = selected.payload_byte_count;
  fetch->child.payload_kind = selected.payload_kind;
  fetch->child.child_slot =
      short_stack::control_child_anchor(selected.control);
  fetch->decode_context = context;
  *cursor = rtcore::v05::typed_node::replay_cursor_v0();
  const short_stack::entry_kind kind =
      short_stack::control_kind(selected.control);
  if (kind == short_stack::kEntrySameNodeReplay ||
      kind == short_stack::kEntryParentResume) {
    cursor->child_anchor = short_stack::control_child_anchor(selected.control);
    cursor->anchor_valid =
        short_stack::control_anchor_valid(selected.control) ? 1 : 0;
    cursor->inclusive =
        short_stack::control_inclusive(selected.control) ? 1 : 0;
  }
  return true;
}

bool pop_control(private_state::request_control_v1 *control) {
  if (control == NULL || control->stack_count == 0 ||
      control->stack_top_ptr >= short_stack::kLogicalCapacity) {
    return false;
  }
  const uint8_t physical = control->stack_top_ptr;
  const uint8_t bit = static_cast<uint8_t>(uint8_t{1} << physical);
  if ((control->entry_valid_mask & bit) == 0) return false;
  control->entry_valid_mask =
      static_cast<uint8_t>(control->entry_valid_mask & ~bit);
  --control->stack_count;
  control->stack_top_ptr =
      control->stack_count == 0
          ? 0
          : static_cast<uint8_t>((physical + 1) %
                                 short_stack::kLogicalCapacity);
  return true;
}

void publish_selected(const short_stack::entry_v0 &selected,
                      complex_transition_result_v1 *result) {
  result->next_target_entry = make_direct_entry(
      selected, static_cast<short_stack::domain_kind>(
                    result->next_control.active_domain));
  result->next_control.selected_slot_class =
      request_control::classify_entry(result->next_target_entry);
  result->next_control.current_target_valid = 1;
  result->next_control.current_target_from_bootstrap = 1;
  result->next_control.current_target_physical_index = 0;
  result->selected_valid = 1;
}

void publish_terminal(complex_transition_result_v1 *result) {
  result->next_control.selected_slot_class =
      private_state::kSlotClassInvalid;
  result->next_control.current_target_valid = 0;
  result->next_control.current_target_from_bootstrap = 0;
  result->next_control.current_target_physical_index = 0;
  result->terminal = 1;
}

void add_delta(private_delta_plan_v1 *plan, uint8_t sector,
               uint32_t byte_mask, const uint8_t *payload) {
  private_delta_v1 &write = plan->writes[plan->write_count++];
  write.sector_index = sector;
  write.byte_mask = byte_mask;
  if (payload != NULL) {
    std::memcpy(write.payload, payload, private_state::kSectorBytes);
  }
}

}  // namespace

const operation_contract_v1 *contract(operation_kind operation) {
  return operation < kOperationCount ? &kContracts[operation] : NULL;
}

field_role_kind role(operation_kind operation, field_kind field) {
  const operation_contract_v1 *entry = contract(operation);
  return entry != NULL && field < kFieldCount
             ? static_cast<field_role_kind>(entry->roles[field])
             : kRoleValidationOnly;
}

uint8_t delta_sector(field_kind field) {
  switch (field) {
    case kFieldMutableRay: return 0;
    case kFieldActiveAs: return 1;
    case kFieldCurrentInstance:
    case kFieldCommittedHot: return 2;
    case kFieldRayFlags:
    case kFieldTlasGeneration:
    case kFieldBlasGeneration: return 3;
    case kFieldCurrentFrontierEntry:
    case kFieldRemainingFrontierEntries:
    case kFieldBoundaryTransition:
    case kFieldParentRestore:
    case kFieldCount: return 0xffu;
  }
  return 0xffu;
}

uint32_t authorized_write_byte_mask(operation_kind operation,
                                    field_kind field) {
  if (operation != kOperationFrontierCrossAsReturn) return 0;
  switch (field) {
    case kFieldMutableRay: return 0xffffffffu;
    case kFieldActiveAs: return 0xffffffffu;
    case kFieldCurrentInstance: return 0x000fffffu;
    case kFieldBlasGeneration: return 0x00000f00u;
    case kFieldCommittedHot:
    case kFieldRayFlags:
    case kFieldTlasGeneration:
    case kFieldCurrentFrontierEntry:
    case kFieldRemainingFrontierEntries:
    case kFieldBoundaryTransition:
    case kFieldParentRestore:
    case kFieldCount: return 0;
  }
  return 0;
}

bool validate_contract_table() {
  for (uint8_t operation = 0; operation < kOperationCount; ++operation) {
    if (kContracts[operation].operation != operation) return false;
    for (uint8_t field = 0; field < kFieldCount; ++field) {
      if (kContracts[operation].roles[field] > kRoleValidationOnly) {
        return false;
      }
      const uint32_t write_mask = authorized_write_byte_mask(
          static_cast<operation_kind>(operation),
          static_cast<field_kind>(field));
      if (write_mask != 0 &&
          (kContracts[operation].roles[field] !=
               kRoleTransitionRequired ||
           delta_sector(static_cast<field_kind>(field)) == 0xffu)) {
        return false;
      }
    }
  }
  return true;
}

status_kind classify_complex_operation(
    const private_state::request_control_v1 &control,
    const route_carrier_v1 &carrier, operation_kind *operation) {
  if (operation == NULL) return kStatusInvalidArgument;
  if (private_state::validate_request_control(control) !=
          private_state::kStatusOk ||
      control.lifecycle_state != private_state::kLifecycleReady ||
      control.selected_slot_class !=
          private_state::kSlotClassFrontierControl ||
      control.current_target_valid != 1) {
    return kStatusInvalidControl;
  }
  if (control.stack_count == 0) {
    if (control.recovery_target_inflight != 1 || control.lost != 1 ||
        control.cross_as != 0 || control.active_domain !=
                                     short_stack::kDomainTlas) {
      return kStatusInvalidControl;
    }
    *operation = kOperationFrontierRecoveryComplete;
    return kStatusOk;
  }
  if (control.cross_as != 0 && control.stack_count == 1) {
    if (carrier.selected_entry_valid != 0 &&
        (!short_stack::validate_entry(carrier.selected_entry) ||
         short_stack::control_kind(carrier.selected_entry.control) !=
             short_stack::kEntryCrossAsReturn)) {
      return kStatusInvalidCarrier;
    }
    *operation = kOperationFrontierCrossAsReturn;
    return kStatusOk;
  }
  const uint8_t ordinary = active_ordinary_count(control);
  if (ordinary == 0xffu || ordinary == 0) return kStatusInvalidControl;
  *operation = control.lost != 0 && ordinary == 1
                   ? kOperationFrontierParentBailout
                   : kOperationFrontierConsume;
  return kStatusOk;
}

status_kind make_sparse_read_plan(
    operation_kind operation,
    const private_state::request_control_v1 &control,
    const route_carrier_v1 &carrier, sparse_read_plan_v1 *plan) {
  if (plan == NULL || operation < kOperationFrontierConsume ||
      operation > kOperationFrontierRecoveryComplete ||
      private_state::validate_request_control(control) !=
          private_state::kStatusOk) {
    return kStatusInvalidArgument;
  }
  operation_kind classified = kOperationCount;
  const status_kind classification =
      classify_complex_operation(control, carrier, &classified);
  if (classification != kStatusOk) return classification;
  if (classified != operation) return kStatusInvalidOperation;
  *plan = sparse_read_plan_v1();
  plan->operation = operation;
  uint16_t mask = 0;
  if (operation != kOperationFrontierRecoveryComplete &&
      carrier.selected_entry_valid != 1) {
    const uint8_t sector = frontier_sector(control);
    if (sector == 0xffu) return kStatusInvalidControl;
    mask = static_cast<uint16_t>(mask | (uint16_t{1} << sector));
  }
  if (operation == kOperationFrontierConsume ||
      operation == kOperationFrontierParentBailout) {
    if (carrier.active_context_valid != 1 ||
        carrier.ray_policy_valid != 1) {
      mask |= uint16_t{1} << 1;
    }
    if (carrier.ray_policy_valid != 1 ||
        carrier.active_build_generation_valid != 1 ||
        carrier.tlas_build_generation_valid != 1) {
      mask |= uint16_t{1} << 3;
    }
  } else if (operation == kOperationFrontierCrossAsReturn) {
    mask |= static_cast<uint16_t>((uint16_t{1} << 9) |
                                  (uint16_t{1} << 10));
    if (carrier.ray_policy_valid != 1 ||
        carrier.tlas_build_generation_valid != 1) {
      mask |= uint16_t{1} << 3;
    }
  }
  if (carrier.committed_hot_projection_valid != 1) {
    mask |= uint16_t{1} << 2;
  }
  plan->sector_mask = mask;
  plan->read_count = static_cast<uint8_t>(__builtin_popcount(mask));
  return kStatusOk;
}

status_kind hydrate_route_carrier(
    operation_kind operation,
    const private_state::request_control_v1 &control,
    const private_snapshot_v1 &snapshot, route_carrier_v1 *carrier,
    private_state::shared_layout::parent_restore_state_v1 *parent_restore,
    uint8_t parent_restore_sectors[2][private_state::kSectorBytes]) {
  if (carrier == NULL || parent_restore == NULL ||
      parent_restore_sectors == NULL ||
      (snapshot.valid_sector_mask & ~uint16_t{0x07ff}) != 0 ||
      !bytes_are_zero(snapshot.reserved_zero,
                      sizeof(snapshot.reserved_zero))) {
    return kStatusInvalidArgument;
  }
  const uint8_t selected_sector = frontier_sector(control);
  if (carrier->selected_entry_valid != 1 && selected_sector != 0xffu &&
      (snapshot.valid_sector_mask &
       (uint16_t{1} << selected_sector)) != 0) {
    const uint8_t half = static_cast<uint8_t>(control.stack_top_ptr & 1u);
    std::memcpy(&carrier->selected_entry,
                snapshot.sectors[selected_sector] + half *
                    sizeof(short_stack::entry_v0),
                sizeof(short_stack::entry_v0));
    if (!short_stack::validate_entry(carrier->selected_entry)) {
      return kStatusInvalidPrivateEncoding;
    }
    carrier->selected_entry_valid = 1;
  }
  if ((snapshot.valid_sector_mask & (uint16_t{1} << 1)) != 0) {
    uint8_t cull_mask = 0;
    rtcore::v05::typed_blas::as_decode_context_v0 context = {};
    if (!decode_as(snapshot.sectors[1], &context, &cull_mask)) {
      return kStatusInvalidPrivateEncoding;
    }
    if (carrier->active_context_valid != 0 &&
        std::memcmp(&carrier->active_decode_context, &context,
                    sizeof(context)) != 0) {
      return kStatusInvalidCarrier;
    }
    carrier->active_decode_context = context;
    carrier->active_context_valid = 1;
    if (carrier->ray_policy_valid != 0 &&
        carrier->ray_policy.cull_mask != cull_mask) {
      return kStatusInvalidCarrier;
    }
    carrier->ray_policy.cull_mask = cull_mask;
  }
  if ((snapshot.valid_sector_mask & (uint16_t{1} << 2)) != 0) {
    const uint8_t *p2 = snapshot.sectors[2];
    private_state::hot_hit_v1 hot = {};
    hot.valid = p2[24];
    hot.hit_t = load_fp32(p2 + 28);
    if (p2[24] > 1 || !bytes_are_zero(p2 + 25, 3) ||
        !valid_hot(hot)) {
      return kStatusInvalidPrivateEncoding;
    }
    if (carrier->committed_hot_projection_valid != 0 &&
        (carrier->committed_hot.valid != hot.valid ||
         carrier->committed_hot.hit_t != hot.hit_t)) {
      return kStatusInvalidCarrier;
    }
    carrier->committed_hot = hot;
    carrier->committed_hot_projection_valid = 1;
  }
  if ((snapshot.valid_sector_mask & (uint16_t{1} << 3)) != 0) {
    const uint8_t *p3 = snapshot.sectors[3];
    const uint32_t flags = load_u32(p3 + 0);
    const uint32_t tlas = load_u32(p3 + 4);
    const uint32_t blas = load_u32(p3 + 8);
    if (!bytes_are_zero(p3 + 12, 20) || tlas == 0 ||
        (flags & ~rtcore::v05::typed_primitive::kSupportedRayFlagMask) != 0 ||
        (control.active_domain == short_stack::kDomainBlas
             ? blas == 0
             : blas != 0)) {
      return kStatusInvalidPrivateEncoding;
    }
    if (carrier->ray_policy_valid != 0 &&
        carrier->ray_policy.ray_flags != flags) {
      return kStatusInvalidCarrier;
    }
    carrier->ray_policy.ray_flags = flags;
    carrier->ray_policy_valid = 1;
    if (carrier->tlas_build_generation_valid != 0 &&
        carrier->tlas_build_generation != tlas) {
      return kStatusInvalidCarrier;
    }
    carrier->tlas_build_generation = tlas;
    carrier->tlas_build_generation_valid = 1;
    const uint32_t active = control.active_domain == short_stack::kDomainBlas
                                ? blas
                                : tlas;
    if (carrier->active_build_generation_valid != 0 &&
        carrier->active_build_generation != active) {
      return kStatusInvalidCarrier;
    }
    carrier->active_build_generation = active;
    carrier->active_build_generation_valid = 1;
  }
  const uint16_t parent_mask = static_cast<uint16_t>(
      (uint16_t{1} << 9) | (uint16_t{1} << 10));
  if ((snapshot.valid_sector_mask & parent_mask) != 0) {
    if ((snapshot.valid_sector_mask & parent_mask) != parent_mask ||
        operation != kOperationFrontierCrossAsReturn) {
      return kStatusInvalidPrivateEncoding;
    }
    std::memcpy(parent_restore_sectors[0], snapshot.sectors[9],
                private_state::kSectorBytes);
    std::memcpy(parent_restore_sectors[1], snapshot.sectors[10],
                private_state::kSectorBytes);
    if (!decode_parent_restore(parent_restore_sectors, parent_restore)) {
      return kStatusInvalidPrivateEncoding;
    }
  }
  return kStatusOk;
}

status_kind make_parent_lookup(
    operation_kind operation,
    const private_state::request_control_v1 &control,
    const route_carrier_v1 &carrier,
    const private_state::shared_layout::parent_restore_state_v1 &parent_restore,
    uint8_t parent_restore_valid, parent_lookup_v1 *lookup) {
  if (lookup == NULL) return kStatusInvalidArgument;
  *lookup = parent_lookup_v1();
  if (rt_parent32_enabled() && operation == kOperationFrontierParentBailout)
    return kStatusOk; // Node RAW/post owns the deferred recovery edge.
  if (operation != kOperationFrontierParentBailout &&
      operation != kOperationFrontierCrossAsReturn) {
    return kStatusOk;
  }
  if (carrier.selected_entry_valid != 1 ||
      !short_stack::validate_entry(carrier.selected_entry) ||
      (operation == kOperationFrontierParentBailout &&
       carrier.selected_entry.payload_kind !=
           rtcore::v05::typed_node::kInternalPayloadKind)) {
    return kStatusMissingExecutionField;
  }
  if (operation == kOperationFrontierCrossAsReturn) {
    if (parent_restore_valid != 1 ||
        carrier.tlas_build_generation_valid != 1 ||
        carrier.tlas_build_generation == 0) {
      return kStatusMissingExecutionField;
    }
    rtcore::v05::typed_blas::as_decode_context_v0 context = {};
    uint8_t cull_mask = 0;
    uint8_t bytes[private_state::kSectorBytes] = {};
    if (private_state::shared_layout::encode_as_context_sparse_projection(
            parent_restore.tlas_context, true, bytes) !=
            private_state::shared_layout::kStatusOk ||
        !decode_as(bytes, &context, &cull_mask)) {
      return kStatusInvalidPrivateEncoding;
    }
    lookup->decode_context = context;
    lookup->build_generation = carrier.tlas_build_generation;
  } else {
    if (!active_context_matches_domain(carrier, control) ||
        carrier.active_build_generation_valid != 1 ||
        carrier.active_build_generation == 0) {
      return kStatusMissingExecutionField;
    }
    lookup->decode_context = carrier.active_decode_context;
    lookup->build_generation = carrier.active_build_generation;
  }
  lookup->payload_offset = carrier.selected_entry.payload_offset;
  lookup->payload_kind = carrier.selected_entry.payload_kind;
  lookup->valid = 1;
  return kStatusParentLookupRequired;
}

status_kind execute_complex_transition(
    const complex_transition_input_v1 &input,
    complex_transition_result_v1 *result) {
  if (result == NULL || input.operation < kOperationFrontierConsume ||
      input.operation > kOperationFrontierRecoveryComplete ||
      input.parent_restore_valid > 1 || input.parent_edge_valid > 1 ||
      !bytes_are_zero(input.reserved_zero, sizeof(input.reserved_zero)) ||
      private_state::validate_request_control(input.pre_control) !=
          private_state::kStatusOk ||
      private_state::validate_request_control(input.reserved_control) !=
          private_state::kStatusOk ||
      input.pre_control.lifecycle_state != private_state::kLifecycleReady ||
      input.reserved_control.lifecycle_state !=
          private_state::kLifecycleOperandWait ||
      input.reserved_control.producer_operation_seq == 0 ||
      !reserved_control_matches(input.pre_control,
                                input.reserved_control)) {
    return kStatusInvalidArgument;
  }
  *result = complex_transition_result_v1();
  result->next_control = input.reserved_control;
  result->committed_hot = input.carrier.committed_hot;
  result->successor_ray_policy = input.carrier.ray_policy;
  const operation_kind operation =
      static_cast<operation_kind>(input.operation);
  operation_kind classified = kOperationCount;
  const status_kind classification = classify_complex_operation(
      input.pre_control, input.carrier, &classified);
  if (classification != kStatusOk) return classification;
  if (classified != operation) return kStatusInvalidOperation;

  if (operation == kOperationFrontierRecoveryComplete) {
    if (input.pre_control.stack_count != 0 ||
        input.pre_control.recovery_target_inflight != 1 ||
        input.pre_control.lost != 1 || input.pre_control.cross_as != 0 ||
        input.carrier.committed_hot_projection_valid != 1 ||
        !valid_hot(input.carrier.committed_hot)) {
      return kStatusInvalidCarrier;
    }
    result->next_control.lost = 0;
    result->next_control.recovery_target_inflight = 0;
    publish_terminal(result);
  } else if (operation == kOperationFrontierCrossAsReturn) {
    if (input.pre_control.cross_as != 1 ||
        input.pre_control.active_domain != short_stack::kDomainBlas ||
        input.pre_control.stack_count != 1 ||
        input.pre_control.parent_restore_valid != 1 ||
        input.parent_restore_valid != 1 || input.parent_edge_valid != 1 ||
        !parent_edge_valid(input.parent_edge) ||
        input.carrier.selected_entry_valid != 1 ||
        !short_stack::validate_entry(input.carrier.selected_entry) ||
        short_stack::control_kind(input.carrier.selected_entry.control) !=
            short_stack::kEntryCrossAsReturn ||
        input.carrier.ray_policy_valid != 1 ||
        input.carrier.committed_hot_projection_valid != 1 ||
        input.carrier.tlas_build_generation_valid != 1 ||
        input.carrier.tlas_build_generation == 0 ||
        !valid_hot(input.carrier.committed_hot)) {
      return kStatusInvalidCarrier;
    }
    if (!pop_control(&result->next_control)) return kStatusInvalidControl;
    result->next_control.cross_as = 0;
    result->next_control.active_domain = short_stack::kDomainTlas;
    result->next_control.parent_restore_valid = 0;
    result->next_control.lost = input.parent_edge.root != 0 ? 0 : 1;
    result->next_control.recovery_target_inflight = 0;
    result->next_build_generation = input.carrier.tlas_build_generation;
    result->successor_ray_policy.cull_mask =
        input.parent_restore.tlas_context.cull_mask;
    if (input.parent_edge.root != 0) {
      publish_terminal(result);
    } else {
      short_stack::entry_v0 selected = {};
      selected.payload_offset = input.parent_edge.parent_payload_offset;
      selected.near_t_bits = 0;
      selected.payload_byte_count = 64;
      selected.payload_kind = rtcore::v05::typed_node::kInternalPayloadKind;
      selected.control = short_stack::make_control(
          short_stack::kEntryParentResume, short_stack::kDomainTlas,
          input.parent_edge.parent_child_slot, true, false);
      rtcore::v05::typed_blas::as_decode_context_v0 parent_decode = {};
      uint8_t cull = 0;
      if (!decode_as(input.parent_restore_sectors[1], &parent_decode,
                     &cull) ||
          !make_selected_fetch(selected, parent_decode,
                               &result->selected_fetch,
                               &result->replay_cursor)) {
        return kStatusInvalidParentEdge;
      }
      result->next_control.recovery_target_inflight = 1;
      publish_selected(selected, result);
    }
    add_delta(&result->private_delta,
              delta_sector(kFieldMutableRay),
              authorized_write_byte_mask(
                  operation, kFieldMutableRay),
              input.parent_restore_sectors[0]);
    add_delta(&result->private_delta,
              delta_sector(kFieldActiveAs),
              authorized_write_byte_mask(
                  operation, kFieldActiveAs),
              input.parent_restore_sectors[1]);
    add_delta(&result->private_delta,
              delta_sector(kFieldCurrentInstance),
              authorized_write_byte_mask(
                  operation, kFieldCurrentInstance), NULL);
    add_delta(&result->private_delta,
              delta_sector(kFieldBlasGeneration),
              authorized_write_byte_mask(
                  operation, kFieldBlasGeneration), NULL);
  } else {
    if (!carrier_valid_for_selected(input.carrier, input.pre_control) ||
        (operation == kOperationFrontierParentBailout && !rt_parent32_enabled() &&
         (input.parent_edge_valid != 1 ||
          !parent_edge_valid(input.parent_edge)))) {
      return kStatusInvalidCarrier;
    }
    const short_stack::entry_v0 selected = input.carrier.selected_entry;
    if (!pop_control(&result->next_control) ||
        !make_selected_fetch(selected, input.carrier.active_decode_context,
                             &result->selected_fetch,
                             &result->replay_cursor)) {
      return kStatusInvalidControl;
    }
    result->next_build_generation =
        input.carrier.active_build_generation;
    if (operation == kOperationFrontierParentBailout && !rt_parent32_enabled()) {
      if (input.parent_edge.root != 0) {
        result->next_control.lost = 0;
      } else {
        result->pending_parent_resume.payload_offset =
            input.parent_edge.parent_payload_offset;
        result->pending_parent_resume.near_t_bits = selected.near_t_bits;
        result->pending_parent_resume.payload_byte_count = 64;
        result->pending_parent_resume.payload_kind =
            rtcore::v05::typed_node::kInternalPayloadKind;
        result->pending_parent_resume.control = short_stack::make_control(
            short_stack::kEntryParentResume,
            static_cast<short_stack::domain_kind>(
                input.pre_control.active_domain),
            input.parent_edge.parent_child_slot, true, false);
        if (!short_stack::validate_entry(result->pending_parent_resume)) {
          return kStatusInvalidParentEdge;
        }
        result->pending_parent_resume_valid = 1;
      }
    }
    if (result->next_control.lost != 0 &&
        active_ordinary_count(result->next_control) == 0) {
      result->next_control.recovery_target_inflight = 1;
    }
    publish_selected(selected, result);
  }

  result->next_control.entry_valid_mask =
      private_state::expected_entry_valid_mask(
          result->next_control.stack_count,
          result->next_control.stack_top_ptr);
  if (result->next_control.entry_valid_mask == 0xffu ||
      private_state::validate_request_control(result->next_control) !=
          private_state::kStatusOk ||
      (result->selected_valid == 0) == (result->terminal == 0) ||
      result->private_delta.write_count > 4) {
    return kStatusInvalidDelta;
  }
  return kStatusOk;
}

const char *operation_name(operation_kind operation) {
  switch (operation) {
    case kOperationNodeOrdinary: return "node_ordinary";
    case kOperationPrimitiveOrdinary: return "primitive_ordinary";
    case kOperationInstanceOrdinary: return "instance_ordinary";
    case kOperationNodeMultiChild: return "node_multi_child";
    case kOperationInstanceEnterBlas: return "instance_enter_blas";
    case kOperationFrontierConsume: return "frontier_consume";
    case kOperationFrontierParentBailout: return "frontier_parent_bailout";
    case kOperationFrontierCrossAsReturn: return "frontier_cross_as_return";
    case kOperationFrontierRecoveryComplete: return "frontier_recovery_complete";
    case kOperationSoftwareResume: return "software_resume";
    case kOperationTerminalPublication: return "terminal_publication";
    case kOperationCount: break;
  }
  return "invalid";
}

const char *field_name(field_kind field) {
  static const char *names[kFieldCount] = {
      "mutable_ray", "active_as", "current_instance", "committed_hot",
      "ray_flags", "tlas_generation", "blas_generation",
      "current_frontier_entry", "remaining_frontier_entries",
      "boundary_transition", "parent_restore"};
  return field < kFieldCount ? names[field] : "invalid";
}

const char *role_name(field_role_kind field_role) {
  switch (field_role) {
    case kRoleExecutionRequired: return "execution_required";
    case kRoleTransitionRequired: return "transition_required";
    case kRolePreserveOnly: return "preserve_only";
    case kRoleValidationOnly: return "validation_only";
  }
  return "invalid";
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusInvalidOperation: return "invalid_operation";
    case kStatusInvalidControl: return "invalid_control";
    case kStatusMissingExecutionField: return "missing_execution_field";
    case kStatusInvalidCarrier: return "invalid_carrier";
    case kStatusInvalidPrivateEncoding: return "invalid_private_encoding";
    case kStatusParentLookupRequired: return "parent_lookup_required";
    case kStatusInvalidParentEdge: return "invalid_parent_edge";
    case kStatusInvalidDelta: return "invalid_delta";
  }
  return "unknown";
}

}  // namespace operation_field_contract
}  // namespace v05
}  // namespace rtcore
