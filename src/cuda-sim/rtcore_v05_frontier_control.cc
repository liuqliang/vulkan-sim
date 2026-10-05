#include "rtcore_v05_frontier_control.h"

#include <cstring>
#include "rtcore_backend_v1_frontier_ring.h"

namespace rtcore {
namespace v05 {
namespace frontier_control {
namespace {

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

short_stack::entry_v0 direct_entry(
    const typed_node::compact_child_work_item_v0 &child,
    short_stack::domain_kind domain) {
  short_stack::entry_v0 entry = {};
  entry.payload_offset = child.payload_offset;
  entry.near_t_bits = child.near_t_bits;
  entry.payload_byte_count = child.payload_byte_count;
  entry.payload_kind = child.payload_kind;
  entry.control = short_stack::make_control(
      short_stack::kEntryDirectTarget, domain, child.child_slot,
      true, false);
  return entry;
}

bool owner_matches_control(const node_multi_input_v1 &input) {
  return input.owner.request_identity != 0 &&
         input.owner.request_generation != 0 &&
         input.owner.request_control_index < request_control::kEntryCount &&
         input.owner.resident_warp_slot < 32 && input.owner.lane_id < 32 &&
         input.producer_operation_seq != 0 &&
         input.post_pop_control.request_identity ==
             input.owner.request_identity &&
         input.post_pop_control.request_generation ==
             input.owner.request_generation &&
         input.post_pop_control.producer_operation_seq ==
             input.producer_operation_seq;
}

bool owner_matches_control(const node_recovery_input_v1 &input) {
  return input.owner.request_identity != 0 &&
         input.owner.request_generation != 0 &&
         input.owner.request_control_index < request_control::kEntryCount &&
         input.owner.resident_warp_slot < 32 && input.owner.lane_id < 32 &&
         input.producer_operation_seq != 0 &&
         input.post_pop_control.request_identity ==
             input.owner.request_identity &&
         input.post_pop_control.request_generation ==
             input.owner.request_generation &&
         input.post_pop_control.producer_operation_seq ==
             input.producer_operation_seq;
}

uint8_t frontier_sector(uint8_t physical_index) {
  return static_cast<uint8_t>(4 + physical_index / 2);
}

void add_private_sector(uint8_t sector, node_recovery_output_v1 *output) {
  for (uint8_t index = 0; index < output->private_sector_count; ++index) {
    if (output->private_sectors[index] == sector) return;
  }
  output->private_sectors[output->private_sector_count++] = sector;
}

bool recovery_anchor(const short_stack::entry_v0 &entry) {
  if (!short_stack::validate_entry(entry) ||
      entry.payload_kind != typed_node::kInternalPayloadKind) {
    return false;
  }
  const short_stack::entry_kind kind =
      short_stack::control_kind(entry.control);
  return kind == short_stack::kEntryDirectTarget ||
         kind == short_stack::kEntrySameNodeReplay ||
         kind == short_stack::kEntryParentResume;
}

// The summary path carries only newly written entries and a relocated Return.
// Retained ordinary payloads are neither inspected nor materialized.
status_kind prepare_summary_multi(const node_multi_input_v1 &in,
    const backend_v1::frontier_attribute *attributes,
    node_multi_output_v1 *out) {
  const auto &post = in.post_pop_control;
  if (post.stack_count < post.cross_as) return kStatusInvalidControl;
  const auto domain = static_cast<short_stack::domain_kind>(post.active_domain);
  const unsigned old_count = post.stack_count - post.cross_as;
  uint8_t lost = post.lost;
  short_stack::entry_v0 parent = in.pending_parent_resume;
  uint8_t has_parent = in.pending_parent_resume_valid;
  const unsigned return_pos = (post.stack_top_ptr + post.stack_count + 5) % 6;
  if (post.recovery_target_inflight) {
    if (old_count != 0 || !post.lost) return kStatusInvalidControl;
    short_stack::pop_result_v0 popped = {};
    popped.status = short_stack::kStatusOk;
    popped.entry_valid = 1;
    popped.entry = in.current_node;
    popped.state.stack_count = post.stack_count;
    popped.state.stack_top_ptr = post.stack_top_ptr;
    popped.state.cross_as = post.cross_as;
    popped.state.active_domain = post.active_domain;
    popped.state.lost = post.lost;
    if (post.cross_as) {
      if (!(in.post_pop_entry_valid_mask & (uint8_t{1} << return_pos)))
        return kStatusInvalidControl;
      popped.state.entries[return_pos] = in.post_pop_entries[return_pos];
      out->payload_read_mask |= uint8_t{1} << return_pos;
    }
    if (!short_stack::validate_drained_recovery_state(popped.state))
      return kStatusInvalidControl;
    if (!has_parent) {
      const auto bailout = short_stack::prepare_parent_bailout(popped, in.parent_edge);
      if (bailout.status != short_stack::kStatusOk) return kStatusInvalidControl;
      parent = bailout.parent_resume;
      has_parent = bailout.parent_resume_valid;
      lost = bailout.state.lost;
    }
  } else if (lost && (!old_count || !backend_v1::recovery_anchor(
             attributes[(post.stack_top_ptr + old_count - 1) % 6]))) {
    return kStatusInvalidControl;
  }
  short_stack::entry_v0 prefix[6] = {};
  unsigned count = 0;
  prefix[count++] = direct_entry(in.route.selected_fetch.child, domain);
  if (1u + in.route.frontier_count + has_parent + old_count <= 6u - post.cross_as) {
    for (unsigned i = 0; i < in.route.frontier_count; ++i) {
      prefix[count] = direct_entry(in.route.frontier[i], domain);
      if (!short_stack::validate_entry(prefix[count++])) return kStatusInvalidRoute;
    }
  } else {
    auto &replay = prefix[count++];
    replay.payload_offset = in.current_node.payload_offset;
    replay.near_t_bits = in.route.selected_fetch.child.near_t_bits;
    replay.payload_byte_count = in.current_node.payload_byte_count;
    replay.payload_kind = typed_node::kInternalPayloadKind;
    replay.control = short_stack::make_control(short_stack::kEntrySameNodeReplay,
        domain, in.route.selected_fetch.child.child_slot, true, false);
    if (!short_stack::validate_entry(replay)) return kStatusInvalidRoute;
    out->compressed_to_replay = 1;
  }
  if (has_parent) prefix[count++] = parent;
  backend_v1::frontier_ring_input input = {};
  input.top = post.stack_top_ptr; input.count = post.stack_count;
  input.cross_as = post.cross_as; input.lost = lost; input.prefix_count = count;
  std::memcpy(input.old_attributes, attributes, sizeof(input.old_attributes));
  for (unsigned i = 0; i < count; ++i) input.prefix[i] = backend_v1::attributes(prefix[i]);
  backend_v1::frontier_ring_plan plan = {};
  if (!backend_v1::plan_frontier_ring(input, &plan)) return kStatusInvalidMergedState;
  auto &state = out->merged_frontier;
  state.stack_top_ptr = plan.top; state.stack_count = plan.count;
  state.active_domain = post.active_domain; state.cross_as = post.cross_as;
  state.lost = plan.lost;
  out->entry_write_mask = plan.prefix_write_mask;
  for (unsigned i = 0; i < plan.kept_prefix; ++i)
    state.entries[(plan.top + i) % 6] = prefix[i];
  if (plan.return_move) {
    const auto &ret = in.post_pop_entries[plan.return_source];
    if (!(in.post_pop_entry_valid_mask & (uint8_t{1} << plan.return_source)) ||
        !short_stack::validate_entry(ret) ||
        short_stack::control_kind(ret.control) != short_stack::kEntryCrossAsReturn ||
        ret.payload_kind != attributes[plan.return_source].payload_kind ||
        ret.control != attributes[plan.return_source].control) return kStatusInvalidControl;
    state.entries[plan.return_destination] = ret;
    out->entry_write_mask |= uint8_t{1} << plan.return_destination;
    out->payload_read_mask |= uint8_t{1} << plan.return_source;
  }
  auto &offer = out->offer;
  offer.valid = 1; offer.route = transition::kRouteComplexStack;
  offer.exposure = transition::kExposureReady;
  offer.required_domain_mask = transition::kWritePrivate;
  offer.no_second_private_read = 1; offer.complex_stack_operation_count = 1;
  offer.next_target_valid = 1; offer.next_target_from_frontier = 1;
  offer.owner = in.owner; offer.producer_operation_seq = in.producer_operation_seq;
  offer.next_target_entry = prefix[0];
  offer.next_target_class = request_control::classify_entry(prefix[0]);
  auto &next = offer.next_control;
  next = post;
  next.union_arm = private_state::shared_layout::kUnionArmNone;
  next.boundary_reason = private_state::shared_layout::kBoundaryReasonNone;
  next.pending_parent_resume_valid = next.recovery_target_inflight = 0;
  next.stack_count = plan.count; next.stack_top_ptr = plan.top;
  next.entry_valid_mask = plan.valid_mask; next.lost = plan.lost;
  next.selected_slot_class = offer.next_target_class;
  next.current_target_from_bootstrap = 0;
  next.current_target_physical_index = plan.top; next.current_target_valid = 1;
  if (private_state::validate_request_control(next) != private_state::kStatusOk)
    return kStatusInvalidMergedState;
  std::memcpy(out->private_image.bytes + private_state::kFrontierEntriesOffset,
              state.entries, sizeof(state.entries));
  for (unsigned sector = 0; sector < 3; ++sector)
    if (out->entry_write_mask & (uint8_t{3} << (2 * sector))) {
      out->private_sectors[out->private_sector_count++] = 4 + sector;
      offer.changed_frontier_sector_mask |= uint8_t{1} << sector;
    }
  offer.private_write_count = out->private_sector_count;
  out->overflowed = plan.overflowed; out->protected_return_count = post.cross_as;
  return kStatusOk;
}

}  // namespace

status_kind prepare_node_multi(const node_multi_input_v1 &input,
                               node_multi_output_v1 *output, bool preserve_ring,
                               const backend_v1::frontier_attribute *attributes) {
  if (output == NULL ||
      !bytes_are_zero(input.reserved_zero, sizeof(input.reserved_zero))) {
    return kStatusInvalidArgument;
  }
  *output = node_multi_output_v1();
  const private_state::request_control_v1 &post = input.post_pop_control;
  if (!owner_matches_control(input) ||
      private_state::validate_request_control(post) !=
          private_state::kStatusOk ||
      post.lifecycle_state != private_state::kLifecycleOperandWait ||
      post.current_target_valid != 0 ||
      post.selected_slot_class != private_state::kSlotClassInvalid ||
      ((!preserve_ring || !attributes) &&
       input.post_pop_entry_valid_mask != post.entry_valid_mask) ||
      (input.post_pop_entry_valid_mask & ~post.entry_valid_mask) != 0 ||
      input.pending_parent_resume_valid > 1 ||
      input.parent_edge_valid > 1 ||
      (post.recovery_target_inflight == 0 &&
       (input.pending_parent_resume_valid != 0 ||
        input.parent_edge_valid != 0)) ||
      (post.recovery_target_inflight != 0 &&
       input.pending_parent_resume_valid == 0 &&
       input.parent_edge_valid == 0) ||
      (input.pending_parent_resume_valid != 0 &&
       input.parent_edge_valid != 0)) {
    return kStatusInvalidControl;
  }
  if (!short_stack::validate_entry(input.current_node) ||
      input.current_node.payload_kind != typed_node::kInternalPayloadKind ||
      short_stack::control_kind(input.current_node.control) !=
          short_stack::kEntryDirectTarget ||
      short_stack::control_domain(input.current_node.control) !=
          static_cast<short_stack::domain_kind>(post.active_domain)) {
    return kStatusInvalidCurrentNode;
  }
  if (input.route.status != typed_node::kStatusOk ||
      input.route.result_kind != typed_node::kRouteResultSelected ||
      input.route.frontier_count == 0 ||
      input.route.frontier_count >= typed_node::kMaxChildren ||
      (input.route.output_valid_mask &
       (typed_node::kSelectedFetchValid |
        typed_node::kFrontierItemsValid)) !=
          (typed_node::kSelectedFetchValid |
           typed_node::kFrontierItemsValid)) {
    return kStatusInvalidRoute;
  }

  const short_stack::domain_kind domain =
      static_cast<short_stack::domain_kind>(post.active_domain);
  if (input.pending_parent_resume_valid != 0 &&
      (!short_stack::validate_entry(input.pending_parent_resume) ||
       short_stack::control_kind(
           input.pending_parent_resume.control) !=
           short_stack::kEntryParentResume ||
       short_stack::control_domain(
           input.pending_parent_resume.control) != domain)) {
    return kStatusInvalidControl;
  }
  const short_stack::entry_v0 selected =
      direct_entry(input.route.selected_fetch.child, domain);
  if (!short_stack::validate_entry(selected)) return kStatusInvalidRoute;
  if (preserve_ring && attributes)
    return prepare_summary_multi(input, attributes, output);

  short_stack::entry_v0 existing[short_stack::kLogicalCapacity] = {};
  for (uint8_t logical = 0; logical < post.stack_count; ++logical) {
    const uint8_t physical = static_cast<uint8_t>(
        (post.stack_top_ptr + logical) % short_stack::kLogicalCapacity);
    if ((post.entry_valid_mask & (uint8_t{1} << physical)) == 0 ||
        !short_stack::validate_entry(input.post_pop_entries[physical])) {
      return kStatusInvalidControl;
    }
    existing[logical] = input.post_pop_entries[physical];
  }

  short_stack::state_v0 base = {};
  base.stack_count = post.stack_count;
  base.stack_top_ptr = post.stack_top_ptr;
  base.cross_as = post.cross_as;
  base.lost = post.lost;
  base.active_domain = post.active_domain;
  std::memcpy(base.entries, input.post_pop_entries,
              sizeof(base.entries));
  short_stack::entry_v0 pending_parent_resume =
      input.pending_parent_resume;
  uint8_t pending_parent_resume_valid =
      input.pending_parent_resume_valid;
  if (post.recovery_target_inflight != 0) {
    if (!short_stack::validate_drained_recovery_state(base)) {
      return kStatusInvalidControl;
    }
    if (pending_parent_resume_valid == 0) {
      short_stack::pop_result_v0 current = {};
      current.status = short_stack::kStatusOk;
      current.state = base;
      current.entry = input.current_node;
      current.entry_valid = 1;
      const short_stack::parent_bailout_result_v0 bailout =
          short_stack::prepare_parent_bailout(current, input.parent_edge);
      if (bailout.status != short_stack::kStatusOk) {
        return kStatusInvalidControl;
      }
      base = bailout.state;
      pending_parent_resume = bailout.parent_resume;
      pending_parent_resume_valid = bailout.parent_resume_valid;
    }
  } else if (!short_stack::validate_state(base)) {
    return kStatusInvalidControl;
  }

  const uint8_t protected_return_count = base.cross_as != 0 ? 1 : 0;
  if (base.stack_count < protected_return_count ||
      (protected_return_count != 0 &&
       short_stack::control_kind(existing[base.stack_count - 1].control) !=
           short_stack::kEntryCrossAsReturn)) {
    return kStatusInvalidControl;
  }
  const uint8_t existing_ordinary_count = static_cast<uint8_t>(
      base.stack_count - protected_return_count);
  const uint8_t ordinary_capacity = static_cast<uint8_t>(
      short_stack::kLogicalCapacity - protected_return_count);

  short_stack::entry_v0 ordinary[
      short_stack::kLogicalCapacity + typed_node::kMaxChildren] = {};
  uint8_t ordinary_count = 0;
  ordinary[ordinary_count++] = selected;
  const bool direct_remainder_fits =
      static_cast<unsigned>(ordinary_count) + input.route.frontier_count +
          pending_parent_resume_valid + existing_ordinary_count <=
      ordinary_capacity;
  if (direct_remainder_fits) {
    for (uint8_t index = 0; index < input.route.frontier_count; ++index) {
      const short_stack::entry_v0 entry =
          direct_entry(input.route.frontier[index], domain);
      if (!short_stack::validate_entry(entry)) return kStatusInvalidRoute;
      ordinary[ordinary_count++] = entry;
    }
  } else {
    // The selected child remains first.  The replay carrier re-executes this
    // exact node with an exclusive anchor at the selected child, so it yields
    // only the unconsumed ordered remainder and cannot duplicate that child.
    short_stack::entry_v0 replay = {};
    replay.payload_offset = input.current_node.payload_offset;
    replay.near_t_bits = input.route.selected_fetch.child.near_t_bits;
    replay.payload_byte_count = input.current_node.payload_byte_count;
    replay.payload_kind = typed_node::kInternalPayloadKind;
    replay.control = short_stack::make_control(
        short_stack::kEntrySameNodeReplay, domain,
        input.route.selected_fetch.child.child_slot, true, false);
    if (!short_stack::validate_entry(replay)) return kStatusInvalidRoute;
    ordinary[ordinary_count++] = replay;
    output->compressed_to_replay = 1;
  }
  if (pending_parent_resume_valid != 0) {
    ordinary[ordinary_count++] = pending_parent_resume;
  }
  const uint8_t prefix_count = ordinary_count;
  for (uint8_t index = 0; index < existing_ordinary_count; ++index) {
    ordinary[ordinary_count++] = existing[index];
  }

  output->overflowed = ordinary_count > ordinary_capacity ? 1 : 0;
  uint8_t retained_ordinary_count =
      output->overflowed != 0 ? ordinary_capacity : ordinary_count;
  if ((base.lost != 0 || output->overflowed != 0) &&
      retained_ordinary_count != 0 &&
      !recovery_anchor(ordinary[retained_ordinary_count - 1])) {
    while (retained_ordinary_count != 0 &&
           !recovery_anchor(ordinary[retained_ordinary_count - 1])) {
      --retained_ordinary_count;
    }
    if (retained_ordinary_count == 0) {
      return kStatusInvalidMergedState;
    }
  }
  short_stack::state_v0 &state = output->merged_frontier;
  state.stack_count = static_cast<uint8_t>(
      retained_ordinary_count + protected_return_count);
  state.stack_top_ptr = 0;
  state.cross_as = base.cross_as;
  state.lost = base.lost != 0 || output->overflowed != 0 ? 1 : 0;
  state.active_domain = base.active_domain;
  for (uint8_t index = 0; index < retained_ordinary_count; ++index) {
    state.entries[index] = ordinary[index];
  }
  if (protected_return_count != 0) {
    state.entries[retained_ordinary_count] =
        existing[base.stack_count - 1];
  }
  uint8_t written_entries = static_cast<uint8_t>((1u << state.stack_count) - 1u);
  if (preserve_ring) {
    backend_v1::frontier_ring_input placement = {};
    placement.top = base.stack_top_ptr;
    placement.count = base.stack_count;
    placement.cross_as = base.cross_as;
    placement.lost = base.lost;
    placement.prefix_count = prefix_count;
    for (unsigned i = 0; i < short_stack::kLogicalCapacity; ++i)
      placement.old_attributes[i] = attributes ? attributes[i] :
          backend_v1::attributes(base.entries[i]);
    for (unsigned i = 0; i < prefix_count; ++i)
      placement.prefix[i] = backend_v1::attributes(ordinary[i]);
    backend_v1::frontier_ring_plan plan = {};
    if (!backend_v1::plan_frontier_ring(placement, &plan) ||
        plan.count != state.stack_count || plan.lost != state.lost ||
        plan.overflowed != output->overflowed)
      return kStatusInvalidMergedState;
    // Transitional full-image materialization for the existing transport. The
    // placement decision above consumes attributes only. Retained entries stay
    // in place; removal of the old functional snapshot is a separate migration.
    std::memcpy(state.entries, base.entries, sizeof(state.entries));
    for (unsigned i = 0; i < plan.kept_prefix; ++i)
      state.entries[(plan.top + i) % short_stack::kLogicalCapacity] = ordinary[i];
    if (plan.return_move)
      state.entries[plan.return_destination] = base.entries[plan.return_source];
    state.stack_top_ptr = plan.top;
    written_entries = plan.prefix_write_mask;
    if (plan.return_move) written_entries |= uint8_t(1u << plan.return_destination);
  }
  if (!short_stack::validate_state(state)) return kStatusInvalidMergedState;

  private_state::request_control_v1 next = post;
  next.union_arm = private_state::shared_layout::kUnionArmNone;
  next.boundary_reason =
      private_state::shared_layout::kBoundaryReasonNone;
  next.pending_parent_resume_valid = 0;
  next.recovery_target_inflight = 0;
  next.stack_count = state.stack_count;
  next.stack_top_ptr = state.stack_top_ptr;
  next.entry_valid_mask = private_state::expected_entry_valid_mask(
      state.stack_count, state.stack_top_ptr);
  next.lost = state.lost;
  next.active_domain = state.active_domain;
  next.cross_as = state.cross_as;
  next.selected_slot_class = static_cast<uint8_t>(
      request_control::classify_entry(state.entries[state.stack_top_ptr]));
  next.current_target_from_bootstrap = 0;
  next.current_target_physical_index = state.stack_top_ptr;
  next.current_target_valid = 1;
  if (next.selected_slot_class < private_state::kSlotClassNode ||
      next.selected_slot_class > private_state::kSlotClassInstance ||
      private_state::validate_request_control(next) !=
          private_state::kStatusOk) {
    return kStatusInvalidMergedState;
  }

  std::memcpy(output->private_image.bytes +
                  private_state::kFrontierEntriesOffset,
              state.entries, sizeof(state.entries));
  output->entry_write_mask = written_entries;
  uint8_t changed_sectors = 0;
  for (uint8_t index = 0; index < 3; ++index) {
    if ((written_entries & (uint8_t{3} << (2 * index))) == 0) continue;
    output->private_sectors[output->private_sector_count++] = 4 + index;
    changed_sectors |= uint8_t{1} << index;
  }
  output->protected_return_count = protected_return_count;

  transition::transition_offer_v1 &offer = output->offer;
  offer.valid = 1;
  offer.route = transition::kRouteComplexStack;
  offer.exposure = transition::kExposureReady;
  offer.required_domain_mask = transition::kWritePrivate;
  offer.private_write_count = output->private_sector_count;
  offer.no_second_private_read = 1;
  offer.complex_stack_operation_count = 1;
  offer.next_target_valid = 1;
  offer.next_target_class = next.selected_slot_class;
  offer.next_target_from_frontier = 1;
  offer.changed_frontier_sector_mask = changed_sectors;
  offer.owner = input.owner;
  offer.producer_operation_seq = input.producer_operation_seq;
  offer.next_control = next;
  offer.next_target_entry = state.entries[state.stack_top_ptr];
  return kStatusOk;
}

status_kind prepare_node_recovery(const node_recovery_input_v1 &input,
                                  node_recovery_output_v1 *output) {
  if (output == NULL ||
      !bytes_are_zero(input.reserved_zero, sizeof(input.reserved_zero))) {
    return kStatusInvalidArgument;
  }
  *output = node_recovery_output_v1();
  const private_state::request_control_v1 &post = input.post_pop_control;
  if (!owner_matches_control(input) ||
      private_state::validate_request_control(post) !=
          private_state::kStatusOk ||
      post.lifecycle_state != private_state::kLifecycleOperandWait ||
      post.current_target_valid != 0 ||
      post.selected_slot_class != private_state::kSlotClassInvalid ||
      post.lost == 0 || post.recovery_target_inflight == 0 ||
      post.pending_parent_resume_valid != 0 ||
      input.post_pop_entry_valid_mask != post.entry_valid_mask ||
      input.pending_parent_resume_valid > 1 || input.parent_edge_valid > 1 ||
      input.committed_hot_valid > 1 ||
      (input.pending_parent_resume_valid == 0) ==
          (input.parent_edge_valid == 0)) {
    return kStatusInvalidControl;
  }
  if (!short_stack::validate_entry(input.current_node) ||
      input.current_node.payload_kind != typed_node::kInternalPayloadKind ||
      short_stack::control_kind(input.current_node.control) !=
          short_stack::kEntryDirectTarget ||
      short_stack::control_domain(input.current_node.control) !=
          static_cast<short_stack::domain_kind>(post.active_domain)) {
    return kStatusInvalidCurrentNode;
  }
  if (input.producer.producer != transition::kProducerNode ||
      (input.producer.result != transition::kResultNodeNoChild &&
       input.producer.result != transition::kResultNodeSingleChild) ||
      (input.producer.result == transition::kResultNodeSingleChild
           ? input.producer.child_count != 1 ||
                 !short_stack::validate_entry(input.producer.single_child)
           : input.producer.child_count != 0)) {
    return kStatusInvalidRoute;
  }

  short_stack::state_v0 base = {};
  base.stack_count = post.stack_count;
  base.stack_top_ptr = post.stack_top_ptr;
  base.cross_as = post.cross_as;
  base.lost = post.lost;
  base.active_domain = post.active_domain;
  std::memcpy(base.entries, input.post_pop_entries, sizeof(base.entries));
  if (!short_stack::validate_drained_recovery_state(base)) {
    return kStatusInvalidControl;
  }

  short_stack::entry_v0 parent_resume = input.pending_parent_resume;
  uint8_t parent_resume_valid = input.pending_parent_resume_valid;
  if (parent_resume_valid != 0) {
    if (!short_stack::validate_entry(parent_resume) ||
        short_stack::control_kind(parent_resume.control) !=
            short_stack::kEntryParentResume ||
        short_stack::control_domain(parent_resume.control) !=
            static_cast<short_stack::domain_kind>(post.active_domain)) {
      return kStatusInvalidControl;
    }
  } else {
    short_stack::pop_result_v0 current = {};
    current.status = short_stack::kStatusOk;
    current.entry_valid = 1;
    current.state = base;
    current.entry = input.current_node;
    const short_stack::parent_bailout_result_v0 bailout =
        short_stack::prepare_parent_bailout(current, input.parent_edge);
    if (bailout.status != short_stack::kStatusOk) {
      return kStatusInvalidControl;
    }
    base = bailout.state;
    parent_resume = bailout.parent_resume;
    parent_resume_valid = bailout.parent_resume_valid;
    output->root_recovery_completed = bailout.root_replay;
  }

  private_state::request_control_v1 routed_control = post;
  routed_control.lost = base.lost;
  routed_control.recovery_target_inflight = 0;
  routed_control.pending_parent_resume_valid = 0;
  std::memcpy(output->private_image.bytes +
                  private_state::kFrontierEntriesOffset,
              base.entries, sizeof(base.entries));

  if (parent_resume_valid != 0) {
    const uint8_t parent_physical =
        base.stack_count == 0
            ? 0
            : static_cast<uint8_t>((base.stack_top_ptr +
                                    short_stack::kLogicalCapacity - 1) %
                                   short_stack::kLogicalCapacity);
    if ((post.entry_valid_mask & (uint8_t{1} << parent_physical)) != 0 ||
        base.stack_count >= short_stack::kLogicalCapacity) {
      return kStatusInvalidMergedState;
    }
    base.entries[parent_physical] = parent_resume;
    base.stack_top_ptr = parent_physical;
    ++base.stack_count;
    base.lost = 1;
    if (!short_stack::validate_state(base)) {
      return kStatusInvalidMergedState;
    }
    std::memcpy(output->private_image.bytes +
                    private_state::kFrontierEntriesOffset,
                base.entries, sizeof(base.entries));
    add_private_sector(frontier_sector(parent_physical), output);
    output->parent_resume_inserted = 1;
  }

  routed_control.stack_count = base.stack_count;
  routed_control.stack_top_ptr = base.stack_top_ptr;
  routed_control.entry_valid_mask = private_state::expected_entry_valid_mask(
      base.stack_count, base.stack_top_ptr);
  routed_control.lost = base.lost;
  transition::route_context_v1 context = {};
  context.owner = input.owner;
  context.producer_operation_seq = input.producer_operation_seq;
  context.post_pop_control = routed_control;
  context.selected_entry = input.current_node;
  context.selected_entry_valid = 1;
  context.selected_slot_class = private_state::kSlotClassNode;
  context.bootstrap_no_pop = 1;
  context.committed_hot_valid = input.committed_hot_valid;
  context.committed_hot_t = input.committed_hot_t;
  if (base.stack_count != 0) {
    if (!short_stack::read_logical_entry(
            base, 0, &context.post_pop_top_entry)) {
      return kStatusInvalidMergedState;
    }
    context.post_pop_top_entry_valid = 1;
  }

  transition::transition_offer_v1 prepared = {};
  if (transition::route(context, input.producer, &prepared) !=
      transition::kStatusOk) {
    return kStatusInvalidRoute;
  }
  if (input.producer.result == transition::kResultNodeSingleChild) {
    const uint8_t child_physical =
        prepared.next_control.stack_top_ptr;
    std::memcpy(output->private_image.bytes +
                    private_state::kFrontierEntriesOffset +
                    child_physical * sizeof(short_stack::entry_v0),
                &input.producer.single_child,
                sizeof(input.producer.single_child));
    add_private_sector(frontier_sector(child_physical), output);
  }

  short_stack::state_v0 &merged = output->merged_frontier;
  merged.stack_count = prepared.next_control.stack_count;
  merged.stack_top_ptr = prepared.next_control.stack_top_ptr;
  merged.cross_as = prepared.next_control.cross_as;
  merged.lost = prepared.next_control.lost;
  merged.active_domain = prepared.next_control.active_domain;
  std::memcpy(merged.entries,
              output->private_image.bytes +
                  private_state::kFrontierEntriesOffset,
              sizeof(merged.entries));
  if (!short_stack::validate_state(merged)) {
    return kStatusInvalidMergedState;
  }

  prepared.route = transition::kRouteComplexStack;
  prepared.complex_stack_operation_count = 1;
  prepared.private_write_count = output->private_sector_count;
  prepared.changed_frontier_sector_mask = 0;
  for (uint8_t index = 0; index < output->private_sector_count; ++index) {
    prepared.changed_frontier_sector_mask = static_cast<uint8_t>(
        prepared.changed_frontier_sector_mask |
        (uint8_t{1} << (output->private_sectors[index] - 4)));
  }
  if (output->private_sector_count != 0) {
    prepared.required_domain_mask = static_cast<uint8_t>(
        prepared.required_domain_mask | transition::kWritePrivate);
  }
  output->protected_return_count = base.cross_as != 0 ? 1 : 0;
  output->offer = prepared;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk:
      return "ok";
    case kStatusInvalidArgument:
      return "invalid_argument";
    case kStatusInvalidControl:
      return "invalid_control";
    case kStatusInvalidCurrentNode:
      return "invalid_current_node";
    case kStatusInvalidRoute:
      return "invalid_route";
    case kStatusInvalidMergedState:
      return "invalid_merged_state";
  }
  return "unknown";
}

}  // namespace frontier_control
}  // namespace v05
}  // namespace rtcore
