#include "rtcore_v05_transition_router.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "rtcore_v05_storage_path_gate.h"
#include "rtcore_simulator_profile.h"
#include "rtcore_v05_context_192_timing.h"

namespace rtcore {
namespace v05 {
namespace transition_router {
namespace {

uint8_t context_commit_write_count() {
  return storage_path_gate::context480_private139_bringup_active() ? 2u :
      context_192_timing::commit_write_count(
          simulator_profile::unified_memory_writes_enabled());
}

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool producer_result_pair_valid(uint8_t producer, uint8_t result) {
  switch (producer) {
    case kProducerNode:
      return result >= kResultNodeNoChild &&
             result <= kResultNodeMultiChild;
    case kProducerPrimitive:
      return result >= kResultPrimitiveNoCandidate &&
             result <= kResultPrimitiveIntersectionBoundary;
    case kProducerInstance:
      return result >= kResultInstanceNoBlasWork &&
             result <= kResultInstanceParentRestore;
    case kProducerFrontierControl:
      return result == kResultFrontierControl;
    case kProducerFault:
      return result == kResultFault;
    case kProducerDedicatedResume:
      return result == kResultDedicatedResume;
    default:
      return false;
  }
}

bool context_valid(const route_context_v1 &context) {
  if (context.owner.request_identity == 0 ||
      context.owner.request_generation == 0 ||
      context.owner.request_control_index >= request_control::kEntryCount ||
      context.owner.resident_warp_slot >= 32 || context.owner.lane_id >= 32 ||
      context.producer_operation_seq == 0 ||
      context.post_pop_control.request_identity !=
          context.owner.request_identity ||
      context.post_pop_control.request_generation !=
          context.owner.request_generation ||
      context.post_pop_control.producer_operation_seq !=
          context.producer_operation_seq ||
      context.post_pop_control.lifecycle_state !=
          private_state::kLifecycleOperandWait ||
      context.post_pop_control.current_target_valid != 0 ||
      context.post_pop_control.selected_slot_class !=
          private_state::kSlotClassInvalid ||
      private_state::validate_request_control(context.post_pop_control) !=
          private_state::kStatusOk ||
      context.selected_entry_valid > 1 ||
      context.post_pop_top_entry_valid > 1 ||
      context.committed_hot_valid > 1 || context.bootstrap_no_pop > 1 ||
      !bytes_are_zero(context.reserved_zero,
                      sizeof(context.reserved_zero)) ||
      (context.selected_entry_valid != 0 &&
       !short_stack::validate_entry(context.selected_entry)) ||
      (context.post_pop_top_entry_valid != 0 &&
       !short_stack::validate_entry(context.post_pop_top_entry)) ||
      (context.committed_hot_valid != 0 &&
       !std::isfinite(context.committed_hot_t)) ||
      (context.committed_hot_valid == 0 &&
       context.committed_hot_t != 0.0f)) {
    return false;
  }
  if (context.post_pop_control.stack_count == 0) {
    return context.post_pop_top_entry_valid == 0;
  }
  if (context.post_pop_control.union_arm ==
          private_state::shared_layout::kUnionArmBoundary) {
    // A resident pause may retain a real spare without making it executable.
    return context.post_pop_top_entry_valid == 0 ||
           (storage_path_gate::context480_private139_bringup_active() &&
            simulator_profile::node_schedule_enabled());
  }
  return context.post_pop_top_entry_valid == 1 &&
         context.post_pop_control.current_target_physical_index == 0;
}

bool complex_control_required(
    const private_state::request_control_v1 &control,
    const short_stack::entry_v0 *top) {
  return control.lost != 0 || control.cross_as != 0 ||
         control.pending_parent_resume_valid != 0 ||
         control.parent_restore_valid != 0 ||
         control.recovery_target_inflight != 0 ||
         (top != NULL && short_stack::control_kind(top->control) !=
                             short_stack::kEntryDirectTarget);
}

uint8_t frontier_sector_bit(uint8_t physical_index) {
  return physical_index < short_stack::kLogicalCapacity
             ? static_cast<uint8_t>(1u << (physical_index / 2))
             : 0;
}

void expose_next_or_terminal(const route_context_v1 &context,
                             transition_offer_v1 *offer) {
  const short_stack::entry_v0 *top =
      context.post_pop_top_entry_valid != 0
          ? &context.post_pop_top_entry
          : NULL;
  if (complex_control_required(context.post_pop_control, top)) {
    offer->exposure = kExposureReady;
    offer->next_target_valid = 1;
    offer->next_target_class =
        private_state::kSlotClassFrontierControl;
    offer->next_target_from_frontier = top != NULL ? 1 : 0;
    if (top != NULL) offer->next_target_entry = *top;
    return;
  }
  if (top != NULL) {
    const request_control::target_kind target =
        request_control::classify_entry(*top);
    if (target == request_control::kTargetInvalid ||
        target == request_control::kTargetFrontierControl) {
      offer->exposure = kExposureFault;
      return;
    }
    offer->exposure = kExposureReady;
    offer->next_target_valid = 1;
    offer->next_target_class = static_cast<uint8_t>(target);
    offer->next_target_from_frontier = 1;
    offer->next_target_entry = *top;
    return;
  }
  offer->exposure = context.committed_hot_valid != 0
                        ? kExposureTerminalHit
                        : kExposureTerminalMiss;
}

void finalize_control(const transition_offer_v1 &offer,
                      private_state::request_control_v1 *control) {
  control->selected_slot_class =
      offer.next_target_valid != 0
          ? offer.next_target_class
          : static_cast<uint8_t>(private_state::kSlotClassInvalid);
  control->current_target_valid = offer.next_target_valid;
  // FrontierControl can represent a control-only recovery/terminal action
  // after the physical frontier has drained.  Mark that carrier as
  // bootstrap-owned so RequestControl does not require or consume a P4-P6
  // entry for it.
  control->current_target_from_bootstrap =
      offer.next_target_valid != 0 &&
              offer.next_target_class ==
                  private_state::kSlotClassFrontierControl &&
              offer.next_target_from_frontier == 0
          ? 1
          : 0;
  control->current_target_physical_index =
      offer.next_target_from_frontier != 0
          ? control->stack_top_ptr
          : 0;
}

}  // namespace

rtcore::v05::typed_node::ray_policy_v0 successor_ray_policy(
    const private_state::persistent_state_v1 &post_transition_state) {
  rtcore::v05::typed_node::ray_policy_v0 policy = {};
  policy.ray_flags = post_transition_state.ray_flags;
  policy.cull_mask = post_transition_state.active_as.cull_mask;
  return policy;
}

route_kind classify(producer_kind producer, result_kind result) {
  if (!producer_result_pair_valid(producer, result)) return kRouteInvalid;
  switch (result) {
    case kResultNodeNoChild:
    case kResultNodeSingleChild:
    case kResultPrimitiveNoCandidate:
    case kResultPrimitiveOpaqueCommit:
    case kResultPrimitiveAnyHitBoundary:
    case kResultPrimitiveIntersectionBoundary:
    case kResultInstanceNoBlasWork:
      return kRouteSimple;
    case kResultNodeMultiChild:
    case kResultInstanceEnterBlas:
    case kResultInstanceParentRestore:
    case kResultFrontierControl:
      return kRouteComplexStack;
    case kResultFault:
      return kRouteFault;
    case kResultDedicatedResume:
      return kRouteDedicatedResume;
    default:
      return kRouteInvalid;
  }
}

status_kind route(const route_context_v1 &context,
                  const producer_result_v1 &result,
                  transition_offer_v1 *offer) {
  if (offer == NULL || result.resume_terminal > 1 ||
      result.reserved_zero1 != 0) {
    return kStatusInvalidArgument;
  }
  *offer = transition_offer_v1();
  if (!context_valid(context)) return kStatusInvalidContext;
  const route_kind selected_route = classify(
      static_cast<producer_kind>(result.producer),
      static_cast<result_kind>(result.result));
  if (selected_route == kRouteInvalid ||
      result.committed_hit_valid > 1 ||
      result.boundary_private_sector_count > 2 ||
      result.boundary_pds_write_count > 8 ||
      (result.result != kResultDedicatedResume &&
       result.resume_terminal != 0) ||
      (result.committed_hit_valid != 0 &&
       !std::isfinite(result.committed_hit_t)) ||
      ((result.result == kResultNodeSingleChild) !=
       (result.child_count == 1)) ||
      (result.result == kResultNodeMultiChild && result.child_count < 2) ||
      (result.result != kResultNodeSingleChild &&
       result.result != kResultNodeMultiChild && result.child_count != 0) ||
      (result.result == kResultNodeSingleChild &&
       !short_stack::validate_entry(result.single_child))) {
    return kStatusInvalidResult;
  }

  transition_offer_v1 prepared = {};
  prepared.valid = 1;
  prepared.route = selected_route;
  prepared.no_second_private_read = 1;
  prepared.owner = context.owner;
  prepared.producer_operation_seq = context.producer_operation_seq;
  prepared.next_control = context.post_pop_control;

  if (selected_route == kRouteComplexStack) {
    prepared.exposure = kExposureReady;
    prepared.next_target_valid = 1;
    prepared.next_target_class =
        private_state::kSlotClassFrontierControl;
    prepared.complex_stack_operation_count = 1;
  } else if (selected_route == kRouteFault) {
    prepared.exposure = kExposureFault;
  } else if (selected_route == kRouteDedicatedResume) {
    if (context.post_pop_control.union_arm !=
            private_state::shared_layout::kUnionArmBoundary ||
        (context.post_pop_control.boundary_reason !=
             private_state::shared_layout::kBoundaryReasonAnyHit &&
         context.post_pop_control.boundary_reason !=
             private_state::shared_layout::
                 kBoundaryReasonProceduralIntersection) ||
        result.boundary_private_sector_count != 0 ||
        result.boundary_pds_write_count != 0) {
      return kStatusInvalidTransition;
    }
    prepared.next_control.union_arm =
        private_state::shared_layout::kUnionArmNone;
    prepared.next_control.boundary_reason =
        private_state::shared_layout::kBoundaryReasonNone;
    prepared.next_control.pending_parent_resume_valid = 0;
    if (result.committed_hit_valid != 0) {
      prepared.required_domain_mask =
          static_cast<uint8_t>(kWritePrivate | kWriteContext);
      prepared.private_write_count = 1;
      prepared.context_write_count = context_commit_write_count();
    }
    if (result.resume_terminal != 0) {
      prepared.exposure =
          result.committed_hit_valid != 0 ||
                  context.committed_hot_valid != 0
              ? kExposureTerminalHit
              : kExposureTerminalMiss;
    } else {
      // Shader return deliberately re-enters through FrontierControl.  The
      // resume read does not fetch P4-P6, so top-entry selection remains the
      // sole responsibility of Complex Stack.
      prepared.exposure = kExposureReady;
      prepared.next_target_valid = 1;
      prepared.next_target_class =
          private_state::kSlotClassFrontierControl;
      prepared.next_target_from_frontier = 0;
    }
  } else if (result.result == kResultNodeSingleChild) {
    const request_control::target_kind child_target =
        request_control::classify_entry(result.single_child);
    if (child_target == request_control::kTargetInvalid ||
        child_target == request_control::kTargetFrontierControl ||
        prepared.next_control.stack_count >=
            short_stack::kLogicalCapacity) {
      return kStatusInvalidTransition;
    }
    const uint8_t physical =
        context.bootstrap_no_pop != 0
            ? (prepared.next_control.stack_count == 0
                   ? 0
                   : static_cast<uint8_t>(
                         (prepared.next_control.stack_top_ptr +
                          short_stack::kLogicalCapacity - 1) %
                         short_stack::kLogicalCapacity))
            : context.selected_physical_index;
    if ((prepared.next_control.entry_valid_mask &
         (uint8_t{1} << physical)) != 0) {
      return kStatusInvalidTransition;
    }
    prepared.next_control.stack_top_ptr = physical;
    ++prepared.next_control.stack_count;
    prepared.next_control.entry_valid_mask = static_cast<uint8_t>(
        prepared.next_control.entry_valid_mask |
        (uint8_t{1} << physical));
    prepared.next_target_valid = 1;
    prepared.next_target_class = child_target;
    prepared.next_target_from_frontier = 1;
    prepared.next_target_entry = result.single_child;
    prepared.exposure = kExposureReady;
    prepared.required_domain_mask = kWritePrivate;
    prepared.private_write_count = 1;
    prepared.changed_frontier_sector_mask =
        frontier_sector_bit(physical);
  } else if (result.result == kResultPrimitiveOpaqueCommit) {
    if (result.committed_hit_valid != 1) return kStatusInvalidResult;
    prepared.required_domain_mask =
        static_cast<uint8_t>(kWritePrivate | kWriteContext);
    prepared.private_write_count = 1;
    // Context192 writes hit and header (four sectors); Context480 writes C
    // only (two sectors). Result-commit ACKs still gate successor exposure.
    prepared.context_write_count = context_commit_write_count();
    expose_next_or_terminal(context, &prepared);
  } else if (result.result == kResultPrimitiveAnyHitBoundary ||
             result.result == kResultPrimitiveIntersectionBoundary) {
    if (result.boundary_private_sector_count == 0 ||
        result.boundary_pds_write_count == 0) {
      return kStatusInvalidResult;
    }
    prepared.exposure = kExposurePaused;
    prepared.required_domain_mask =
        static_cast<uint8_t>(kWritePrivate | kWritePds);
    prepared.private_write_count =
        result.boundary_private_sector_count;
    prepared.pds_write_count = result.boundary_pds_write_count;
  } else {
    expose_next_or_terminal(context, &prepared);
  }

  if (prepared.exposure == kExposureFault) {
    prepared.route = kRouteFault;
    prepared.next_target_valid = 0;
    prepared.next_target_class = private_state::kSlotClassInvalid;
    prepared.next_target_from_frontier = 0;
    prepared.next_target_entry = short_stack::entry_v0();
  }
  // The real post-pop spare survives resident pause and nonterminal Resume.
  // This is a reference handoff, never permission to issue a numerical op.
  if (storage_path_gate::context480_private139_bringup_active() &&
      simulator_profile::node_schedule_enabled() &&
      context.post_pop_top_entry_valid && context.post_pop_control.stack_count &&
      (prepared.exposure == kExposurePaused ||
       (result.result == kResultDedicatedResume && !result.resume_terminal))) {
    prepared.retained_reference_valid = 1;
    prepared.next_target_entry = context.post_pop_top_entry;
  }
  finalize_control(prepared, &prepared.next_control);
  if (private_state::validate_request_control(prepared.next_control) !=
      private_state::kStatusOk) {
    return kStatusInvalidTransition;
  }
  *offer = prepared;
  return kStatusOk;
}

const char *route_name(route_kind route) {
  switch (route) {
    case kRouteSimple: return "simple";
    case kRouteComplexStack: return "complex_stack";
    case kRouteFault: return "fault";
    case kRouteDedicatedResume: return "dedicated_resume";
    default: return "invalid";
  }
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusInvalidContext: return "invalid_context";
    case kStatusInvalidResult: return "invalid_result";
    case kStatusInvalidTransition: return "invalid_transition";
  }
  return "unknown";
}

}  // namespace transition_router
}  // namespace v05
}  // namespace rtcore
