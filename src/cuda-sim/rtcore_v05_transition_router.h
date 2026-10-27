#ifndef RTCORE_V05_TRANSITION_ROUTER_H
#define RTCORE_V05_TRANSITION_ROUTER_H

#include <cstdint>

#include "rtcore_v05_request_control.h"

namespace rtcore {
namespace v05 {
namespace transition_router {

namespace private_state = rtcore::v05::private_state_352;
namespace request_control = rtcore::v05::request_control;
namespace short_stack = rtcore::v05::short_stack;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidContext,
  kStatusInvalidResult,
  kStatusInvalidTransition,
};

enum producer_kind : uint8_t {
  kProducerInvalid = 0,
  kProducerNode,
  kProducerPrimitive,
  kProducerInstance,
  kProducerFrontierControl,
  kProducerFault,
  kProducerDedicatedResume,
};

enum result_kind : uint8_t {
  kResultInvalid = 0,
  kResultNodeNoChild,
  kResultNodeSingleChild,
  kResultNodeMultiChild,
  kResultPrimitiveNoCandidate,
  kResultPrimitiveOpaqueCommit,
  kResultPrimitiveAnyHitBoundary,
  kResultPrimitiveIntersectionBoundary,
  kResultInstanceNoBlasWork,
  kResultInstanceEnterBlas,
  kResultInstanceParentRestore,
  kResultFrontierControl,
  kResultFault,
  kResultDedicatedResume,
  kResultInstanceInitialize,
  kResultInstanceReturn,
};

enum route_kind : uint8_t {
  kRouteInvalid = 0,
  kRouteSimple,
  kRouteComplexStack,
  kRouteFault,
  kRouteDedicatedResume,
};

enum exposure_kind : uint8_t {
  kExposureInvalid = 0,
  kExposureReady,
  kExposurePaused,
  kExposureTerminalHit,
  kExposureTerminalMiss,
  kExposureFault,
};

enum write_domain_bit : uint8_t {
  kWritePrivate = 1u << 0,
  kWriteContext = 1u << 1,
  kWritePds = 1u << 2,
};

struct route_context_v1 {
  request_control::owner_key_v1 owner;
  uint32_t producer_operation_seq;
  private_state::request_control_v1 post_pop_control;
  short_stack::entry_v0 selected_entry;
  short_stack::entry_v0 post_pop_top_entry;
  float committed_hot_t;
  uint8_t selected_entry_valid;
  uint8_t post_pop_top_entry_valid;
  uint8_t selected_slot_class;
  uint8_t committed_hot_valid;
  uint8_t selected_physical_index;
  uint8_t bootstrap_no_pop;
  uint8_t reserved_zero[2];
};

struct producer_result_v1 {
  uint8_t producer;
  uint8_t result;
  uint8_t child_count;
  uint8_t resume_terminal;
  short_stack::entry_v0 single_child;
  uint8_t committed_hit_valid;
  uint8_t boundary_private_sector_count;
  uint8_t boundary_pds_write_count;
  uint8_t reserved_zero1;
  float committed_hit_t;
};

struct transition_offer_v1 {
  uint8_t valid;
  uint8_t route;
  uint8_t exposure;
  uint8_t required_domain_mask;
  uint8_t private_write_count;
  uint8_t context_write_count;
  uint8_t pds_write_count;
  uint8_t no_second_private_read;
  uint8_t complex_stack_operation_count;
  uint8_t next_target_valid;
  uint8_t next_target_class;
  uint8_t next_target_from_frontier;
  uint8_t changed_frontier_sector_mask;
  // Existing successor-reference valid, independent of Scheduler Ready.
  uint8_t retained_reference_valid;
  uint8_t reserved_zero[2];
  request_control::owner_key_v1 owner;
  uint32_t producer_operation_seq;
  private_state::request_control_v1 next_control;
  short_stack::entry_v0 next_target_entry;
};

// A successor target observes the acceleration-structure context after the
// stack transition.  For ordinary progress that is the current AS; after a
// cross-AS return it is the restored TLAS context.
rtcore::v05::typed_node::ray_policy_v0 successor_ray_policy(
    const private_state::persistent_state_v1 &post_transition_state);

status_kind route(const route_context_v1 &context,
                  const producer_result_v1 &result,
                  transition_offer_v1 *offer);

route_kind classify(producer_kind producer, result_kind result);
const char *route_name(route_kind route);
const char *status_name(status_kind status);

}  // namespace transition_router
}  // namespace v05
}  // namespace rtcore

#endif
