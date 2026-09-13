#ifndef RTCORE_V05_PRIVATE139_LIVE_LAUNCH_H
#define RTCORE_V05_PRIVATE139_LIVE_LAUNCH_H

#include "rtcore_v05_fetch_target_queue.h"
#include "rtcore_v05_private_frontier_layout.h"
#include "rtcore_v05_private_state_139_codec.h"

namespace rtcore {
namespace v05 {
namespace private139_live_launch {

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidRay,
  kStatusInvalidAs,
  kStatusInvalidRoot,
  kStatusEncodingRejected,
  kStatusProjectionMismatch,
};

// Builds the candidate's initial private payload from the actual admission
// carrier. The root itself remains a bootstrap target, outside F.
status_kind make_image(
    const private_frontier::root_private_operands_v0 &operands,
    const typed_node::ray_policy_v0 &policy,
    const fetch_target::target_reference_v0 &root,
    private_state_139::image_v1 *image);

// The first live typed consumer uses the admission-seeded R/A groups.
// Private352 remains a fail-closed comparison source until its cold fields
// have migrated; this operation does not model a 139B memory access latency.
status_kind consume_root_node(
    const private_state_139::image_v1 &image,
    const private_frontier::root_private_operands_v0 &legacy,
    const typed_node::ray_policy_v0 &legacy_policy,
    private_frontier::root_private_operands_v0 *operands,
    typed_node::ray_policy_v0 *policy);

const char *status_name(status_kind status);

}  // namespace private139_live_launch
}  // namespace v05
}  // namespace rtcore

#endif
