#ifndef RTCORE_V05_PRIVATE139_LIVE_LAUNCH_H
#define RTCORE_V05_PRIVATE139_LIVE_LAUNCH_H

#include "rtcore_v05_fetch_target_queue.h"
#include "rtcore_v05_private_frontier_layout.h"
#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_private_state_352_codec.h"

namespace rtcore {
namespace v05 {
namespace private139_live_launch {

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidRay,
  kStatusInvalidAs,
  kStatusInvalidRoot,
  kStatusInvalidFrontier,
  kStatusEncodingRejected,
  kStatusProjectionMismatch,
};

enum mismatch_bit : uint8_t {
  kMismatchCommittedHit = 1u << 0,
  kMismatchActiveAs = 1u << 1,
  kMismatchRay = 1u << 2,
  kMismatchPolicy = 1u << 3,
  kMismatchPrivateHot = 1u << 4,
};

// Builds the candidate's initial private payload from the actual admission
// carrier. The root itself remains a bootstrap target, outside F.
status_kind make_image(
    const private_frontier::root_private_operands_v0 &operands,
    const typed_node::ray_policy_v0 &policy,
    const fetch_target::target_reference_v0 &root,
    private_state_139::image_v1 *image);

// Mirrors R/A/I after the owning Private352 result commit is complete.
// Physical timing and the cold traversal state remain on Private352.
status_kind refresh_committed_ray_as(
    const private_state_352::persistent_state_v1 &committed,
    private_state_139::image_v1 *image);

status_kind refresh_committed_frontier(
    const private_state_352::persistent_state_v1 &committed,
    const private_state_352::request_control_v1 &control,
    private_state_139::image_v1 *image);

// The live Node consumer uses admission-seeded or committed R/A groups.
// Private352 remains a fail-closed comparison source until its cold fields
// have migrated; this operation does not model a 139B memory access latency.
status_kind consume_root_node(
    const private_state_139::image_v1 &image,
    const private_frontier::root_private_operands_v0 &legacy,
    const typed_node::ray_policy_v0 &legacy_policy,
    private_frontier::root_private_operands_v0 *operands,
    typed_node::ray_policy_v0 *policy,
    uint8_t *mismatch_mask = NULL);

// Uses the 20B I group for a typed Primitive after checking the current
// Private352 projection. This does not replace the 352B timing path.
status_kind consume_primitive_instance(
    const private_state_139::image_v1 &image,
    const private_frontier::instance_shader_projection_v0 &legacy,
    private_frontier::instance_shader_projection_v0 *instance);

// Form an ordinary target packet from the finite SRAM R/A/I response, a
// checked live AS binding and (when hot_valid) a timed Context C response.
// Neither the Private352 image nor an old target projection is an operand.
status_kind project_timed_target(
    const private_state_139::image_v1 &image,
    fetch_target::target_kind target,
    const fetch_target::target_reference_v0 &reference,
    const typed_blas::as_decode_context_v0 &live_as,
    const private_frontier::committed_hit_projection_v0 &committed_c,
    private_frontier::root_private_operands_v0 *operands,
    private_frontier::instance_shader_projection_v0 *instance,
    typed_node::ray_policy_v0 *policy);

const char *status_name(status_kind status);

}  // namespace private139_live_launch
}  // namespace v05
}  // namespace rtcore

#endif
