#ifndef RTCORE_V05_CONTEXT_480_BRIDGE_H
#define RTCORE_V05_CONTEXT_480_BRIDGE_H

#include "rtcore_v05_context_480_codec.h"
#include "rtcore_v05_context_192_codec.h"
#include "rtcore_v05_typed_stack_kernel.h"
#include "rtcore_v05_primitive_result_semantic_applier.h"
#include "rtcore_v05_private_state_384_operand_materializer.h"
#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_private_state_352_codec.h"

namespace rtcore {
namespace v05 {
namespace context_480 {

// Default-off V0.5 B/C adapter. This is a differential bridge, not
// acceptance of the detached Context ABI.
// The binding keeps the host functional-model handle out of B: the hardware
// image carries the device BVH base, and a validated live binding supplies
// the host handle only when reconstructing the old compatibility view.
struct input_binding_v1 {
  uint64_t host_root;
  uint64_t device_base;
  uint32_t root_block_index;
  uint8_t as_format;
  uint64_t payload_base;
  uint32_t payload_bytes;
};

status_kind encode_input_b(
    const context_192::ray_payload_v1 &old_payload,
    const input_binding_v1 &binding, input_b_v1 *record);
status_kind decode_input_b(
    const input_b_v1 &record, const input_binding_v1 &live_binding,
    context_192::ray_payload_v1 *old_payload);

status_kind encode_committed_projection(
    const typed_stack::committed_hit_projection_v0 &hit,
    committed_c_v1 *record);
status_kind decode_committed_projection(
    const committed_c_v1 &record,
    typed_stack::committed_hit_projection_v0 *hit);

// Encode/decode the primitive's pause event without consulting the retained
// Private352 boundary image. The caller supplies the rest of the checkpoint
// (ray, active AS and frontier); this bridge owns only the primitive resume
// fields. Publishing E/T still requires timed Global writes and ACKs.
status_kind encode_primitive_pause(
    const primitive_semantic::semantic_plan_v0 &semantic,
    checkpoint_t_v1 *checkpoint, event_e_v1 *event);
// The frontier argument must be supplied by a finite Private139 F service at
// runtime. This pure converter does not grant or model that service itself.
struct pause_checkpoint_source_v1 {
  private_state_352::request_control_v1 control;
  typed_primitive::route_input_v0 primitive;
  private_state_139::image_v1 private139;
  uint8_t selected_entry[10];
  uint8_t pending_parent_entry[10];
};
status_kind encode_pause_checkpoint(
    const pause_checkpoint_source_v1 &source,
    const primitive_semantic::semantic_plan_v0 &semantic,
    checkpoint_t_v1 *checkpoint, event_e_v1 *event,
    bool retain_resident_stack = false);
status_kind decode_primitive_pause(
    const checkpoint_t_v1 &checkpoint, const event_e_v1 &event,
    private_state_384::operand_materializer::software_boundary_v1 *boundary);
// Temporary typed adapter for the still-legacy P2/P8 resubmit materializer.
// The bytes are derived only from timed E data; no Private352 P7 read occurs.
status_kind make_compat_resubmit_identity_sector(
    const event_e_v1 &event, uint8_t bytes[32]);
// Temporary adapter for the remaining Private352 resubmit collector. Its P8
// projection is formed entirely from returned timed T and E bytes.
status_kind make_compat_resubmit_resume_sector(
    const checkpoint_t_v1 &checkpoint, const event_e_v1 &event,
    uint8_t bytes[32]);
// The C head is a timed 32-byte Global response. It supplies committed-hit
// validity and bound; T supplies the current Instance projection.
status_kind make_compat_resubmit_hot_sector(
    const checkpoint_t_v1 &checkpoint, const uint8_t c_head[32],
    uint8_t bytes[32]);

struct shader_return_v1 {
  float current_t_max;
  uint8_t bound_valid;
  uint8_t committed_valid;
  uint8_t committed_changed;
};
status_kind encode_shader_return(const shader_return_v1 &source,
                                 return_r_v1 *record);
status_kind decode_shader_return(const return_r_v1 &record,
                                 shader_return_v1 *result);

}  // namespace context_480
}  // namespace v05
}  // namespace rtcore

#endif
