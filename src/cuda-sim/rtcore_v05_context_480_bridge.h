#ifndef RTCORE_V05_CONTEXT_480_BRIDGE_H
#define RTCORE_V05_CONTEXT_480_BRIDGE_H

#include "rtcore_v05_context_480_codec.h"
#include "rtcore_v05_context_192_codec.h"
#include "rtcore_v05_typed_stack_kernel.h"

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

}  // namespace context_480
}  // namespace v05
}  // namespace rtcore

#endif
