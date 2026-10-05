#ifndef RTCORE_BACKEND_V1_FRONTIER_RING_H
#define RTCORE_BACKEND_V1_FRONTIER_RING_H

#include "rtcore_v05_short_stack_replay.h"

namespace rtcore {
namespace backend_v1 {
namespace ss = v05::short_stack;

// H: lossless attributes of an Entry, not its address/near-t payload. The
// current carrier is 16 bits per entry; this is not a minimal encoding claim.
struct frontier_attribute {
  uint8_t payload_kind;
  uint8_t control;
};
inline frontier_attribute attributes(const ss::entry_v0 &e) {
  frontier_attribute a = {e.payload_kind, e.control};
  return a;
}
inline bool recovery_anchor(frontier_attribute a) {
  return a.payload_kind == v05::typed_node::kInternalPayloadKind &&
         ss::control_kind(a.control) != ss::kEntryCrossAsReturn;
}

// Node may publish the post-pop top on a no-child result, or relocate the
// protected Return during merge/recovery. Retained ordinary payloads have no
// consumer. This mask is formed before Numeric from Control alone.
inline uint8_t node_post_payload_mask(uint8_t top, uint8_t count, bool cross_as) {
  if (!count || count > 6 || top >= 6) return 0;
  uint8_t mask = uint8_t{1} << top;
  if (cross_as) mask |= uint8_t{1} << ((top + count - 1) % 6);
  return mask;
}

// H: bounded placement decision. Prefix contains newly generated work after
// the existing replay/parent-resume policy has selected its representation.
// Old payloads are deliberately absent from this interface. Attributes come
// from already validated Entry writes; payload validity is the caller contract.
struct frontier_ring_input {
  frontier_attribute old_attributes[6];
  frontier_attribute prefix[6];
  uint8_t top, count, cross_as, lost, prefix_count;
};
struct frontier_ring_plan {
  frontier_attribute next_attributes[6];
  uint8_t top, count, valid_mask, lost, overflowed;
  uint8_t prefix_write_mask;
  uint8_t kept_prefix, kept_old;
  uint8_t return_move, return_source, return_destination;
};

inline bool plan_frontier_ring(const frontier_ring_input &in,
                               frontier_ring_plan *out) {
  if (!out) return false;
  *out = frontier_ring_plan();
  if (in.top >= 6 || in.count > 6 || in.cross_as > 1 || in.lost > 1 ||
      !in.prefix_count || in.prefix_count > 6 || in.count < in.cross_as)
    return false;
  const unsigned old_count = in.count - in.cross_as;
  for (unsigned i = 0; i < in.count; ++i) {
    const frontier_attribute a = in.old_attributes[(in.top + i) % 6];
    const bool is_return = ss::control_kind(a.control) == ss::kEntryCrossAsReturn;
    if (is_return != (in.cross_as && i == in.count - 1u)) return false;
    if (!is_return && ss::control_domain(a.control) != in.cross_as) return false;
  }
  for (unsigned i = 0; i < in.prefix_count; ++i) {
    if (ss::control_kind(in.prefix[i].control) == ss::kEntryCrossAsReturn ||
        ss::control_domain(in.prefix[i].control) != in.cross_as) return false;
  }
  // Input may be a drained recovery state. The caller owns parent bailout;
  // the output must still end in a recoverable anchor whenever lost is set.
  const unsigned total = in.prefix_count + old_count;
  const unsigned capacity = 6 - in.cross_as;
  unsigned retained = total < capacity ? total : capacity;
  frontier_ring_plan p = {};
  p.overflowed = total > capacity;
  p.lost = in.lost || p.overflowed;
  while (p.lost && retained) {
    const unsigned i = retained - 1;
    const frontier_attribute a = i < in.prefix_count ? in.prefix[i] :
        in.old_attributes[(in.top + i - in.prefix_count) % 6];
    if (recovery_anchor(a)) break;
    --retained;
  }
  if (!retained) return false;
  p.kept_prefix = retained < in.prefix_count ? retained : in.prefix_count;
  p.kept_old = retained - p.kept_prefix;
  p.top = (in.top + 6 - p.kept_prefix) % 6;
  p.count = retained + in.cross_as;
  for (unsigned i = 0; i < p.count; ++i)
    p.valid_mask |= uint8_t(1u << ((p.top + i) % 6));
  for (unsigned i = 0; i < p.kept_prefix; ++i) {
    const unsigned dst = (p.top + i) % 6;
    p.prefix_write_mask |= uint8_t(1u << dst);
    p.next_attributes[dst] = in.prefix[i];
  }
  for (unsigned i = 0; i < p.kept_old; ++i) {
    const unsigned pos = (in.top + i) % 6;
    p.next_attributes[pos] = in.old_attributes[pos];
  }
  if (in.cross_as) {
    p.return_source = (in.top + in.count - 1) % 6;
    p.return_destination = (p.top + retained) % 6;
    p.return_move = p.return_source != p.return_destination;
    p.next_attributes[p.return_destination] = in.old_attributes[p.return_source];
  }
  *out = p;
  return true;
}
}  // namespace backend_v1
}  // namespace rtcore
#endif
