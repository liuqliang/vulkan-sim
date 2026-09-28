#ifndef RTCORE_V05_MEMORY_ISSUE_BUNDLE_H
#define RTCORE_V05_MEMORY_ISSUE_BUNDLE_H

#include <cstdint>

namespace rtcore {
namespace v05 {
namespace memory_issue_bundle {

// The cross-module ABI is deliberately small and fixed.  Wider future
// frontends require an explicit interface revision rather than an unbounded
// host container crossing the cuda-sim/gpgpu-sim boundary.
static const uint32_t kInterfaceMaxWidth = 4u;
// The default-off candidate instantiates four Memory Unit request frontends,
// matching the existing four-sector Shared backend.  This is a candidate
// resource count, not an independently configurable bundle-width knob.
static const uint32_t kCandidateMemoryFrontendWidth = 4u;

struct width_inputs_v1 {
  uint32_t memory_frontend_width;
  uint32_t shared_backend_issue_width;
};

inline bool width_inputs_valid(const width_inputs_v1 &inputs) {
  return inputs.memory_frontend_width != 0u &&
         inputs.shared_backend_issue_width != 0u;
}

inline uint32_t derive_width(const width_inputs_v1 &inputs) {
  if (!width_inputs_valid(inputs)) return 0u;
  uint32_t width = inputs.memory_frontend_width;
  if (inputs.shared_backend_issue_width < width) {
    width = inputs.shared_backend_issue_width;
  }
  if (kInterfaceMaxWidth < width) width = kInterfaceMaxWidth;
  return width;
}

// required_direction: -1 keeps the legacy unrestricted export; 0/1 fixes
// this wavefront's direction. Refusal does not pop or scan past the FIFO head.
template <typename Queue, typename Snapshot>
inline bool pop_matching_head(Queue &queue, int required_direction,
                              Snapshot *snapshot) {
  if (queue.empty() ||
      (required_direction >= 0 &&
       bool(queue.front().is_write) != bool(required_direction))) return false;
  *snapshot = queue.front();
  queue.pop_front();
  return true;
}

}  // namespace memory_issue_bundle
}  // namespace v05
}  // namespace rtcore

#endif
