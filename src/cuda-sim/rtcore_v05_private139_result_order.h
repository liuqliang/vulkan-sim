#ifndef RTCORE_V05_PRIVATE139_RESULT_ORDER_H
#define RTCORE_V05_PRIVATE139_RESULT_ORDER_H

#include <cstdint>

#include "rtcore_v05_request_control.h"

namespace rtcore {
namespace v05 {
namespace private139_result_order {

enum policy_kind : uint8_t {
  kInherit = 0,
  kAge = 1,
  kOldestWarp = 2,
  kFewestRemaining = 3,
  kRoundRobin = 4,
};

struct order_v0 {
  policy_kind policy;
  uint16_t cursor;
  const request_control::entry_priority_v1 *priorities;
  // Optional, read-only experiment metadata.  It is never consulted by
  // precedes() or note_grant().
  const request_control::engine_state_v1 *trace_controls;
  uint32_t trace_owner_hw_sid;
};

inline bool precedes(const order_v0 *order, uint16_t left_index,
                     uint64_t left_age, uint16_t right_index,
                     uint64_t right_age) {
  if (order == nullptr || order->policy == kInherit ||
      order->policy == kAge)
    return left_age < right_age ||
           (left_age == right_age && left_index < right_index);
  if (order->policy == kRoundRobin) {
    const uint16_t capacity = request_control::kEntryCount;
    const uint16_t left_distance = static_cast<uint16_t>(
        (left_index + capacity - order->cursor) % capacity);
    const uint16_t right_distance = static_cast<uint16_t>(
        (right_index + capacity - order->cursor) % capacity);
    if (left_distance != right_distance) return left_distance < right_distance;
  } else if (order->priorities != nullptr) {
    const request_control::entry_priority_v1 &left =
        order->priorities[left_index];
    const request_control::entry_priority_v1 &right =
        order->priorities[right_index];
    if (left.primary != right.primary) return left.primary < right.primary;
    if (left.secondary != right.secondary)
      return left.secondary < right.secondary;
    if (left.tertiary != right.tertiary)
      return left.tertiary < right.tertiary;
  }
  return left_age < right_age ||
         (left_age == right_age && left_index < right_index);
}

inline void note_grant(order_v0 *order, uint16_t request_control_index) {
  if (order != nullptr && order->policy == kRoundRobin)
    order->cursor = static_cast<uint16_t>(
        (request_control_index + 1) % request_control::kEntryCount);
}

}  // namespace private139_result_order
}  // namespace v05
}  // namespace rtcore

#endif
