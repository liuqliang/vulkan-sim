#ifndef RTCORE_V05_PRIVATE139_ARB_TRACE_H
#define RTCORE_V05_PRIVATE139_ARB_TRACE_H

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "rtcore_v05_private139_result_order.h"

namespace rtcore {
namespace v05 {
namespace private139_arb_trace {

inline bool enabled() {
  static const bool active = []() {
    const char *value = std::getenv(
        "VULKAN_SIM_RTCORE_V05_PRIVATE139_ARB_PMU_CANDIDATE");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return active;
}

inline unsigned remaining_lanes(
    const request_control::engine_state_v1 &controls, uint8_t slot) {
  unsigned remaining = 0;
  for (unsigned index = 0; index < request_control::kEntryCount; ++index) {
    const auto &entry = controls.entries[index];
    if (entry.live == 1 && entry.owner.resident_warp_slot == slot &&
        entry.control.lifecycle_state != private_state_352::kLifecyclePaused &&
        entry.control.lifecycle_state != private_state_352::kLifecycleTerminal)
      ++remaining;
  }
  return remaining;
}

struct candidate_snapshot {
  uint32_t request_identity;
  uint32_t request_generation;
  uint64_t mutation_epoch;
  uint16_t request_index;
  uint8_t resident_warp_slot;
  uint8_t valid;
  unsigned remaining;
};

inline candidate_snapshot capture(
    const request_control::engine_state_v1 *controls, uint16_t index) {
  candidate_snapshot result = {};
  if (controls == nullptr || index >= request_control::kEntryCount)
    return result;
  const auto &entry = controls->entries[index];
  if (entry.live != 1) return result;
  result.request_identity = entry.owner.request_identity;
  result.request_generation = entry.owner.request_generation;
  result.mutation_epoch = entry.mutation_epoch;
  result.request_index = index;
  result.resident_warp_slot = entry.owner.resident_warp_slot;
  result.remaining = remaining_lanes(*controls, entry.owner.resident_warp_slot);
  result.valid = 1;
  return result;
}

inline void grant(const char *stage, uint32_t owner_hw_sid, uint64_t cycle,
                  unsigned scope, const candidate_snapshot &winner) {
  if (!enabled() || winner.valid != 1) return;
  std::printf(
      "GPGPU-Sim RTCORE_V05_PRIVATE139_ARB_PMU_GRANT "
      "schema=1 stage=%s owner_hw_sid=%u cycle=%llu scope=%u "
      "request_identity=%u request_generation=%u mutation_epoch=%llu "
      "request_index=%u resident_warp_slot=%u remaining=%u\n",
      stage, owner_hw_sid, static_cast<unsigned long long>(cycle), scope,
      winner.request_identity, winner.request_generation,
      static_cast<unsigned long long>(winner.mutation_epoch),
      winner.request_index, winner.resident_warp_slot, winner.remaining);
}

inline void grant(const char *stage, uint32_t owner_hw_sid, uint64_t cycle,
                  unsigned scope,
                  const request_control::engine_state_v1 &controls,
                  uint16_t winner_index) {
  if (!enabled()) return;
  grant(stage, owner_hw_sid, cycle, scope,
        capture(&controls, winner_index));
}

inline void pair(const char *stage, uint32_t owner_hw_sid, uint64_t cycle,
                 unsigned scope, const candidate_snapshot &winner,
                 const candidate_snapshot &loser) {
  if (!enabled() || winner.valid != 1 || loser.valid != 1 ||
      winner.request_index == loser.request_index)
    return;
  std::printf(
      "GPGPU-Sim RTCORE_V05_PRIVATE139_ARB_PMU_EVENT "
      "schema=1 stage=%s owner_hw_sid=%u cycle=%llu scope=%u "
      "winner_request_identity=%u winner_generation=%u "
      "winner_mutation_epoch=%llu winner_slot=%u winner_remaining=%u "
      "loser_request_identity=%u loser_generation=%u "
      "loser_mutation_epoch=%llu loser_slot=%u loser_remaining=%u\n",
      stage, owner_hw_sid, static_cast<unsigned long long>(cycle), scope,
      winner.request_identity, winner.request_generation,
      static_cast<unsigned long long>(winner.mutation_epoch),
      winner.resident_warp_slot, winner.remaining,
      loser.request_identity, loser.request_generation,
      static_cast<unsigned long long>(loser.mutation_epoch),
      loser.resident_warp_slot, loser.remaining);
}

inline void pair(const char *stage, uint32_t owner_hw_sid, uint64_t cycle,
                 unsigned scope,
                 const request_control::engine_state_v1 &controls,
                 uint16_t winner_index, uint16_t loser_index) {
  if (!enabled()) return;
  pair(stage, owner_hw_sid, cycle, scope,
       capture(&controls, winner_index), capture(&controls, loser_index));
}

inline void pair(const char *stage, uint64_t cycle, unsigned scope,
                 const private139_result_order::order_v0 *order,
                 uint16_t winner_index, uint16_t loser_index) {
  if (order == nullptr || order->trace_controls == nullptr) return;
  pair(stage, order->trace_owner_hw_sid, cycle, scope,
       *order->trace_controls, winner_index, loser_index);
}

}  // namespace private139_arb_trace
}  // namespace v05
}  // namespace rtcore

#endif
