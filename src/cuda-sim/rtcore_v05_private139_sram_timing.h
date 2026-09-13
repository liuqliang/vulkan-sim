#ifndef RTCORE_V05_PRIVATE139_SRAM_TIMING_H
#define RTCORE_V05_PRIVATE139_SRAM_TIMING_H

#include <cstdint>

#include "rtcore_v05_private139_field_contract.h"

namespace rtcore {
namespace v05 {
namespace private139_sram_timing {

namespace fields = rtcore::v05::private139_field_contract;
namespace private_state = rtcore::v05::private_state_139;

static const uint8_t kOperationSlots = 16;
static const uint8_t kInFlightCapacity = 32;

enum layout_kind : uint8_t {
  kLayoutB0 = 0,
  kLayoutF20N,
  kLayoutF20P,
  kLayoutF10N,
};

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusNoSlot,
  kStatusRequestBusy,
  kStatusNotReady,
  kStatusInvalidWrite,
  kStatusInvalidCycle,
};

struct counters_v1 {
  uint64_t demand[private_state::kGroupCount];
  uint64_t grants[private_state::kGroupCount];
  uint64_t bank_conflicts[private_state::kGroupCount];
  uint64_t useful_bytes[private_state::kGroupCount];
  uint64_t activated_bytes[private_state::kGroupCount];
  uint64_t inflight_full_cycles;
  uint64_t response_port_full_cycles;
};

struct operation_slot_v1 {
  uint64_t age;
  uint64_t owner;
  uint64_t epoch;
  uint32_t request_index;
  uint16_t field_masks[private_state::kGroupCount];
  uint16_t write_ceiling[private_state::kGroupCount];
  uint8_t required[private_state::kGroupCount];
  uint8_t issued[private_state::kGroupCount];
  uint8_t ready[private_state::kGroupCount];
  uint8_t active;
  uint8_t committing;
};

struct inflight_v1 {
  uint64_t due_cycle;
  uint8_t slot;
  uint8_t group;
  uint8_t fragment;
  uint8_t valid;
};

// Timing-only candidate for bounded, per-group SRAM service. It consumes the
// field plan after operation-slot reservation; it does not replace the live
// Private352 memory path or claim real-workload cycle results.
struct model_v1 {
  layout_kind layout;
  uint8_t banks[private_state::kGroupCount];
  uint8_t read_latency;
  uint8_t write_latency;
  uint8_t response_ports;
  uint8_t initialized;
  uint8_t cycle_started;
  uint64_t last_cycle;
  uint64_t next_age;
  operation_slot_v1 slots[kOperationSlots];
  inflight_v1 inflight[kInFlightCapacity];
  counters_v1 counters;
};

status_kind initialize(model_v1 *model, layout_kind layout);
status_kind reserve(model_v1 *model, uint32_t request_index,
                    uint64_t owner, uint64_t epoch,
                    const fields::plan_v1 &plan, uint8_t *slot_id);
bool operands_ready(const model_v1 &model, uint8_t slot_id);
status_kind begin_commit(model_v1 *model, uint8_t slot_id,
                         const uint16_t write_masks[private_state::kGroupCount]);
bool commit_ready(const model_v1 &model, uint8_t slot_id);
status_kind release(model_v1 *model, uint8_t slot_id);
status_kind step(model_v1 *model, uint64_t cycle);

}  // namespace private139_sram_timing
}  // namespace v05
}  // namespace rtcore

#endif
