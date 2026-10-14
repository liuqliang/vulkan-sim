#ifndef RTCORE_V05_PRIVATE139_ADDRESS_PREFETCH_H
#define RTCORE_V05_PRIVATE139_ADDRESS_PREFETCH_H

#include <cstdint>

#include "rtcore_v05_private139_address_descriptor.h"
#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_request_control.h"

namespace rtcore {
namespace v05 {
namespace private139_address_prefetch {

namespace private_state = rtcore::v05::private_state_139;
namespace request_control = rtcore::v05::request_control;

static const uint8_t kMaximumBanks = 8;
static const uint8_t kNoFrontierIndex = 0xffu;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusBankBusy,
  kStatusNotReady,
  kStatusOwnerMismatch,
  kStatusStale,
  kStatusInvalidFrontier,
  kStatusInvalidTarget,
  kStatusAddressOverflow,
  kStatusInvalidCycle,
};

enum register_state_kind : uint8_t {
  kRegisterFree = 0,
  kRegisterInflight,
  kRegisterAddressReady,
};

// A side-effect-free RequestControl nomination. producer_operation_seq is not
// assigned until the Global Scheduler grants an operation slot.
struct nomination_v1 {
  uint64_t owner;
  uint64_t private_epoch;
  uint64_t request_mutation_epoch;
  uint64_t age;
  short_stack::entry_v0 selected_entry;
  uint32_t request_index;
  uint8_t target;
  uint8_t selected_frontier_index;
  uint8_t selected_entry_valid;
  uint8_t reserved_zero[1];
};

struct bank_register_v1 {
  nomination_v1 nomination;
  address_ready_v1 ready;
  uint64_t due_cycle;
  uint8_t state;
  uint8_t reserved_zero[7];
};

struct counters_v1 {
  uint64_t eligible;
  uint64_t attempts;
  uint64_t grants;
  uint64_t returns;
  uint64_t bootstrap_publishes;
  uint64_t successor_publishes; // O: registered Entry + Control AS, no SRAM read.
  uint64_t register_full;
  uint64_t owner_stale_drops;
  uint64_t mutation_stale_drops;
  uint64_t scheduler_grants;
  uint64_t local_latch_transfers;
  uint64_t useful_private_bytes;
  uint64_t register_inflight_cycles;
  uint64_t address_ready_wait_cycles;
  uint64_t register_full_cycles;
  uint64_t register_inflight_cycles_by_bank[kMaximumBanks];
  uint64_t address_ready_wait_cycles_by_bank[kMaximumBanks];
  uint64_t register_full_cycles_by_bank[kMaximumBanks];
  uint8_t max_inflight_registers;
  uint8_t max_address_ready_registers;
  uint8_t reserved_zero[6];
};

struct model_v1 {
  uint8_t bank_count;
  uint8_t read_latency;
  uint8_t initialized;
  uint8_t cycle_started;
  uint8_t reserved_zero[4];
  uint64_t last_cycle;
  bank_register_v1 banks[kMaximumBanks];
  counters_v1 counters;
};

status_kind initialize(model_v1 *model, uint8_t bank_count,
                       uint8_t read_latency);
uint8_t bank_for_request(const model_v1 &model, uint32_t request_index);

status_kind issue_nonroot(model_v1 *model,
                          const private_state::array_v1 &array,
                          const nomination_v1 &nomination,
                          uint64_t cycle);

status_kind publish_bootstrap(model_v1 *model,
                              const nomination_v1 &nomination,
                              uint64_t bvh_address,
                              uint8_t payload_kind,
                              uint16_t transaction_bytes);

// Consume the producer/RC-owned selected Entry. AS/hot come from the actual
// Control binding; no private row or frontier payload is consulted.
status_kind publish_successor(model_v1 *model,
                             const private_state::array_v1 &array,
                             const nomination_v1 &nomination,
                             const short_stack::entry_v0 &entry);

status_kind step(model_v1 *model, const private_state::array_v1 &array,
                 uint64_t cycle);

status_kind peek_ready(const model_v1 &model, uint8_t bank,
                       address_ready_v1 *ready);

// A successful grant atomically transfers the derived descriptor to the
// caller and frees the bank register. A mutation mismatch drops stale data.
status_kind grant_ready(model_v1 *model, uint8_t bank,
                        uint64_t current_request_mutation_epoch,
                        address_ready_v1 *ready);

// Transfer a returned descriptor into its RequestControl Ready latch. This
// releases only the transient Private-bank register, not the private row.
status_kind transfer_ready(model_v1 *model, uint8_t bank,
                           uint64_t current_request_mutation_epoch,
                           address_ready_v1 *ready);
status_kind note_latched_scheduler_grant(model_v1 *model,
                                         const address_ready_v1 &ready);

const char *status_name(status_kind status);

}  // namespace private139_address_prefetch
}  // namespace v05
}  // namespace rtcore

#endif
