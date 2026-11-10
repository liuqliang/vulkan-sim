#ifndef RTCORE_V05_PRIVATE139_ATOMIC_SRAM_H
#define RTCORE_V05_PRIVATE139_ATOMIC_SRAM_H

#include "rtcore_replay_events.h"

#include <cstdint>

#include "rtcore_v05_private139_field_contract.h"

namespace rtcore {
namespace v05 {
namespace private139_atomic_sram {

namespace fields = rtcore::v05::private139_field_contract;
namespace private_state = rtcore::v05::private_state_139;

static const uint8_t kMaximumBanks = 8;
static const uint8_t kMaximumInflightReads = 32;
static const uint8_t kMaximumInflightWrites = 32;
static const uint8_t kInvalidUnit = 0xffu;
static const uint8_t kTargetCheckpoint = 5;
static const uint8_t kClientCount = 7;
static const uint8_t kFireHistogramBins = kMaximumBanks + 1;

enum client_kind : uint8_t {
  kClientAddress = 0,
  kClientNode = 1,
  kClientPrimitive = 2,
  kClientInstance = 3,
  kClientFrontier = 4,
  kClientCheckpoint = 5,
  kClientWrite = 6,
};

enum preissue_block_kind : uint8_t {
  kPreissueBlockInvalid = 0,
  kPreissueBlockUnit,
  kPreissueBlockPipeline,
  kPreissueBlockResultCapacity,
  kPreissueBlockReturnLane,
  kPreissueBlockWritePriority,
  kPreissueBlockCount,
};

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusBankConflict,
  kStatusReturnLaneConflict,
  kStatusInflightFull,
  kStatusRequestBusy,
  kStatusNotReady,
  kStatusStale,
  kStatusInvalidCycle,
};

enum completion_kind : uint8_t {
  kCompletionAccepted = 0,
  kCompletionLateReject,
  kCompletionStale,
};

// Control tag for one fixed-latency atomic bundle. It contains no Private139
// bytes; the authoritative array is read only when this tag reaches due_cycle.
struct read_tag_v1 {
  uint64_t owner;
  uint64_t private_epoch;
  uint64_t reservation_id;
  uint64_t age;
  uint64_t fire_cycle;
  uint64_t due_cycle;
  uint32_t request_index;
  uint32_t operation_seq;
  uint32_t slot_generation;
  uint16_t field_masks[private_state::kGroupCount];
  uint16_t useful_bytes;
  uint8_t target;
  uint8_t unit_id;
  uint8_t bank;
  uint8_t attempt;
  uint8_t valid;
  uint8_t reserved_zero[3];
};

struct read_request_v1 {
  uint64_t owner;
  uint64_t private_epoch;
  uint64_t reservation_id;
  uint64_t age;
  uint32_t request_index;
  uint32_t operation_seq;
  uint32_t slot_generation;
  uint16_t field_masks[private_state::kGroupCount];
  uint8_t target;
  uint8_t unit_id;
  uint8_t attempt;
  uint8_t reserved_zero[5];
};

// A reliable masked write keeps only its control tag in the SRAM model.  The
// producer/result-commit holding entry remains the payload owner until this
// tag reaches due_cycle and the write is acknowledged.
struct write_tag_v1 {
  uint64_t owner;
  uint64_t private_epoch;
  uint64_t commit_epoch;
  uint64_t age;
  uint64_t fire_cycle;
  uint64_t due_cycle;
  uint32_t request_index;
  uint32_t operation_seq;
  uint16_t field_masks[private_state::kGroupCount];
  uint16_t useful_bytes;
  uint8_t bank;
  uint8_t valid;
  uint8_t reserved_zero[4];
};

struct write_request_v1 {
  uint64_t owner;
  uint64_t private_epoch;
  uint64_t commit_epoch;
  uint64_t age;
  uint32_t request_index;
  uint32_t operation_seq;
  uint16_t field_masks[private_state::kGroupCount];
  bool cold_write = false; // H qualifier: zero Private139 bytes still writes cold34.
  uint8_t reserved_zero[4];
};

struct counters_v1 {
  uint64_t eligible;
  uint64_t attempts;
  uint64_t grants;
  uint64_t bank_conflicts;
  uint64_t return_lane_conflicts;
  uint64_t inflight_full;
  uint64_t request_busy;
  uint64_t returns;
  uint64_t response_accepted;
  uint64_t late_rejects;
  uint64_t stale_drops;
  uint64_t useful_bytes;
  uint64_t accepted_bytes;
  uint64_t discarded_bytes;
  uint64_t write_eligible;
  uint64_t write_attempts;
  uint64_t write_grants;
  uint64_t write_bank_conflicts;
  uint64_t write_request_busy;
  uint64_t write_inflight_full;
  uint64_t write_returns;
  uint64_t write_acks;
  uint64_t write_useful_bytes;
  uint64_t context_reads,context_writes,context_bank_conflicts;
  uint64_t address_eligible;
  uint64_t address_attempts;
  uint64_t address_grants;
  uint64_t address_bank_conflicts;
  uint64_t address_blocked_write_priority;
  uint64_t read_eligible_by_target[kTargetCheckpoint + 1];
  uint64_t read_attempts_by_target[kTargetCheckpoint + 1];
  uint64_t read_grants_by_target[kTargetCheckpoint + 1];
  uint64_t read_bank_conflicts_by_target[kTargetCheckpoint + 1];
  uint64_t read_return_conflicts_by_target[kTargetCheckpoint + 1];
  uint64_t read_inflight_full_by_target[kTargetCheckpoint + 1];
  uint64_t read_request_busy_by_target[kTargetCheckpoint + 1];
  uint64_t read_returns_by_target[kTargetCheckpoint + 1];
  uint64_t read_accepted_by_target[kTargetCheckpoint + 1];
  uint64_t read_late_rejects_by_target[kTargetCheckpoint + 1];
  uint64_t read_stale_by_target[kTargetCheckpoint + 1];
  uint64_t preissue_blocked[kTargetCheckpoint + 1]
                            [kPreissueBlockCount];
  uint64_t bank_conflict_winner_loser[kClientCount][kClientCount];
  uint64_t fire_count_histogram[kFireHistogramBins];
  uint64_t fire_combination_histogram[1u << kClientCount];
  uint64_t observed_cycles;
};

struct model_v1 {
  // M: host due events; a speculative model copy carries its own events.
  uint8_t replay_events_enabled;
  mutable rtcore::replay_events::due_calendar replay_reads, replay_writes;

  uint8_t bank_count;
  uint8_t read_latency;
  uint8_t initialized;
  uint8_t cycle_started;
  uint8_t reserved_zero[4];
  uint64_t last_cycle;
  uint64_t bank_last_read_cycle[kMaximumBanks];
  uint8_t bank_last_read_valid[kMaximumBanks];
  uint8_t bank_last_client[kMaximumBanks];
  uint8_t current_fire_count;
  uint8_t current_fire_mask;
  uint8_t reserved_one;
  read_tag_v1 inflight[kMaximumInflightReads];
  write_tag_v1 writes[kMaximumInflightWrites];
  counters_v1 counters;
};

status_kind initialize(model_v1 *model, uint8_t bank_count,
                       uint8_t read_latency);
uint8_t bank_for_request(const model_v1 &model, uint32_t request_index);

// Address preparation and execution reads share the same physical bank port.
// The integration records an address-read fire through this function.
status_kind note_address_read(model_v1 *model, uint32_t request_index,
                              uint64_t cycle);
status_kind note_context_access(model_v1 *model,uint32_t row,uint64_t cycle,bool write);
void note_address_write_priority(model_v1 *model);
void note_preissue_block(model_v1 *model, uint8_t target,
                         preissue_block_kind reason);
bool bank_available(const model_v1 &model, uint32_t request_index,
                    uint64_t cycle);

status_kind issue_read(model_v1 *model, const read_request_v1 &request,
                       uint64_t cycle, read_tag_v1 *tag);
status_kind step(model_v1 *model, uint64_t cycle);
bool peek_due(const model_v1 &model, uint64_t after_age,
              read_tag_v1 *tag);
status_kind complete(model_v1 *model, const read_tag_v1 &tag,
                     completion_kind completion);
status_kind issue_write(model_v1 *model, const write_request_v1 &request,
                        uint64_t cycle, write_tag_v1 *tag);
bool peek_due_write(const model_v1 &model, uint64_t after_age,
                    write_tag_v1 *tag);
status_kind complete_write(model_v1 *model, const write_tag_v1 &tag);
uint8_t inflight_count(const model_v1 &model);
uint8_t inflight_write_count(const model_v1 &model);

const char *status_name(status_kind status);

}  // namespace private139_atomic_sram
}  // namespace v05
}  // namespace rtcore

#endif
