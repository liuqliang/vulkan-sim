#ifndef RTCORE_V05_RESULT_COMMIT_H
#define RTCORE_V05_RESULT_COMMIT_H

#include <cstdint>

#include "rtcore_v05_transition_router.h"

namespace rtcore {
namespace v05 {
namespace result_commit {

namespace private_state = rtcore::v05::private_state_352;
namespace request_control = rtcore::v05::request_control;
namespace transition = rtcore::v05::transition_router;

static const uint8_t kPrivateAckLimit = 12;
// A paused Context480 request can publish six T and two E sectors before
// exposing its shader boundary. Legacy Context192 commits still issue four.
static const uint8_t kContextAckLimit = 8;
static const uint8_t kLegacyContextWriteCount = 4;
static const uint8_t kPdsAckLimit = 8;

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusEntryAlreadyLive,
  kStatusEntryNotLive,
  kStatusOwnerMismatch,
  kStatusCommitInFlight,
  kStatusCommitBackpressure,
  kStatusCommitEpochExhausted,
  kStatusInvalidOffer,
  kStatusAckIdentityMismatch,
  kStatusAckNotRequired,
  kStatusDuplicateAck,
  kStatusNoCompletion,
  kStatusCompletionNotConsumed,
  kStatusNotQuiescent,
};

struct commit_identity_v1 {
  request_control::owner_key_v1 owner;
  uint32_t producer_operation_seq;
  uint32_t commit_epoch;
};

struct resource_availability_v1 {
  uint8_t private_write_slots;
  uint8_t context_write_slots;
  uint8_t pds_write_slots;
  uint8_t reserved_zero[5];
};

struct ack_v1 {
  commit_identity_v1 identity;
  uint8_t domain;
  uint8_t write_ordinal;
  uint8_t reserved_zero[6];
};

struct accept_receipt_v1 {
  uint8_t valid;
  uint8_t required_domain_mask;
  uint8_t private_write_count;
  uint8_t context_write_count;
  uint8_t pds_write_count;
  uint8_t completion_ready;
  uint8_t reserved_zero[2];
  uint32_t required_ack_mask;
  commit_identity_v1 identity;
};

struct completion_receipt_v1 {
  uint8_t valid;
  uint8_t route;
  uint8_t exposure;
  uint8_t next_target_valid;
  uint8_t next_target_class;
  uint8_t reserved_zero[3];
  uint32_t acknowledged_mask;
  commit_identity_v1 identity;
  private_state::request_control_v1 committed_control;
  rtcore::v05::short_stack::entry_v0 next_target_entry;
};

struct entry_state_v1 {
  uint8_t live;
  uint8_t pending;
  uint8_t completion_ready;
  uint8_t reserved_zero;
  uint32_t next_commit_epoch;
  request_control::owner_key_v1 owner;
  commit_identity_v1 identity;
  transition::transition_offer_v1 offer;
  uint32_t required_ack_mask;
  uint32_t acknowledged_ack_mask;
  completion_receipt_v1 completion;
  commit_identity_v1 last_completed_identity;
  uint8_t last_completed_valid;
  uint8_t reserved_zero1[7];
};

struct engine_state_v1 {
  uint8_t initialized;
  uint8_t reserved_zero[1];
  uint16_t live_count;
  uint16_t pending_count;
  uint16_t completion_ready_count;
  uint64_t accepted_commits;
  uint64_t completed_commits;
  uint64_t identity_rejected_acks;
  uint64_t duplicate_rejected_acks;
  entry_state_v1 entries[request_control::kEntryCount];
};

void initialize(engine_state_v1 *state);
status_kind bind(engine_state_v1 *state,
                 const request_control::owner_key_v1 &owner);
status_kind try_accept(engine_state_v1 *state,
                       const transition::transition_offer_v1 &offer,
                       const resource_availability_v1 &resources,
                       accept_receipt_v1 *receipt);
status_kind accept_ack(engine_state_v1 *state, const ack_v1 &ack,
                       bool *completion_ready);
status_kind take_completion(engine_state_v1 *state,
                            const request_control::owner_key_v1 &owner,
                            completion_receipt_v1 *receipt);
status_kind retire(engine_state_v1 *state,
                   const request_control::owner_key_v1 &owner);

uint32_t ack_bit(uint8_t domain, uint8_t write_ordinal);
bool identities_equal(const commit_identity_v1 &left,
                      const commit_identity_v1 &right);
const char *status_name(status_kind status);

}  // namespace result_commit
}  // namespace v05
}  // namespace rtcore

#endif
