#ifndef RTCORE_V05_RESULT_COMMIT_H
#define RTCORE_V05_RESULT_COMMIT_H

#include <cstdint>
#include <vector>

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
  kStatusWriteNotCaptured,
  kStatusDuplicateCapture,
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
  // M migration policy: domains whose downstream capture seam is integrated.
  // Zero preserves the old transport; final hardware derives coverage from
  // its required writes instead of carrying this software gate.
  uint8_t capture_domain_mask;
  uint8_t reserved_zero[4];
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
  // Existing successor-reference valid, independent of Scheduler Ready.
  uint8_t retained_reference_valid;
  uint8_t reserved_zero[2];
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
  // H: distinct 28-bit capture/completion responsibilities. No payload, host
  // pointer, generation or diagnostic fingerprint belongs in these masks.
  uint32_t capture_required_mask;
  uint32_t captured_write_mask;
  uint32_t elided_write_mask;  // V/O: empty-ordinal diagnostic, not hardware state.
  uint64_t last_capture_cycle;  // M: source-register reuse timing, not a tag.
  uint64_t last_completed_capture_cycle;
  completion_receipt_v1 completion;
  commit_identity_v1 last_completed_identity;
  uint8_t last_completed_valid;
  uint8_t reserved_zero1[7];
};

// V/M binding diagnostics, not hardware commit storage. Binding does not
// reserve a pool position; hardware request identity is only its row8 tag.
struct binding_state_v1 {
  uint8_t live, last_completed_valid;
  uint32_t next_commit_epoch;
  request_control::owner_key_v1 owner;
  commit_identity_v1 last_completed_identity;
  uint64_t last_completed_capture_cycle;
};
static constexpr unsigned kPoolCapacity = 16;

// H source code matches RTL {producer kind3, physical result position2}.
// M snapshot of a combinational admission evaluation, not extra hardware state.
static constexpr unsigned kAdmissionSources = 32;
struct admission_offer_v1 { bool valid; uint8_t row; bool returns_to_warp = false; };
struct admission_view_v1 {
  bool active;
  uint64_t cycle;
  uint8_t base_cursor;
  admission_offer_v1 offers[kAdmissionSources];
  int16_t slot[kAdmissionSources];
  uint32_t accepted;
  int warp_write_source; // M: selected physical producer, or -1 for an idle port.
};

struct engine_state_v1 {
  uint8_t initialized;
  uint8_t reserved_zero[1];
  uint16_t live_count;
  uint16_t pending_count;
  uint16_t completion_ready_count;
  uint64_t accepted_commits;
  uint64_t completed_commits;
  uint64_t observed_completion_taken; // O completion-ready responsibility transfer.
  uint8_t observed_flow_invalid;
  uint64_t identity_rejected_acks;
  uint64_t duplicate_rejected_acks;
  // O: monotonic conservation totals, excluded from hardware payload cost.
  uint64_t required_captures;
  uint64_t captured_writes;
  uint64_t capture_checked_acks;
  uint64_t elided_captures;
  std::vector<entry_state_v1> slots; // H-sized active records only.
  std::vector<uint64_t> reusable_cycle; // M cycle boundary, never a hardware tag.
  binding_state_v1 bindings[request_control::kEntryCount]; // V/M only.
  uint64_t pool_full_stalls;
  uint16_t peak_occupied;
  uint8_t admission_rr; // H5, successor of last actual cyclic-order acceptance.
  // First source to consider for the single Warp result write. The model uses
  // the source-code ring (skipping empty codes); the eight-holder RTL uses H3.
  uint8_t warp_write_rr;
  admission_view_v1 admission; // M/V: software evaluation phases only.

};

void initialize(engine_state_v1 *state, unsigned capacity = kPoolCapacity);
const entry_state_v1 &entry_for_request(const engine_state_v1 &state, unsigned row);
// Freeze offers/free slots once BEFORE any source callback on this cycle.
void begin_admission(engine_state_v1 *state, uint64_t cycle,
                     const admission_offer_v1 (&offers)[kAdmissionSources]);
status_kind bind(engine_state_v1 *state,
                 const request_control::owner_key_v1 &owner);
status_kind try_accept(engine_state_v1 *state,
                       const transition::transition_offer_v1 &offer,
                       const resource_availability_v1 &resources,
                       accept_receipt_v1 *receipt, uint64_t cycle = UINT64_MAX);
status_kind accept_ack(engine_state_v1 *state, const ack_v1 &ack,
                       bool *completion_ready);
// Same domain/ordinal routing as an ACK; this records saved DATA only and
// cannot publish a successor. Identity fields retain their existing V role.
status_kind capture_write(engine_state_v1 *state, const ack_v1 &capture,
                          uint64_t cycle = 0);
// A producer can discover an empty delta before offering data. Remove its
// obligation rather than emitting a zero-mask transaction or fabricated ACK.
status_kind elide_write(engine_state_v1 *state, const ack_v1 &empty,
                       bool *completion_ready);
bool partial_payload(const entry_state_v1 &entry);
status_kind take_completion(engine_state_v1 *state,
                            const request_control::owner_key_v1 &owner,
                            completion_receipt_v1 *receipt, uint64_t cycle = 0);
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
