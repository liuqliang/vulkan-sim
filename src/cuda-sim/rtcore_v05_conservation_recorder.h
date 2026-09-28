#ifndef RTCORE_V05_CONSERVATION_RECORDER_H
#define RTCORE_V05_CONSERVATION_RECORDER_H

#include <cstdint>

#include "rtcore_v05_private_frontier_layout.h"

#ifndef RTCORE_SEMANTIC_AUDIT
#define RTCORE_SEMANTIC_AUDIT 0
#endif

namespace rtcore {
namespace v05 {
namespace conservation {

enum event_kind : uint8_t {
  kEventInvalid = 0,
  kEventTargetReserved,
  kEventMemoryRequest,
  kEventMemoryZero,
  kEventMemoryResponse,
  kEventTargetReady,
  kEventTypedOperation,
  kEventTargetConsumed,
  kEventResultCommitBegin,
  kEventResultCommitAck,
  kEventResultCommitZero,
  kEventPublicationArm,
  kEventPublicationAck,
  kEventLaneCompletion,
  kEventWarpAdmit,
  kEventWarpCompletion,
  kEventCohortLaunch,
  kEventCohortComplete,
  kEventResubmit,
  kEventTerminalRelease,
  kEventRetire,
};

enum foundation_restore_edge_kind : uint8_t {
  kRestoreAdmissionMaterialize = 0,
  kRestoreInstanceEnterDerive,
  kRestoreInstanceReturnRebuild,
  kRestoreShaderReturnResume,
  kRestoreMultiInstanceReenter,
  kRestoreEdgeCount,
};

enum foundation_holder_kind : uint8_t {
  kHolderResident = 0,
  kHolderRequestOwner,
  kHolderOperationOwner,
  kHolderMemoryTransaction,
  kHolderCommitOwner,
  kHolderPublicationOwner,
  kHolderContinuationFrame,
  kHolderCount,
};

struct lane_event_v0 {
  private_frontier::owner_binding_v0 owner;
  uint64_t cycle;
  uint32_t operation_seq;
  uint32_t commit_epoch;
  uint32_t transport_id;
  uint16_t item_id;
  uint16_t item_count;
  uint8_t event;
  uint8_t detail_kind;
  uint8_t reserved_zero[2];
};

struct warp_event_v0 {
  uint64_t cycle;
  uint32_t owner_hw_sid;
  uint32_t warp_uid;
  uint32_t warp_id;
  uint32_t resident_warp_slot;
  uint32_t resident_generation;
  uint32_t completion_transaction_generation;
  uint32_t active_mask;
  uint32_t lane_mask;
  uint32_t cohort_seq;
  uint8_t event;
  uint8_t reserved_zero[3];
};

#if RTCORE_SEMANTIC_AUDIT
enum audit_mode_kind : uint8_t {
  kAuditOff = 0,
  kAuditCertificate,
  kAuditBoundary,
  kAuditDiagnostic,
};

bool compiled();
audit_mode_kind mode();
bool enabled();
bool emit_lane_event(const lane_event_v0 &record);
bool emit_warp_event(const warp_event_v0 &record);
bool ensure_target_ready_before_operation(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq);
bool ensure_target_consumed_before_retire(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq, uint64_t cycle);
bool observe_foundation_restore(foundation_restore_edge_kind edge,
                                uint64_t expected_fingerprint,
                                uint64_t actual_fingerprint);
bool observe_foundation_backpressure(bool rejected, bool stable,
                                     bool functional_result_matches);
bool observe_foundation_legal_reuse();
bool emit_foundation_closure();
const char *event_name(event_kind event);
#else
inline bool compiled() { return false; }
inline bool enabled() { return false; }
inline bool emit_lane_event(const lane_event_v0 &) { return true; }
inline bool emit_warp_event(const warp_event_v0 &) { return true; }
inline bool ensure_target_ready_before_operation(
    const private_frontier::owner_binding_v0 &, uint32_t) {
  return true;
}
inline bool ensure_target_consumed_before_retire(
    const private_frontier::owner_binding_v0 &, uint32_t, uint64_t) {
  return true;
}
inline bool observe_foundation_restore(foundation_restore_edge_kind,
                                       uint64_t, uint64_t) { return true; }
inline bool observe_foundation_backpressure(bool, bool, bool) { return true; }
inline bool observe_foundation_legal_reuse() { return true; }
inline bool emit_foundation_closure() { return true; }
inline const char *event_name(event_kind) { return "audit_disabled"; }
#endif

}  // namespace conservation
}  // namespace v05
}  // namespace rtcore

#endif
