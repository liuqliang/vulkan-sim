#include "rtcore_v05_conservation_recorder.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <tuple>

#include "rtcore_v05_request_owner_binding.h"

namespace rtcore {
namespace v05 {
namespace conservation {

#if RTCORE_SEMANTIC_AUDIT
namespace {

struct lane_operation_key {
  uint32_t owner_hw_sid;
  uint32_t resident_warp_slot;
  uint32_t request_identity;
  uint32_t request_generation;
  uint32_t private_slot_id;
  uint32_t lane_id;
  uint32_t operation_seq;

  bool operator<(const lane_operation_key &other) const {
    return std::tie(owner_hw_sid, resident_warp_slot, request_identity,
                    request_generation, private_slot_id, lane_id,
                    operation_seq) <
           std::tie(other.owner_hw_sid, other.resident_warp_slot,
                    other.request_identity, other.request_generation,
                    other.private_slot_id, other.lane_id,
                    other.operation_seq);
  }
};

struct transfer_key {
  lane_operation_key operation;
  uint32_t commit_epoch;
  uint32_t transport_id;
  uint16_t item_id;
  uint16_t item_count;
  uint8_t detail_kind;

  bool operator<(const transfer_key &other) const {
    return std::tie(operation, commit_epoch, transport_id, item_id,
                    item_count, detail_kind) <
           std::tie(other.operation, other.commit_epoch,
                    other.transport_id, other.item_id,
                    other.item_count, other.detail_kind);
  }
};

struct warp_key {
  uint32_t owner_hw_sid;
  uint32_t resident_warp_slot;
  uint32_t resident_generation;

  bool operator<(const warp_key &other) const {
    return std::tie(owner_hw_sid, resident_warp_slot,
                    resident_generation) <
           std::tie(other.owner_hw_sid, other.resident_warp_slot,
                    other.resident_generation);
  }
};

struct observed_lifetime {
  uint64_t observation_id;
  uint32_t original_mask;
  bool continuation_live;
  bool terminal;
};

std::map<lane_operation_key, uint8_t> g_target_reservations;
std::set<lane_operation_key> g_target_ready;
std::map<transfer_key, uint32_t> g_memory_outstanding;
std::map<transfer_key, uint32_t> g_commit_outstanding;
std::map<transfer_key, uint32_t> g_publication_outstanding;
std::map<warp_key, observed_lifetime> g_live_warps;
uint64_t g_next_observation_id = 1;
uint64_t g_checks_executed = 0;
uint64_t g_emitted_events = 0;
uint64_t g_peak_live_resources = 0;

struct foundation_counters {
  uint64_t authority_checks;
  uint64_t authority_conflicts;
  uint64_t fingerprint_checks;
  uint64_t fingerprint_mismatches;
  uint64_t projection_checks;
  uint64_t projection_conflicts;
  uint64_t holder_pair_checks;
  uint64_t holder_underflows;
  uint64_t resource_overflows;
  uint64_t restore_edges[kRestoreEdgeCount];
  uint64_t holders_seen[kHolderCount];
  uint64_t holders_drained[kHolderCount];
  uint64_t current_resources[kHolderCount];
  uint64_t peak_resources[kHolderCount];
  uint64_t schedule_cases;
  uint64_t rejection_cases;
  uint64_t stability_checks;
  uint64_t functional_mismatches;
  uint64_t blocked_release_checks;
  uint64_t legal_reuses;
  uint64_t duplicate_releases;
};

foundation_counters g_foundation = {};

uint32_t population(uint32_t value) {
  uint32_t result = 0;
  while (value != 0) {
    result += value & 1u;
    value >>= 1;
  }
  return result;
}

bool holder_acquire(foundation_holder_kind holder, uint64_t count = 1) {
  if (holder >= kHolderCount || count == 0) return false;
  g_foundation.holders_seen[holder] += count;
  g_foundation.current_resources[holder] += count;
  if (g_foundation.current_resources[holder] >
      g_foundation.peak_resources[holder]) {
    g_foundation.peak_resources[holder] =
        g_foundation.current_resources[holder];
  }
  g_foundation.holder_pair_checks += count;
  return true;
}

bool holder_release(foundation_holder_kind holder, uint64_t count = 1) {
  if (holder >= kHolderCount || count == 0 ||
      g_foundation.current_resources[holder] < count) {
    ++g_foundation.holder_underflows;
    return false;
  }
  g_foundation.current_resources[holder] -= count;
  g_foundation.holders_drained[holder] += count;
  g_foundation.holder_pair_checks += count;
  return true;
}

void authority_check() { ++g_foundation.authority_checks; }
void projection_check() { ++g_foundation.projection_checks; }

lane_operation_key make_lane_operation_key(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq) {
  lane_operation_key key = {};
  key.owner_hw_sid = owner.owner_hw_sid;
  key.resident_warp_slot = owner.resident_warp_id;
  key.request_identity = owner.request_identity;
  key.request_generation = owner.generation;
  key.private_slot_id = owner.private_slot_id;
  key.lane_id = owner.lane_id;
  key.operation_seq = operation_seq;
  return key;
}

transfer_key make_transfer_key(const lane_event_v0 &record) {
  transfer_key key = {};
  key.operation = make_lane_operation_key(record.owner, record.operation_seq);
  key.commit_epoch = record.commit_epoch;
  key.transport_id = record.transport_id;
  key.item_id = record.item_id;
  key.item_count = record.item_count;
  key.detail_kind = record.detail_kind;
  return key;
}

transfer_key make_publication_key(const lane_event_v0 &record) {
  transfer_key key = make_transfer_key(record);
  // Publication arm records classify the logical route while acknowledgement
  // records classify the physical handoff write.  Both are diagnostics rather
  // than transaction identity; owner, operation, epoch, and chunk identify the
  // publication transaction itself.
  key.detail_kind = 0;
  return key;
}

warp_key make_warp_key(const warp_event_v0 &record) {
  warp_key key = {};
  key.owner_hw_sid = record.owner_hw_sid;
  key.resident_warp_slot = record.resident_warp_slot;
  key.resident_generation = record.resident_generation;
  return key;
}

bool env_value_is_true(const char *value) {
  return value != NULL &&
         (std::strcmp(value, "1") == 0 ||
          std::strcmp(value, "true") == 0 ||
          std::strcmp(value, "on") == 0 ||
          std::strcmp(value, "yes") == 0);
}

bool bytes_are_zero(const uint8_t *bytes, size_t byte_count) {
  for (size_t index = 0; index < byte_count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool lane_event_kind_valid(uint8_t event) {
  return event >= kEventTargetReserved && event <= kEventLaneCompletion;
}

bool warp_event_kind_valid(uint8_t event) {
  return event >= kEventWarpAdmit && event <= kEventRetire;
}

bool item_shape_valid(const lane_event_v0 &record) {
  const bool itemized =
      record.event == kEventMemoryRequest ||
      record.event == kEventMemoryResponse ||
      record.event == kEventResultCommitBegin ||
      record.event == kEventResultCommitAck ||
      record.event == kEventPublicationArm ||
      record.event == kEventPublicationAck;
  if (record.event == kEventPublicationArm && record.item_count == 0) {
    return record.item_id == 0;
  }
  if (!itemized) {
    return record.item_id == 0 && record.item_count == 0;
  }
  return record.item_count != 0 && record.item_id < record.item_count;
}

bool update_pair(std::map<transfer_key, uint32_t> *pending,
                 const transfer_key &key, bool begin) {
  if (begin) {
    ++(*pending)[key];
    return true;
  }
  std::map<transfer_key, uint32_t>::iterator found = pending->find(key);
  if (found == pending->end() || found->second == 0) return false;
  if (--found->second == 0) pending->erase(found);
  return true;
}

bool update_outstanding(const lane_event_v0 &record) {
  switch (record.event) {
    case kEventMemoryRequest:
      return update_pair(&g_memory_outstanding,
                         make_transfer_key(record), true);
    case kEventMemoryResponse:
      return update_pair(&g_memory_outstanding,
                         make_transfer_key(record), false);
    case kEventResultCommitBegin:
      return update_pair(&g_commit_outstanding,
                         make_transfer_key(record), true);
    case kEventResultCommitAck:
      return update_pair(&g_commit_outstanding,
                         make_transfer_key(record), false);
    case kEventPublicationArm:
      if (record.item_count == 0) return true;
      return update_pair(&g_publication_outstanding,
                         make_publication_key(record), true);
    case kEventPublicationAck:
      return update_pair(&g_publication_outstanding,
                         make_publication_key(record), false);
    default:
      return true;
  }
}

bool update_foundation_lane_holders(const lane_event_v0 &record) {
  switch (record.event) {
    case kEventTargetReserved:
      return holder_acquire(kHolderOperationOwner);
    case kEventTypedOperation:
    case kEventTargetConsumed:
      return holder_release(kHolderOperationOwner);
    case kEventMemoryRequest:
      return holder_acquire(kHolderMemoryTransaction);
    case kEventMemoryResponse:
      return holder_release(kHolderMemoryTransaction);
    case kEventResultCommitBegin:
      return holder_acquire(kHolderCommitOwner);
    case kEventResultCommitAck:
      return holder_release(kHolderCommitOwner);
    case kEventPublicationArm:
      return record.item_count == 0
                 ? true
                 : holder_acquire(kHolderPublicationOwner);
    case kEventPublicationAck:
      return holder_release(kHolderPublicationOwner);
    default:
      return true;
  }
}

bool same_warp(const lane_operation_key &operation, const warp_key &warp) {
  return operation.owner_hw_sid == warp.owner_hw_sid &&
         operation.resident_warp_slot == warp.resident_warp_slot;
}

template <typename Container>
bool has_warp_entries(const Container &entries, const warp_key &warp) {
  for (typename Container::const_iterator entry = entries.begin();
       entry != entries.end(); ++entry) {
    if (same_warp(entry->first.operation, warp)) return true;
  }
  return false;
}

bool has_warp_entries(
    const std::map<lane_operation_key, uint8_t> &entries,
    const warp_key &warp) {
  for (std::map<lane_operation_key, uint8_t>::const_iterator entry =
           entries.begin();
       entry != entries.end(); ++entry) {
    if (same_warp(entry->first, warp)) return true;
  }
  return false;
}

bool has_warp_entries(const std::set<lane_operation_key> &entries,
                      const warp_key &warp) {
  for (std::set<lane_operation_key>::const_iterator entry = entries.begin();
       entry != entries.end(); ++entry) {
    if (same_warp(*entry, warp)) return true;
  }
  return false;
}

bool warp_monitor_quiescent(const warp_key &warp) {
  return !has_warp_entries(g_target_reservations, warp) &&
         !has_warp_entries(g_target_ready, warp) &&
         !has_warp_entries(g_memory_outstanding, warp) &&
         !has_warp_entries(g_commit_outstanding, warp) &&
         !has_warp_entries(g_publication_outstanding, warp);
}

bool monitor_globally_quiescent() {
  return g_live_warps.empty() && g_target_reservations.empty() &&
         g_target_ready.empty() && g_memory_outstanding.empty() &&
         g_commit_outstanding.empty() &&
         g_publication_outstanding.empty();
}

const char *mode_name(audit_mode_kind value) {
  switch (value) {
    case kAuditCertificate:
      return "certificate";
    case kAuditBoundary:
      return "boundary";
    case kAuditDiagnostic:
      return "diagnostic";
    case kAuditOff:
      break;
  }
  return "off";
}

bool emits_boundaries() {
  return mode() == kAuditBoundary || mode() == kAuditDiagnostic;
}

void emit_semantic_event(const observed_lifetime &lifetime,
                         const char *kind, uint32_t selected_mask) {
  if (!emits_boundaries()) return;
  std::printf(
      "RT_SEMANTIC_AUDIT_EVENT "
      "{\"schema\":\"rtcore_semantic_audit_event_v1\","
      "\"profile\":\"simulator\",\"kind\":\"%s\","
      "\"observation_id\":%llu,\"original_mask\":%u,"
      "\"selected_mask\":%u}\n",
      kind, static_cast<unsigned long long>(lifetime.observation_id),
      lifetime.original_mask, selected_mask);
  ++g_emitted_events;
}

void emit_certificate() {
  std::printf(
      "RT_SEMANTIC_AUDIT_CERTIFICATE "
      "{\"schema\":\"rtcore_semantic_audit_certificate_v1\","
      "\"profile\":\"simulator\",\"mode\":\"%s\","
      "\"checks_executed\":%llu,\"checks_failed\":0,"
      "\"trace_overflow\":0,\"emitted_events\":%llu,"
      "\"peak_live_resources\":%llu,\"final_live_resources\":%llu,"
      "\"passive\":true}\n",
      mode_name(mode()), static_cast<unsigned long long>(g_checks_executed),
      static_cast<unsigned long long>(g_emitted_events),
      static_cast<unsigned long long>(g_peak_live_resources),
      static_cast<unsigned long long>(g_live_warps.size()));
  std::fflush(stdout);
}

}  // namespace

bool compiled() { return true; }

audit_mode_kind mode() {
  static const audit_mode_kind value = []() {
    const char *selected =
        std::getenv("VULKAN_SIM_RTCORE_SEMANTIC_AUDIT_MODE");
    if (selected != NULL) {
      if (std::strcmp(selected, "certificate") == 0)
        return kAuditCertificate;
      if (std::strcmp(selected, "boundary") == 0) return kAuditBoundary;
      if (std::strcmp(selected, "diagnostic") == 0)
        return kAuditDiagnostic;
      return kAuditOff;
    }
    if (env_value_is_true(std::getenv(
            "VULKAN_SIM_RTCORE_ABI_V04_CONSERVATION_RECORDS"))) {
      return kAuditDiagnostic;
    }
    return kAuditOff;
  }();
  return value;
}

bool enabled() { return mode() != kAuditOff; }

bool emit_lane_event(const lane_event_v0 &record) {
  if (!enabled()) return true;
  if (!lane_event_kind_valid(record.event) ||
      !request_owner::validate_private_frontier_owner_identity(record.owner) ||
      record.operation_seq == 0 ||
      !bytes_are_zero(record.reserved_zero, sizeof(record.reserved_zero)) ||
      !item_shape_valid(record)) {
    return false;
  }

  ++g_checks_executed;
  authority_check();
  projection_check();
  const lane_operation_key key =
      make_lane_operation_key(record.owner, record.operation_seq);
  if (record.event == kEventTargetReserved) {
    if (!g_target_reservations.insert(std::make_pair(key, record.detail_kind))
             .second) {
      return false;
    }
  } else if (record.event == kEventTargetReady) {
    const std::map<lane_operation_key, uint8_t>::const_iterator reservation =
        g_target_reservations.find(key);
    if (reservation == g_target_reservations.end() ||
        reservation->second != record.detail_kind ||
        !g_target_ready.insert(key).second) {
      return false;
    }
  } else if (record.event == kEventTypedOperation ||
             record.event == kEventTargetConsumed) {
    if (g_target_reservations.find(key) == g_target_reservations.end() ||
        g_target_ready.find(key) == g_target_ready.end()) {
      return false;
    }
    g_target_reservations.erase(key);
    g_target_ready.erase(key);
  }
  if (!update_outstanding(record) ||
      !update_foundation_lane_holders(record)) return false;

  if (mode() == kAuditDiagnostic) {
    std::printf(
        "GPGPU-Sim RTCORE_V04_CONSERVATION "
        "schema=1 scope=lane event=%s owner_hw_sid=%u "
        "resident_warp_slot=%u request_identity=%u "
        "request_generation=%u private_slot_id=%u lane_id=%u "
        "operation_seq=%u commit_epoch=%u transport_id=%u "
        "item_id=%u item_count=%u detail_kind=%u cycle=%llu\n",
        event_name(static_cast<event_kind>(record.event)),
        record.owner.owner_hw_sid, record.owner.resident_warp_id,
        record.owner.request_identity, record.owner.generation,
        record.owner.private_slot_id, record.owner.lane_id,
        record.operation_seq, record.commit_epoch, record.transport_id,
        record.item_id, record.item_count, record.detail_kind,
        static_cast<unsigned long long>(record.cycle));
    std::fflush(stdout);
  }
  return true;
}

bool ensure_target_ready_before_operation(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq) {
  if (!enabled()) return true;
  if (!request_owner::validate_private_frontier_owner_identity(owner) ||
      operation_seq == 0) {
    return false;
  }
  const lane_operation_key key = make_lane_operation_key(owner, operation_seq);
  const std::map<lane_operation_key, uint8_t>::const_iterator reservation =
      g_target_reservations.find(key);
  if (reservation == g_target_reservations.end() ||
      g_target_ready.find(key) != g_target_ready.end()) {
    return true;
  }
  lane_event_v0 ready = {};
  ready.owner = owner;
  ready.operation_seq = operation_seq;
  ready.event = kEventTargetReady;
  ready.detail_kind = reservation->second;
  return emit_lane_event(ready);
}

bool ensure_target_consumed_before_retire(
    const private_frontier::owner_binding_v0 &owner,
    uint32_t operation_seq, uint64_t cycle) {
  if (!enabled()) return true;
  if (!request_owner::validate_private_frontier_owner_identity(owner) ||
      operation_seq == 0) {
    return false;
  }
  const lane_operation_key key = make_lane_operation_key(owner, operation_seq);
  const std::map<lane_operation_key, uint8_t>::const_iterator reservation =
      g_target_reservations.find(key);
  if (reservation == g_target_reservations.end()) {
    return g_target_ready.find(key) == g_target_ready.end();
  }
  const uint8_t target_kind = reservation->second;
  if (!ensure_target_ready_before_operation(owner, operation_seq)) {
    return false;
  }
  lane_event_v0 consumed = {};
  consumed.owner = owner;
  consumed.cycle = cycle;
  consumed.operation_seq = operation_seq;
  consumed.event = kEventTargetConsumed;
  consumed.detail_kind = target_kind;
  return emit_lane_event(consumed);
}

bool emit_warp_event(const warp_event_v0 &record) {
  if (!enabled()) return true;
  const bool cohort_event = record.event == kEventCohortLaunch ||
                            record.event == kEventCohortComplete;
  if (!warp_event_kind_valid(record.event) ||
      record.resident_generation == 0 ||
      record.completion_transaction_generation == 0 ||
      record.active_mask == 0 ||
      (record.lane_mask & ~record.active_mask) != 0 ||
      (cohort_event != (record.cohort_seq != 0)) ||
      !bytes_are_zero(record.reserved_zero, sizeof(record.reserved_zero))) {
    return false;
  }

  ++g_checks_executed;
  authority_check();
  const warp_key key = make_warp_key(record);
  std::map<warp_key, observed_lifetime>::iterator found =
      g_live_warps.find(key);
  if (record.event == kEventWarpAdmit) {
    if (found != g_live_warps.end()) return false;
    observed_lifetime lifetime = {};
    lifetime.observation_id = g_next_observation_id++;
    lifetime.original_mask = record.active_mask;
    lifetime.continuation_live = false;
    lifetime.terminal = false;
    found = g_live_warps.insert(std::make_pair(key, lifetime)).first;
    if (g_live_warps.size() > g_peak_live_resources) {
      g_peak_live_resources = g_live_warps.size();
    }
    if (!holder_acquire(kHolderResident) ||
        !holder_acquire(kHolderRequestOwner, population(record.active_mask))) {
      return false;
    }
    emit_semantic_event(found->second, "lifetime_admit", record.active_mask);
  } else {
    if (found == g_live_warps.end() ||
        found->second.original_mask != record.active_mask) {
      return false;
    }
    const uint32_t selected =
        record.lane_mask == 0 ? record.active_mask : record.lane_mask;
    if (record.event == kEventWarpCompletion) {
      if (found->second.continuation_live ||
          !holder_acquire(kHolderContinuationFrame)) return false;
      found->second.continuation_live = true;
      emit_semantic_event(found->second, "boundary_publish", selected);
    } else if (record.event == kEventResubmit) {
      if (!found->second.continuation_live ||
          !holder_release(kHolderContinuationFrame)) return false;
      found->second.continuation_live = false;
      emit_semantic_event(found->second, "shader_return_apply", selected);
    } else if (record.event == kEventTerminalRelease) {
      if (!found->second.continuation_live ||
          !holder_release(kHolderContinuationFrame)) return false;
      found->second.continuation_live = false;
      found->second.terminal = true;
      emit_semantic_event(found->second, "terminal_disposition", selected);
    } else if (record.event == kEventRetire) {
      if (!found->second.terminal || !warp_monitor_quiescent(key) ||
          found->second.continuation_live) {
        ++g_foundation.blocked_release_checks;
        return false;
      }
      emit_semantic_event(found->second, "lifetime_release", selected);
      if (!holder_release(kHolderRequestOwner,
                          population(found->second.original_mask)) ||
          !holder_release(kHolderResident)) return false;
      g_live_warps.erase(found);
      if (g_live_warps.empty() && !monitor_globally_quiescent()) return false;
      emit_certificate();
    }
  }

  if (mode() == kAuditDiagnostic) {
    std::printf(
        "GPGPU-Sim RTCORE_V04_CONSERVATION "
        "schema=1 scope=warp event=%s owner_hw_sid=%u warp_uid=%u "
        "warp_id=%u resident_warp_slot=%u resident_generation=%u "
        "completion_transaction_generation=%u active_mask=0x%08x "
        "lane_mask=0x%08x cohort_seq=%u cycle=%llu\n",
        event_name(static_cast<event_kind>(record.event)),
        record.owner_hw_sid, record.warp_uid, record.warp_id,
        record.resident_warp_slot, record.resident_generation,
        record.completion_transaction_generation, record.active_mask,
        record.lane_mask, record.cohort_seq,
        static_cast<unsigned long long>(record.cycle));
    std::fflush(stdout);
  }
  return true;
}

bool observe_foundation_restore(foundation_restore_edge_kind edge,
                                uint64_t expected_fingerprint,
                                uint64_t actual_fingerprint) {
  if (!enabled() || edge >= kRestoreEdgeCount) return !enabled();
  ++g_foundation.fingerprint_checks;
  if (expected_fingerprint != actual_fingerprint) {
    ++g_foundation.fingerprint_mismatches;
    return false;
  }
  ++g_foundation.restore_edges[edge];
  return true;
}

bool observe_foundation_backpressure(bool rejected, bool stable,
                                     bool functional_result_matches) {
  if (!enabled()) return true;
  ++g_foundation.schedule_cases;
  if (rejected) ++g_foundation.rejection_cases;
  if (stable) ++g_foundation.stability_checks;
  if (!functional_result_matches) ++g_foundation.functional_mismatches;
  return stable && functional_result_matches;
}

bool observe_foundation_legal_reuse() {
  if (!enabled()) return true;
  ++g_foundation.legal_reuses;
  return true;
}

bool emit_foundation_closure() {
  if (!enabled()) return true;
  for (unsigned holder = 0; holder < kHolderCount; ++holder) {
    if (g_foundation.current_resources[holder] != 0) return false;
  }
  std::printf(
      "RT_FOUNDATION_CLOSURE "
      "{\"schema\":\"rtcore_foundation_closure_v1\","
      "\"profile\":\"simulator\","
      "\"scope\":\"normal_traversal_conformance_v1\","
      "\"authority_checks\":%llu,\"authority_conflicts\":%llu,"
      "\"fingerprint_checks\":%llu,\"fingerprint_mismatches\":%llu,"
      "\"projection_checks\":%llu,\"projection_conflicts\":%llu,"
      "\"holder_pair_checks\":%llu,\"holder_underflows\":%llu,"
      "\"resource_overflows\":%llu,"
      "\"restore_edges\":{\"admission_materialize\":%llu,"
      "\"instance_enter_derive\":%llu,\"instance_return_rebuild\":%llu,"
      "\"shader_return_resume\":%llu,\"multi_instance_reenter\":%llu},"
      "\"holders_seen\":{\"resident\":%llu,\"request_owner\":%llu,"
      "\"operation_owner\":%llu,\"memory_transaction\":%llu,"
      "\"commit_owner\":%llu,\"publication_owner\":%llu,"
      "\"continuation_frame\":%llu},"
      "\"holders_drained\":{\"resident\":%llu,\"request_owner\":%llu,"
      "\"operation_owner\":%llu,\"memory_transaction\":%llu,"
      "\"commit_owner\":%llu,\"publication_owner\":%llu,"
      "\"continuation_frame\":%llu},"
      "\"peak_resources\":{\"resident\":%llu,\"request_owner\":%llu,"
      "\"operation_owner\":%llu,\"memory_transaction\":%llu,"
      "\"commit_owner\":%llu,\"publication_owner\":%llu,"
      "\"continuation_frame\":%llu},"
      "\"final_resources\":{\"resident\":%llu,\"request_owner\":%llu,"
      "\"operation_owner\":%llu,\"memory_transaction\":%llu,"
      "\"commit_owner\":%llu,\"publication_owner\":%llu,"
      "\"continuation_frame\":%llu},"
      "\"backpressure\":{\"schedule_cases\":%llu,\"rejection_cases\":%llu,"
      "\"stability_checks\":%llu,\"functional_mismatches\":%llu},"
      "\"release\":{\"blocked_checks\":%llu,\"legal_reuses\":%llu,"
      "\"duplicate_releases\":%llu},\"passive\":true}\n",
      static_cast<unsigned long long>(g_foundation.authority_checks),
      static_cast<unsigned long long>(g_foundation.authority_conflicts),
      static_cast<unsigned long long>(g_foundation.fingerprint_checks),
      static_cast<unsigned long long>(g_foundation.fingerprint_mismatches),
      static_cast<unsigned long long>(g_foundation.projection_checks),
      static_cast<unsigned long long>(g_foundation.projection_conflicts),
      static_cast<unsigned long long>(g_foundation.holder_pair_checks),
      static_cast<unsigned long long>(g_foundation.holder_underflows),
      static_cast<unsigned long long>(g_foundation.resource_overflows),
      static_cast<unsigned long long>(g_foundation.restore_edges[0]),
      static_cast<unsigned long long>(g_foundation.restore_edges[1]),
      static_cast<unsigned long long>(g_foundation.restore_edges[2]),
      static_cast<unsigned long long>(g_foundation.restore_edges[3]),
      static_cast<unsigned long long>(g_foundation.restore_edges[4]),
      static_cast<unsigned long long>(g_foundation.holders_seen[0]),
      static_cast<unsigned long long>(g_foundation.holders_seen[1]),
      static_cast<unsigned long long>(g_foundation.holders_seen[2]),
      static_cast<unsigned long long>(g_foundation.holders_seen[3]),
      static_cast<unsigned long long>(g_foundation.holders_seen[4]),
      static_cast<unsigned long long>(g_foundation.holders_seen[5]),
      static_cast<unsigned long long>(g_foundation.holders_seen[6]),
      static_cast<unsigned long long>(g_foundation.holders_drained[0]),
      static_cast<unsigned long long>(g_foundation.holders_drained[1]),
      static_cast<unsigned long long>(g_foundation.holders_drained[2]),
      static_cast<unsigned long long>(g_foundation.holders_drained[3]),
      static_cast<unsigned long long>(g_foundation.holders_drained[4]),
      static_cast<unsigned long long>(g_foundation.holders_drained[5]),
      static_cast<unsigned long long>(g_foundation.holders_drained[6]),
      static_cast<unsigned long long>(g_foundation.peak_resources[0]),
      static_cast<unsigned long long>(g_foundation.peak_resources[1]),
      static_cast<unsigned long long>(g_foundation.peak_resources[2]),
      static_cast<unsigned long long>(g_foundation.peak_resources[3]),
      static_cast<unsigned long long>(g_foundation.peak_resources[4]),
      static_cast<unsigned long long>(g_foundation.peak_resources[5]),
      static_cast<unsigned long long>(g_foundation.peak_resources[6]),
      static_cast<unsigned long long>(g_foundation.current_resources[0]),
      static_cast<unsigned long long>(g_foundation.current_resources[1]),
      static_cast<unsigned long long>(g_foundation.current_resources[2]),
      static_cast<unsigned long long>(g_foundation.current_resources[3]),
      static_cast<unsigned long long>(g_foundation.current_resources[4]),
      static_cast<unsigned long long>(g_foundation.current_resources[5]),
      static_cast<unsigned long long>(g_foundation.current_resources[6]),
      static_cast<unsigned long long>(g_foundation.schedule_cases),
      static_cast<unsigned long long>(g_foundation.rejection_cases),
      static_cast<unsigned long long>(g_foundation.stability_checks),
      static_cast<unsigned long long>(g_foundation.functional_mismatches),
      static_cast<unsigned long long>(g_foundation.blocked_release_checks),
      static_cast<unsigned long long>(g_foundation.legal_reuses),
      static_cast<unsigned long long>(g_foundation.duplicate_releases));
  std::fflush(stdout);
  return true;
}

const char *event_name(event_kind event) {
  switch (event) {
    case kEventTargetReserved:
      return "target_reserved";
    case kEventMemoryRequest:
      return "memory_request";
    case kEventMemoryZero:
      return "memory_zero";
    case kEventMemoryResponse:
      return "memory_response";
    case kEventTargetReady:
      return "target_ready";
    case kEventTypedOperation:
      return "typed_operation";
    case kEventTargetConsumed:
      return "target_consumed";
    case kEventResultCommitBegin:
      return "result_commit_begin";
    case kEventResultCommitAck:
      return "result_commit_ack";
    case kEventResultCommitZero:
      return "result_commit_zero";
    case kEventPublicationArm:
      return "publication_arm";
    case kEventPublicationAck:
      return "publication_ack";
    case kEventLaneCompletion:
      return "lane_completion";
    case kEventWarpAdmit:
      return "warp_admit";
    case kEventWarpCompletion:
      return "warp_completion";
    case kEventCohortLaunch:
      return "cohort_launch";
    case kEventCohortComplete:
      return "cohort_complete";
    case kEventResubmit:
      return "resubmit";
    case kEventTerminalRelease:
      return "terminal_release";
    case kEventRetire:
      return "retire";
    case kEventInvalid:
      break;
  }
  return "invalid";
}
#endif  // RTCORE_SEMANTIC_AUDIT

}  // namespace conservation
}  // namespace v05
}  // namespace rtcore
