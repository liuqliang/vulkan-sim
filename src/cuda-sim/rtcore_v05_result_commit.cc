#include "rtcore_v05_result_commit.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <algorithm>

namespace rtcore {
namespace v05 {
namespace result_commit {
namespace {

bool bytes_are_zero(const uint8_t *bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) return false;
  }
  return true;
}

bool owner_valid(const request_control::owner_key_v1 &owner) {
  return owner.request_identity != 0 && owner.request_generation != 0 &&
         owner.request_control_index < request_control::kEntryCount &&
         owner.resident_warp_slot < 32 && owner.lane_id < 32;
}

bool owners_equal(const request_control::owner_key_v1 &left,
                  const request_control::owner_key_v1 &right) {
  return owner_valid(left) && owner_valid(right) &&
         left.owner_hw_sid == right.owner_hw_sid &&
         left.request_identity == right.request_identity &&
         left.request_generation == right.request_generation &&
         left.request_control_index == right.request_control_index &&
         left.resident_warp_slot == right.resident_warp_slot &&
         left.lane_id == right.lane_id;
}

bool identity_valid(const commit_identity_v1 &identity) {
  return owner_valid(identity.owner) && identity.producer_operation_seq != 0 &&
         identity.commit_epoch != 0;
}

uint32_t required_mask(const transition::transition_offer_v1 &offer) {
  uint32_t mask = 0;
  for (uint8_t index = 0; index < offer.private_write_count; ++index) {
    mask |= ack_bit(transition::kWritePrivate, index);
  }
  for (uint8_t index = 0; index < offer.context_write_count; ++index) {
    mask |= ack_bit(transition::kWriteContext, index);
  }
  for (uint8_t index = 0; index < offer.pds_write_count; ++index) {
    mask |= ack_bit(transition::kWritePds, index);
  }
  return mask;
}

bool offer_valid(const transition::transition_offer_v1 &offer) {
  if (offer.valid != 1 || !owner_valid(offer.owner) ||
      offer.producer_operation_seq == 0 ||
      offer.route < transition::kRouteSimple ||
      offer.route > transition::kRouteDedicatedResume ||
      offer.exposure < transition::kExposureReady ||
      offer.exposure > transition::kExposureTerminalMiss ||
      offer.private_write_count > kPrivateAckLimit ||
      offer.context_write_count > kContextAckLimit ||
      offer.pds_write_count > kPdsAckLimit ||
      offer.no_second_private_read != 1 ||
      offer.complex_stack_operation_count > 1 ||
      offer.next_target_valid > 1 ||
      offer.retained_reference_valid > 1 ||
      offer.next_target_from_frontier > 1 ||
      !bytes_are_zero(offer.reserved_zero, sizeof(offer.reserved_zero)) ||
      offer.next_control.request_identity != offer.owner.request_identity ||
      offer.next_control.request_generation !=
          offer.owner.request_generation ||
      offer.next_control.producer_operation_seq !=
          offer.producer_operation_seq ||
      offer.next_control.lifecycle_state !=
          private_state::kLifecycleOperandWait ||
      private_state::validate_request_control(offer.next_control) !=
          private_state::kStatusOk) {
    return false;
  }
  if (offer.retained_reference_valid &&
      (!offer.next_control.stack_count ||
       !short_stack::validate_entry(offer.next_target_entry) ||
       !(offer.exposure == transition::kExposurePaused ||
         (offer.exposure == transition::kExposureReady &&
          offer.next_target_class == private_state::kSlotClassFrontierControl))))
    return false;
  uint8_t domains = 0;
  if (offer.private_write_count != 0) domains |= transition::kWritePrivate;
  if (offer.context_write_count != 0) domains |= transition::kWriteContext;
  if (offer.pds_write_count != 0) domains |= transition::kWritePds;
  if (domains != offer.required_domain_mask) return false;
  if (offer.next_target_valid != 0) {
    return offer.exposure == transition::kExposureReady &&
           offer.next_target_class >= private_state::kSlotClassNode &&
           offer.next_target_class <=
               private_state::kSlotClassFrontierControl &&
           offer.next_control.current_target_valid == 1 &&
           offer.next_control.selected_slot_class ==
               offer.next_target_class;
  }
  return offer.next_target_class == private_state::kSlotClassInvalid &&
         offer.next_control.current_target_valid == 0;
}

entry_state_v1 *find_entry(engine_state_v1 *state, unsigned row) {
  for (auto &slot : state->slots)
    if (slot.live && slot.owner.request_control_index == row) return &slot;
  return nullptr;
}

void finish_entry(engine_state_v1 *state, entry_state_v1 *entry) {
  transition::transition_offer_v1 &offer = entry->offer;
  completion_receipt_v1 completion = {};
  completion.valid = 1;
  completion.route = offer.route;
  completion.exposure = offer.exposure;
  completion.next_target_valid = offer.next_target_valid;
  completion.retained_reference_valid = offer.retained_reference_valid;
  completion.next_target_class = offer.next_target_class;
  completion.acknowledged_mask = entry->acknowledged_ack_mask;
  completion.identity = entry->identity;
  completion.committed_control = offer.next_control;
  completion.committed_control.commit_epoch = entry->identity.commit_epoch;
  switch (offer.exposure) {
    case transition::kExposureReady:
      completion.committed_control.lifecycle_state =
          private_state::kLifecycleReady;
      break;
    case transition::kExposurePaused:
      completion.committed_control.lifecycle_state =
          private_state::kLifecyclePaused;
      break;
    case transition::kExposureTerminalHit:
    case transition::kExposureTerminalMiss:
      completion.committed_control.lifecycle_state =
          private_state::kLifecycleTerminal;
      break;
    default:
      break;
  }
  completion.next_target_entry = offer.next_target_entry;
  entry->completion = completion;
  entry->completion_ready = 1;
  entry->pending = 0;
  entry->last_completed_identity = entry->identity;
  entry->last_completed_capture_cycle = entry->last_capture_cycle;
  entry->last_completed_valid = 1;
  auto &binding=state->bindings[entry->owner.request_control_index];
  binding.last_completed_valid=1;
  binding.last_completed_identity=entry->identity;
  binding.last_completed_capture_cycle=entry->last_capture_cycle;
  --state->pending_count;
  ++state->completion_ready_count;
}

}  // namespace

uint32_t ack_bit(uint8_t domain, uint8_t write_ordinal) {
  if (domain == transition::kWritePrivate &&
      write_ordinal < kPrivateAckLimit) {
    return uint32_t{1} << write_ordinal;
  }
  if (domain == transition::kWriteContext &&
      write_ordinal < kContextAckLimit) {
    return uint32_t{1} << (12 + write_ordinal);
  }
  if (domain == transition::kWritePds &&
      write_ordinal < kPdsAckLimit) {
    return uint32_t{1} << (20 + write_ordinal);
  }
  return 0;
}

bool identities_equal(const commit_identity_v1 &left,
                      const commit_identity_v1 &right) {
  return identity_valid(left) && identity_valid(right) &&
         owners_equal(left.owner, right.owner) &&
         left.producer_operation_seq == right.producer_operation_seq &&
         left.commit_epoch == right.commit_epoch;
}

const entry_state_v1 &entry_for_request(const engine_state_v1 &state, unsigned row) {
  for (const auto &slot : state.slots)
    if (slot.live && slot.owner.request_control_index == row) return slot;
  static const entry_state_v1 empty{};
  return empty;
}

void initialize(engine_state_v1 *state, unsigned capacity) {
  if (!state) return;
  if (!capacity || capacity>request_control::kEntryCount)
    throw std::invalid_argument("RC pool capacity");
  *state=engine_state_v1{};
  state->slots.resize(capacity);
  state->reusable_cycle.resize(capacity);
  state->initialized=1;
}

void begin_admission(engine_state_v1 *state, uint64_t cycle,
                     const admission_offer_v1 (&offers)[kAdmissionSources]) {
  if (!state || !state->initialized ||
      (state->admission.active && state->admission.cycle>=cycle))
    throw std::logic_error("RC admission cycle must advance");
  auto &view=state->admission;
  view={};view.active=true;view.cycle=cycle;view.base_cursor=state->admission_rr;
  view.warp_write_source=-1;
  bool seen[256]{};
  for(unsigned src=0;src<kAdmissionSources;++src) {
    view.offers[src]=offers[src];view.slot[src]=-1;
    if(!offers[src].valid)continue;
    if(seen[offers[src].row])throw std::logic_error("duplicate RC physical offer row");
    seen[offers[src].row]=true;
    if(entry_for_request(*state,offers[src].row).live)view.offers[src].valid=false;
  }
  unsigned next=0;
  for(unsigned distance=0;distance<kAdmissionSources;++distance) {
    const unsigned src=(view.base_cursor+distance)%kAdmissionSources;
    if(!view.offers[src].valid)continue;
    while(next<state->slots.size() && (state->slots[next].live || state->reusable_cycle[next]>cycle))++next;
    if(next<state->slots.size())view.slot[src]=next++;
  }
  // The Warp port arbitrates among the actual pool grants. Its cursor is
  // independent of RC admission and of the order in which callbacks run.
  for(unsigned d=0;d<kAdmissionSources;++d) {
    const unsigned src=(state->warp_write_rr+d)%kAdmissionSources;
    if(view.slot[src]>=0 && view.offers[src].returns_to_warp) {
      view.warp_write_source=static_cast<int>(src);
      break;
    }
  }
}

status_kind bind(engine_state_v1 *state, const request_control::owner_key_v1 &owner) {
  if (!state || state->initialized!=1 || !owner_valid(owner)) return kStatusInvalidArgument;
  auto &binding=state->bindings[owner.request_control_index];
  if (binding.live) return kStatusEntryAlreadyLive;
  binding={};binding.live=1;binding.owner=owner;binding.next_commit_epoch=1;
  ++state->live_count;
  return kStatusOk;
}

status_kind try_accept(engine_state_v1 *state,
                       const transition::transition_offer_v1 &offer,
                       const resource_availability_v1 &resources,
                       accept_receipt_v1 *receipt, uint64_t cycle) {
  if (state == NULL || state->initialized != 1 || receipt == NULL ||
      (resources.capture_domain_mask & ~uint8_t{7}) != 0 ||
      !bytes_are_zero(resources.reserved_zero,
                      sizeof(resources.reserved_zero))) {
    return kStatusInvalidArgument;
  }
  *receipt = accept_receipt_v1();
  if (!offer_valid(offer)) return kStatusInvalidOffer;
  auto &binding=state->bindings[offer.owner.request_control_index];
  if (!binding.live) return kStatusEntryNotLive;
  if (!owners_equal(binding.owner,offer.owner)) return kStatusOwnerMismatch;
  auto *existing=find_entry(state,offer.owner.request_control_index);
  if (existing && existing->pending) return kStatusCommitInFlight;
  if (existing) return kStatusCompletionNotConsumed;
  if (resources.private_write_slots < offer.private_write_count ||
      resources.context_write_slots < offer.context_write_count ||
      resources.pds_write_slots < offer.pds_write_count) {
    return kStatusCommitBackpressure;
  }
  if (binding.next_commit_epoch == 0 ||
      binding.next_commit_epoch == std::numeric_limits<uint32_t>::max()) {
    return kStatusCommitEpochExhausted;
  }

  unsigned position=state->slots.size();
  unsigned source=kAdmissionSources;
  if(state->admission.active) {
    const auto &view=state->admission;
    if(view.cycle!=cycle)throw std::logic_error("RC admission missing current cycle");
    for(unsigned src=0;src<kAdmissionSources;++src)
      if(view.offers[src].valid && view.offers[src].row==offer.owner.request_control_index) {source=src;break;}
    if(source==kAdmissionSources)throw std::logic_error("RC callback absent from physical offers");
    if(view.slot[source]>=0) {
      if(view.offers[source].returns_to_warp && view.warp_write_source!=static_cast<int>(source))
        return kStatusCommitBackpressure;
      position=view.slot[source];
    }
  } else {
    for (unsigned i=0;i<state->slots.size();++i)
      if (!state->slots[i].live && state->reusable_cycle[i]<=cycle) {position=i;break;}
  }
  if (position==state->slots.size()) {++state->pool_full_stalls;return kStatusCommitBackpressure;}
  if(state->slots[position].live || state->reusable_cycle[position]>cycle)
    throw std::logic_error("RC assigned slot unavailable");
  if(source<kAdmissionSources) {
    auto &view=state->admission;view.accepted|=uint32_t{1}<<source;
    if(view.offers[source].returns_to_warp)
      state->warp_write_rr=(source+1)%kAdmissionSources;
    // Derive next cursor from all successes, independent of callback order.
    for(unsigned d=0;d<kAdmissionSources;++d) {
      const unsigned src=(view.base_cursor+d)%kAdmissionSources;
      if(view.accepted&(uint32_t{1}<<src))state->admission_rr=(src+1)%kAdmissionSources;
    }
  }
  auto &entry=state->slots[position];entry={};entry.live=1;entry.owner=offer.owner;
  entry.last_completed_valid=binding.last_completed_valid;
  entry.last_completed_identity=binding.last_completed_identity;
  entry.last_completed_capture_cycle=binding.last_completed_capture_cycle;
  entry.pending = 1;
  entry.identity.owner = offer.owner;
  entry.identity.producer_operation_seq = offer.producer_operation_seq;
  entry.identity.commit_epoch = binding.next_commit_epoch++;
  entry.offer = offer;
  entry.offer.next_control.lifecycle_state =
      private_state::kLifecycleCommitWait;
  entry.offer.next_control.commit_epoch = entry.identity.commit_epoch;
  entry.required_ack_mask = required_mask(offer);
  entry.acknowledged_ack_mask = 0;
  entry.capture_required_mask = 0;
  entry.captured_write_mask = 0;
  entry.elided_write_mask = 0;
  entry.last_capture_cycle = 0;
  for (uint8_t domain = 1; domain <= transition::kWritePds; domain <<= 1) {
    if (!(resources.capture_domain_mask & domain)) continue;
    for (uint8_t ordinal = 0; ordinal < kPrivateAckLimit; ++ordinal)
      entry.capture_required_mask |=
          ack_bit(domain, ordinal) & entry.required_ack_mask;
  }
  ++state->accepted_commits;
  state->required_captures += __builtin_popcount(entry.capture_required_mask);
  ++state->pending_count;
  state->peak_occupied=std::max<uint16_t>(state->peak_occupied,state->pending_count+state->completion_ready_count);

  accept_receipt_v1 prepared = {};
  prepared.valid = 1;
  prepared.required_domain_mask = offer.required_domain_mask;
  prepared.private_write_count = offer.private_write_count;
  prepared.context_write_count = offer.context_write_count;
  prepared.pds_write_count = offer.pds_write_count;
  prepared.required_ack_mask = entry.required_ack_mask;
  prepared.identity = entry.identity;
  if (entry.required_ack_mask == 0) {
    finish_entry(state, &entry);
    prepared.completion_ready = 1;
    ++state->completed_commits;
  }
  *receipt = prepared;
  return kStatusOk;
}

bool partial_payload(const entry_state_v1 &entry) {
  return entry.pending && entry.captured_write_mask != 0 &&
      (entry.capture_required_mask & ~entry.captured_write_mask) != 0;
}

status_kind capture_write(engine_state_v1 *state, const ack_v1 &capture,
                          uint64_t cycle) {
  if (!state || !state->initialized || !identity_valid(capture.identity) ||
      !bytes_are_zero(capture.reserved_zero, sizeof(capture.reserved_zero)))
    return kStatusInvalidArgument;
  const auto &binding=state->bindings[capture.identity.owner.request_control_index];
  if (!binding.live) return kStatusEntryNotLive;
  auto *slot=find_entry(state,capture.identity.owner.request_control_index);
  if (!slot) return kStatusAckIdentityMismatch;
  auto &entry=*slot;
  if (!entry.pending || !identities_equal(entry.identity, capture.identity))
    return kStatusAckIdentityMismatch;
  const uint32_t bit = ack_bit(capture.domain, capture.write_ordinal);
  if (!bit || !(entry.capture_required_mask & bit)) return kStatusAckNotRequired;
  if (entry.captured_write_mask & bit) return kStatusDuplicateCapture;
  entry.captured_write_mask |= bit;
  if (cycle > entry.last_capture_cycle) entry.last_capture_cycle = cycle;
  ++state->captured_writes;
  return kStatusOk;
}

status_kind elide_write(engine_state_v1 *state, const ack_v1 &empty,
                       bool *completion_ready) {
  if (completion_ready) *completion_ready = false;
  if (!state || !state->initialized || !identity_valid(empty.identity) ||
      !bytes_are_zero(empty.reserved_zero, sizeof(empty.reserved_zero)))
    return kStatusInvalidArgument;
  const auto &binding=state->bindings[empty.identity.owner.request_control_index];
  if (!binding.live) return kStatusEntryNotLive;
  auto *slot=find_entry(state,empty.identity.owner.request_control_index);
  if (!slot) return kStatusAckIdentityMismatch;
  auto &entry=*slot;
  if (!entry.pending || !identities_equal(entry.identity, empty.identity))
    return kStatusAckIdentityMismatch;
  const uint32_t bit = ack_bit(empty.domain, empty.write_ordinal);
  if (!bit || !(entry.required_ack_mask & bit)) return kStatusAckNotRequired;
  if ((entry.captured_write_mask | entry.acknowledged_ack_mask) & bit)
    return kStatusInvalidOffer; // Cannot retract an accepted transaction.
  entry.required_ack_mask &= ~bit;
  state->elided_captures += (entry.capture_required_mask & bit) != 0;
  entry.capture_required_mask &= ~bit;
  entry.elided_write_mask |= bit;
  if (entry.acknowledged_ack_mask == entry.required_ack_mask) {
    finish_entry(state, &entry);
    ++state->completed_commits;
    if (completion_ready) *completion_ready = true;
  }
  return kStatusOk;
}

status_kind accept_ack(engine_state_v1 *state, const ack_v1 &ack,
                       bool *completion_ready) {
  if (completion_ready != NULL) *completion_ready = false;
  if (state == NULL || state->initialized != 1 ||
      !identity_valid(ack.identity) ||
      !bytes_are_zero(ack.reserved_zero, sizeof(ack.reserved_zero))) {
    return kStatusInvalidArgument;
  }
  const auto &binding=state->bindings[ack.identity.owner.request_control_index];
  if (!binding.live) return kStatusEntryNotLive;
  if (!owners_equal(binding.owner,ack.identity.owner)) {
    ++state->identity_rejected_acks;return kStatusOwnerMismatch;
  }
  auto *slot=find_entry(state,ack.identity.owner.request_control_index);
  if (!slot || !slot->pending || !identities_equal(slot->identity,ack.identity)) {
    if (binding.last_completed_valid && identities_equal(binding.last_completed_identity,ack.identity)) {
      ++state->duplicate_rejected_acks;return kStatusDuplicateAck;
    }
    ++state->identity_rejected_acks;return kStatusAckIdentityMismatch;
  }
  auto &entry=*slot;
  const uint32_t bit = ack_bit(ack.domain, ack.write_ordinal);
  if (bit == 0 || (entry.required_ack_mask & bit) == 0) {
    return kStatusAckNotRequired;
  }
  if ((entry.acknowledged_ack_mask & bit) != 0) {
    ++state->duplicate_rejected_acks;
    return kStatusDuplicateAck;
  }
  if ((entry.capture_required_mask & bit) && !(entry.captured_write_mask & bit))
    return kStatusWriteNotCaptured;
  entry.acknowledged_ack_mask |= bit;
  state->capture_checked_acks += (entry.capture_required_mask & bit) != 0;
  if (entry.acknowledged_ack_mask == entry.required_ack_mask) {
    finish_entry(state, &entry);
    ++state->completed_commits;
    if (completion_ready != NULL) *completion_ready = true;
  }
  return kStatusOk;
}

status_kind take_completion(engine_state_v1 *state,
                            const request_control::owner_key_v1 &owner,
                            completion_receipt_v1 *receipt, uint64_t cycle) {
  if (state == NULL || state->initialized != 1 || receipt == NULL ||
      !owner_valid(owner)) {
    return kStatusInvalidArgument;
  }
  *receipt = completion_receipt_v1();
  const auto &binding=state->bindings[owner.request_control_index];
  if (!binding.live) return kStatusEntryNotLive;
  if (!owners_equal(binding.owner,owner)) return kStatusOwnerMismatch;
  auto *slot=find_entry(state,owner.request_control_index);
  if (!slot || !slot->completion_ready) return kStatusNoCompletion;
  *receipt=slot->completion;
  const unsigned position=slot-state->slots.data();
  *slot=entry_state_v1{};
  state->reusable_cycle[position]=cycle ? cycle+1 : 0;
  --state->completion_ready_count;
  if(state->observed_completion_taken==UINT64_MAX) state->observed_flow_invalid=1;
  else ++state->observed_completion_taken;
  return kStatusOk;
}

status_kind retire(engine_state_v1 *state,
                   const request_control::owner_key_v1 &owner) {
  if (state == NULL || state->initialized != 1 || !owner_valid(owner)) {
    return kStatusInvalidArgument;
  }
  auto &binding=state->bindings[owner.request_control_index];
  if (!binding.live) return kStatusEntryNotLive;
  if (!owners_equal(binding.owner,owner)) return kStatusOwnerMismatch;
  if (find_entry(state,owner.request_control_index)) return kStatusNotQuiescent;
  binding={};
  --state->live_count;
  return kStatusOk;
}

const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk: return "ok";
    case kStatusInvalidArgument: return "invalid_argument";
    case kStatusEntryAlreadyLive: return "entry_already_live";
    case kStatusEntryNotLive: return "entry_not_live";
    case kStatusOwnerMismatch: return "owner_mismatch";
    case kStatusCommitInFlight: return "commit_in_flight";
    case kStatusCommitBackpressure: return "commit_backpressure";
    case kStatusCommitEpochExhausted: return "commit_epoch_exhausted";
    case kStatusInvalidOffer: return "invalid_offer";
    case kStatusAckIdentityMismatch: return "ack_identity_mismatch";
    case kStatusAckNotRequired: return "ack_not_required";
    case kStatusDuplicateAck: return "duplicate_ack";
    case kStatusNoCompletion: return "no_completion";
    case kStatusCompletionNotConsumed: return "completion_not_consumed";
    case kStatusNotQuiescent: return "not_quiescent";
    case kStatusWriteNotCaptured: return "write_not_captured";
    case kStatusDuplicateCapture: return "duplicate_capture";
  }
  return "unknown";
}

}  // namespace result_commit
}  // namespace v05
}  // namespace rtcore
