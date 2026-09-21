#ifndef RTCORE_V05_WARP_PHASED_TRACE_H
#define RTCORE_V05_WARP_PHASED_TRACE_H

#include <stdint.h>

namespace rtcore {
namespace v05 {
namespace warp_phased_trace {

// This state machine is deliberately independent of the physical carrier.
// A resident kernel may keep it in the bounded Shader-Core dispatcher state;
// a detached kernel may encode it in Context/frame storage.  Both carriers
// must nevertheless make the same logical TraceRay state transitions.
enum phase_kind : uint8_t {
  kPhaseUninitialized = 0,
  kPhaseSubmitReady,
  kPhaseRtInflight,
  kPhaseService,
  kPhaseFinal,
  kPhaseReturned,
};

enum status_kind : uint8_t {
  kStatusOk = 0,
  kStatusInvalidArgument,
  kStatusInvalidPhase,
  kStatusRoundMaskMismatch,
  kStatusCompletionPartitionMismatch,
  kStatusTerminalResultMissing,
  kStatusServiceResultDuplicate,
  kStatusServiceResultMismatch,
  kStatusFinalResultUnavailable,
  kStatusFinalResultDuplicate,
};

struct state_v0 {
  uint32_t call_mask;
  uint32_t round_mask;
  uint32_t terminal_mask;
  uint32_t terminal_result_valid_mask;
  uint32_t service_mask;
  uint32_t service_pending_mask;
  uint32_t service_resume_mask;
  uint32_t service_terminal_mask;
  uint32_t shader_done_mask;
  uint32_t round_index;
  uint8_t phase;
  uint8_t initialized;

  state_v0()
      : call_mask(0),
        round_mask(0),
        terminal_mask(0),
        terminal_result_valid_mask(0),
        service_mask(0),
        service_pending_mask(0),
        service_resume_mask(0),
        service_terminal_mask(0),
        shader_done_mask(0),
        round_index(0),
        phase(kPhaseUninitialized),
        initialized(0) {}
};

inline status_kind initialize(state_v0 *state, uint32_t call_mask) {
  if (state == nullptr || call_mask == 0) return kStatusInvalidArgument;
  *state = state_v0();
  state->call_mask = call_mask;
  state->round_mask = call_mask;
  state->phase = kPhaseSubmitReady;
  state->initialized = 1;
  return kStatusOk;
}

inline status_kind submit_round(state_v0 *state, uint32_t submitted_mask) {
  if (state == nullptr || state->initialized != 1 || submitted_mask == 0) {
    return kStatusInvalidArgument;
  }
  if (state->phase != kPhaseSubmitReady) return kStatusInvalidPhase;
  if (submitted_mask != state->round_mask ||
      submitted_mask != (state->call_mask & ~state->terminal_mask)) {
    return kStatusRoundMaskMismatch;
  }
  state->round_index++;
  state->phase = kPhaseRtInflight;
  return kStatusOk;
}

// A completion partitions the entire submitted round into SERVICE lanes
// (AnyHit/Intersection still requiring a shader decision) and terminal lanes
// (Miss/ClosestHit/NO_SHADER).  A terminal lane is accepted only together
// with a valid archived terminal result, so a later round cannot silently
// overwrite or lose an early terminal lane.
inline status_kind accept_completion(
    state_v0 *state, uint32_t completion_mask, uint32_t service_mask,
    uint32_t terminal_mask, uint32_t terminal_result_valid_mask) {
  if (state == nullptr || state->initialized != 1 || completion_mask == 0) {
    return kStatusInvalidArgument;
  }
  if (state->phase != kPhaseRtInflight) return kStatusInvalidPhase;
  if (completion_mask != state->round_mask) {
    return kStatusRoundMaskMismatch;
  }
  if ((service_mask & terminal_mask) != 0 ||
      (service_mask | terminal_mask) != completion_mask ||
      (completion_mask & ~state->call_mask) != 0 ||
      (completion_mask & state->terminal_mask) != 0) {
    return kStatusCompletionPartitionMismatch;
  }
  if (terminal_result_valid_mask != terminal_mask) {
    return kStatusTerminalResultMissing;
  }

  state->terminal_mask |= terminal_mask;
  state->terminal_result_valid_mask |= terminal_result_valid_mask;
  state->service_mask = service_mask;
  state->service_pending_mask = service_mask;
  state->service_resume_mask = 0;
  state->service_terminal_mask = 0;
  state->round_mask = 0;

  if (service_mask != 0) {
    state->phase = kPhaseService;
    return kStatusOk;
  }
  if (state->terminal_mask != state->call_mask) {
    return kStatusCompletionPartitionMismatch;
  }
  state->phase = kPhaseFinal;
  return kStatusOk;
}

// SERVICE cohorts may finish independently.  Each resolved subset must be
// partitioned into lanes that resume traversal and lanes whose service shader
// terminated traversal.  The next RT round is not exposed until every
// SERVICE lane from the current completion has resolved.
inline status_kind resolve_service(
    state_v0 *state, uint32_t resolved_mask, uint32_t resume_mask,
    uint32_t terminal_mask, uint32_t terminal_result_valid_mask) {
  if (state == nullptr || state->initialized != 1 || resolved_mask == 0) {
    return kStatusInvalidArgument;
  }
  if (state->phase != kPhaseService) return kStatusInvalidPhase;
  if ((resolved_mask & ~state->service_pending_mask) != 0) {
    return kStatusServiceResultDuplicate;
  }
  if ((resume_mask & terminal_mask) != 0 ||
      (resume_mask | terminal_mask) != resolved_mask ||
      (resolved_mask & ~state->service_mask) != 0 ||
      (terminal_mask & state->terminal_mask) != 0) {
    return kStatusServiceResultMismatch;
  }
  if (terminal_result_valid_mask != terminal_mask) {
    return kStatusTerminalResultMissing;
  }

  const uint32_t next_pending = state->service_pending_mask & ~resolved_mask;
  const uint32_t next_resume = state->service_resume_mask | resume_mask;
  const uint32_t next_terminal = state->terminal_mask | terminal_mask;
  if (next_pending == 0 &&
      next_resume != (state->call_mask & ~next_terminal)) {
    return kStatusServiceResultMismatch;
  }

  state->service_pending_mask = next_pending;
  state->service_resume_mask = next_resume;
  state->service_terminal_mask |= terminal_mask;
  state->terminal_mask = next_terminal;
  state->terminal_result_valid_mask |= terminal_result_valid_mask;

  if (state->service_pending_mask != 0) return kStatusOk;

  const uint32_t expected_next = state->call_mask & ~state->terminal_mask;
  if (expected_next != 0) {
    state->round_mask = expected_next;
    state->phase = kPhaseSubmitReady;
  } else {
    state->round_mask = 0;
    state->phase = kPhaseFinal;
  }
  return kStatusOk;
}

// FINAL completion is deliberately separate from traversal termination.
// Miss/ClosestHit side effects have not happened merely because RT produced a
// terminal result.  NO_SHADER lanes use this same operation as an explicit
// bypass when FINAL starts.
inline status_kind mark_final_complete(
    state_v0 *state, uint32_t completed_mask) {
  if (state == nullptr || state->initialized != 1 || completed_mask == 0) {
    return kStatusInvalidArgument;
  }
  if (state->phase != kPhaseFinal) return kStatusInvalidPhase;
  if ((completed_mask & ~state->terminal_result_valid_mask) != 0 ||
      (completed_mask & ~state->call_mask) != 0) {
    return kStatusFinalResultUnavailable;
  }
  if ((completed_mask & state->shader_done_mask) != 0) {
    return kStatusFinalResultDuplicate;
  }
  state->shader_done_mask |= completed_mask;
  if (state->shader_done_mask == state->call_mask) {
    state->phase = kPhaseReturned;
  }
  return kStatusOk;
}

inline bool final_ready(const state_v0 &state) {
  return state.initialized == 1 && state.phase == kPhaseFinal &&
         state.terminal_mask == state.call_mask &&
         state.terminal_result_valid_mask == state.call_mask;
}

inline const char *phase_name(phase_kind phase) {
  switch (phase) {
    case kPhaseUninitialized:
      return "uninitialized";
    case kPhaseSubmitReady:
      return "submit_ready";
    case kPhaseRtInflight:
      return "rt_inflight";
    case kPhaseService:
      return "service";
    case kPhaseFinal:
      return "final";
    case kPhaseReturned:
      return "returned";
  }
  return "invalid";
}

inline const char *status_name(status_kind status) {
  switch (status) {
    case kStatusOk:
      return "ok";
    case kStatusInvalidArgument:
      return "invalid_argument";
    case kStatusInvalidPhase:
      return "invalid_phase";
    case kStatusRoundMaskMismatch:
      return "round_mask_mismatch";
    case kStatusCompletionPartitionMismatch:
      return "completion_partition_mismatch";
    case kStatusTerminalResultMissing:
      return "terminal_result_missing";
    case kStatusServiceResultDuplicate:
      return "service_result_duplicate";
    case kStatusServiceResultMismatch:
      return "service_result_mismatch";
    case kStatusFinalResultUnavailable:
      return "final_result_unavailable";
    case kStatusFinalResultDuplicate:
      return "final_result_duplicate";
  }
  return "invalid_status";
}

}  // namespace warp_phased_trace
}  // namespace v05
}  // namespace rtcore

#endif
