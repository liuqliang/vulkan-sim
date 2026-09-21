#include "cuda-sim/rtcore_v05_warp_phased_trace.h"

#include <cassert>
#include <cstdint>

namespace phased = rtcore::v05::warp_phased_trace;

enum carrier_kind {
  kResidentDispatcherCarrier = 0,
  kContinuationContextCarrier,
};

static void mixed_service_and_terminal_fixture(carrier_kind carrier) {
  (void)carrier;
  phased::state_v0 state;
  assert(phased::initialize(&state, 0x0fu) == phased::kStatusOk);
  assert(state.phase == phased::kPhaseSubmitReady);
  assert(phased::submit_round(&state, 0x0fu) == phased::kStatusOk);

  // F0: one RT packet carries AH lane 2 and CH lanes 0, 1 and 3.  CH is
  // archived but cannot execute while the AH decision is unresolved.
  assert(phased::accept_completion(&state, 0x0fu, 0x04u, 0x0bu, 0x0bu) ==
         phased::kStatusOk);
  assert(state.phase == phased::kPhaseService);
  assert(state.terminal_mask == 0x0bu);
  assert(state.shader_done_mask == 0);
  assert(!phased::final_ready(state));
  assert(phased::mark_final_complete(&state, 0x0bu) ==
         phased::kStatusInvalidPhase);

  // The AH shader terminates its lane.  Only now may FINAL start; terminal
  // CH lanes remain unexecuted until this point.
  assert(phased::resolve_service(&state, 0x04u, 0, 0x04u, 0x04u) ==
         phased::kStatusOk);
  assert(phased::final_ready(state));
  assert(state.terminal_mask == 0x0fu);
  assert(phased::mark_final_complete(&state, 0x0bu) == phased::kStatusOk);
  assert(state.phase == phased::kPhaseFinal);
  assert(phased::mark_final_complete(&state, 0x04u) == phased::kStatusOk);
  assert(state.phase == phased::kPhaseReturned);
}

static void early_terminal_survives_later_round_fixture(
    carrier_kind carrier) {
  (void)carrier;
  phased::state_v0 state;
  assert(phased::initialize(&state, 0x0fu) == phased::kStatusOk);
  assert(phased::submit_round(&state, 0x0fu) == phased::kStatusOk);

  // F1 round 1: lanes 0-1 become terminal; lanes 2-3 service then resume.
  assert(phased::accept_completion(&state, 0x0fu, 0x0cu, 0x03u, 0x03u) ==
         phased::kStatusOk);
  assert(phased::resolve_service(&state, 0x04u, 0x04u, 0, 0) ==
         phased::kStatusOk);
  assert(state.phase == phased::kPhaseService);
  assert(phased::resolve_service(&state, 0x08u, 0x08u, 0, 0) ==
         phased::kStatusOk);
  assert(state.phase == phased::kPhaseSubmitReady);
  assert(state.round_mask == 0x0cu);
  assert(state.terminal_mask == 0x03u);
  assert(state.terminal_result_valid_mask == 0x03u);

  // A later round may contain only the nonterminal lanes.  Reintroducing an
  // early terminal lane is rejected before it can overwrite archived data.
  assert(phased::submit_round(&state, 0x0fu) ==
         phased::kStatusRoundMaskMismatch);
  assert(phased::submit_round(&state, 0x0cu) == phased::kStatusOk);
  assert(phased::accept_completion(&state, 0x0cu, 0, 0x0cu, 0x0cu) ==
         phased::kStatusOk);
  assert(phased::final_ready(state));
  assert(state.terminal_result_valid_mask == 0x0fu);
  assert(phased::mark_final_complete(&state, 0x0fu) == phased::kStatusOk);
  assert(state.phase == phased::kPhaseReturned);
}

static void fail_closed_mask_fixture() {
  phased::state_v0 state;
  assert(phased::initialize(&state, 0x07u) == phased::kStatusOk);
  assert(phased::submit_round(&state, 0x07u) == phased::kStatusOk);
  assert(phased::accept_completion(&state, 0x07u, 0x04u, 0x03u, 0x01u) ==
         phased::kStatusTerminalResultMissing);
  assert(state.phase == phased::kPhaseRtInflight);
  assert(state.terminal_mask == 0);

  assert(phased::accept_completion(&state, 0x07u, 0x04u, 0x03u, 0x03u) ==
         phased::kStatusOk);
  assert(phased::resolve_service(&state, 0x04u, 0, 0x04u, 0x04u) ==
         phased::kStatusOk);
  assert(phased::mark_final_complete(&state, 0x01u) == phased::kStatusOk);
  assert(phased::mark_final_complete(&state, 0x01u) ==
         phased::kStatusFinalResultDuplicate);
}

int main() {
  // The same ordered oracle is run with both intended physical carriers.
  mixed_service_and_terminal_fixture(kResidentDispatcherCarrier);
  mixed_service_and_terminal_fixture(kContinuationContextCarrier);
  early_terminal_survives_later_round_fixture(kResidentDispatcherCarrier);
  early_terminal_survives_later_round_fixture(kContinuationContextCarrier);
  fail_closed_mask_fixture();
  return 0;
}
