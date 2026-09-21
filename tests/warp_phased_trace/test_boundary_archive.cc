#include "cuda-sim/rtcore_v05_boundary_publication.h"

#include <cassert>
#include <cstdint>

namespace boundary = rtcore::v05::boundary_publication;

static rtcore::v05::private_frontier::owner_binding_v0 owner(
    uint8_t lane) {
  rtcore::v05::private_frontier::owner_binding_v0 result = {};
  result.owner_hw_sid = 3;
  result.resident_warp_id = 4;
  result.lane_id = lane;
  result.request_identity = 0x100u + lane;
  result.generation = 1;
  return result;
}

int main() {
  boundary::warp_state_v0 state = {};
  assert(boundary::initialize(&state, 3, 11, 7, 0x03u, 4) ==
         boundary::kStatusOk);
  assert(state.call_mask == 0x03u);

  std::array<uint32_t, rtcore::abi_v04::kWordCount> preimage = {};
  rtcore::v05::typed_stack::committed_hit_projection_v0 no_hit = {};
  boundary::arm_receipt_v0 arm = {};
  assert(boundary::arm_terminal_boundary(
             &state, owner(0), 1, boundary::kTerminalFinalMiss, no_hit,
             preimage, 1, 10, &arm) == boundary::kStatusOk);
  assert(arm.valid && arm.pending_chunk_mask == 0);
  boundary::completion_receipt_v0 completion = {};
  assert(boundary::publish_lane_completion(&state, 0, &completion) ==
         boundary::kStatusOk);

  // Lane 1 models a quiescent AH/IS publication that must continue.  Its
  // storage is reset for the next round; lane 0's terminal publication is
  // retained in the same fixed lane slot.
  state.lanes[1].valid = 1;
  state.lanes[1].ack_complete = 1;
  state.lanes[1].completion_published = 1;
  state.lanes[1].route_kind = boundary::kPublicationRouteAnyHit;
  state.publication_armed_mask |= 0x02u;
  state.publication_acked_mask |= 0x02u;
  state.completed_lane_mask |= 0x02u;
  state.result_valid_mask |= 0x02u;
  state.continuation_lane_mask |= 0x02u;
  state.scoreboard_handoff_ready = 1;
  assert(boundary::all_active_lanes_complete(state));
  assert(boundary::transaction_quiescent(state));
  assert(boundary::mark_scoreboard_handoff_delivered(&state, 20) ==
         boundary::kStatusOk);
  assert(boundary::consume_completion_transaction(&state) ==
         boundary::kStatusOk);

  boundary::warp_state_v0 rejected = state;
  assert(boundary::begin_next_round(&rejected, 12, 0x01u) ==
         boundary::kStatusNextRoundMaskMismatch);
  assert(rejected.active_mask == 0x03u);
  assert(rejected.terminal_archive_mask == 0);

  assert(boundary::begin_next_round(&state, 12, 0x02u) ==
         boundary::kStatusOk);
  assert(state.call_mask == 0x03u);
  assert(state.active_mask == 0x02u);
  assert(state.terminal_archive_mask == 0x01u);
  assert(state.completed_lane_mask == 0);
  assert(state.terminal_lane_mask == 0);
  assert(state.continuation_lane_mask == 0);
  assert(state.lanes[1].valid == 0);
  const boundary::lane_publication_v0 *archived =
      boundary::find_terminal_publication(state, 0);
  assert(archived != nullptr);
  assert(archived->reason == rtcore::abi_v04::kReasonMiss);
  assert(boundary::find_terminal_publication(state, 1) == nullptr);

  // The next round can terminate independently.  Both the archived early
  // lane and current terminal lane remain discoverable without a second
  // per-lane result array.
  arm = boundary::arm_receipt_v0();
  assert(boundary::arm_terminal_boundary(
             &state, owner(1), 2, boundary::kTerminalFinalMiss, no_hit,
             preimage, 2, 30, &arm) == boundary::kStatusOk);
  completion = boundary::completion_receipt_v0();
  assert(boundary::publish_lane_completion(&state, 1, &completion) ==
         boundary::kStatusOk);
  assert(boundary::find_terminal_publication(state, 0) != nullptr);
  assert(boundary::find_terminal_publication(state, 1) != nullptr);

  // A SERVICE publication can be promoted in place after the shader return;
  // no second lane array or handoff transaction is required.
  boundary::warp_state_v0 promoted = {};
  assert(boundary::initialize(&promoted, 3, 21, 7, 0x01u, 4) ==
         boundary::kStatusOk);
  promoted.lanes[0].valid = 1;
  promoted.lanes[0].ack_complete = 1;
  promoted.lanes[0].completion_published = 1;
  promoted.lanes[0].route_kind = boundary::kPublicationRouteAnyHit;
  promoted.publication_armed_mask = 0x01u;
  promoted.publication_acked_mask = 0x01u;
  promoted.completed_lane_mask = 0x01u;
  promoted.result_valid_mask = 0x01u;
  promoted.continuation_lane_mask = 0x01u;
  std::array<uint32_t, rtcore::abi_v04::kWordCount> final_words = {};
  final_words[0] = 0x12345678u;
  assert(boundary::promote_service_terminal(
             &promoted, 0, boundary::kTerminalFinalHit, final_words) ==
         boundary::kStatusOk);
  assert(promoted.continuation_lane_mask == 0);
  assert(promoted.terminal_lane_mask == 0x01u);
  assert(promoted.lanes[0].reason ==
         rtcore::abi_v04::kReasonClosestHitReady);
  assert(promoted.lanes[0].words[0] == 0x12345678u);
  assert(boundary::find_terminal_publication(promoted, 0) != nullptr);
  assert(boundary::promote_service_terminal(
             &promoted, 0, boundary::kTerminalFinalHit, final_words) ==
         boundary::kStatusNoCompletionReady);

  boundary::warp_state_v0 no_shader = {};
  assert(boundary::initialize(&no_shader, 3, 22, 7, 0x01u, 4) ==
         boundary::kStatusOk);
  no_shader.lanes[0].valid = 1;
  no_shader.lanes[0].ack_complete = 1;
  no_shader.lanes[0].completion_published = 1;
  no_shader.lanes[0].route_kind = boundary::kPublicationRouteAnyHit;
  no_shader.completed_lane_mask = 0x01u;
  no_shader.result_valid_mask = 0x01u;
  no_shader.continuation_lane_mask = 0x01u;
  assert(boundary::promote_service_terminal(
             &no_shader, 0, boundary::kTerminalFinalMiss, final_words) ==
         boundary::kStatusOk);
  assert(no_shader.lanes[0].reason ==
         rtcore::abi_v04::kReasonTraceDoneNoShader);
  assert(no_shader.lanes[0].route_kind ==
         boundary::kPublicationRouteFinalMiss);
  return 0;
}
