#include "rtcore_v05_result_commit.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>
namespace commit = rtcore::v05::result_commit;
namespace transition = rtcore::v05::transition_router;
namespace private_state = rtcore::v05::private_state_352;
static transition::transition_offer_v1 offer_for(
    const rtcore::v05::request_control::owner_key_v1 &owner_key,
    uint8_t private_count, uint8_t context_count, uint8_t pds_count) {
  transition::transition_offer_v1 offer = {};
  offer.valid = 1;
  offer.route = transition::kRouteSimple;
  offer.exposure = transition::kExposurePaused;
  offer.required_domain_mask =
      (private_count ? transition::kWritePrivate : 0) |
      (context_count ? transition::kWriteContext : 0) |
      (pds_count ? transition::kWritePds : 0);
  offer.private_write_count = private_count;
  offer.context_write_count = context_count;
  offer.pds_write_count = pds_count;
  offer.no_second_private_read = 1;
  offer.next_target_class = private_state::kSlotClassInvalid;
  offer.owner = owner_key;
  offer.producer_operation_seq = 77;
  offer.next_control.request_identity = owner_key.request_identity;
  offer.next_control.request_generation = owner_key.request_generation;
  offer.next_control.producer_operation_seq = offer.producer_operation_seq;
  offer.next_control.lifecycle_state = private_state::kLifecycleOperandWait;
  return offer;
}


int main() {
  auto state = std::unique_ptr<commit::engine_state_v1>(new commit::engine_state_v1);
  rtcore::v05::request_control::owner_key_v1 owner = {};
  owner.request_identity = 1; owner.request_generation = 1;
  commit::resource_availability_v1 resources = {};
  resources.private_write_slots = 12; resources.context_write_slots = 8;
  resources.pds_write_slots = 8; resources.capture_domain_mask = 7;
  std::mt19937 rng(123);
  for (unsigned iteration = 0; iteration < 500; ++iteration) {
    commit::initialize(state.get());
    assert(commit::bind(state.get(), owner) == commit::kStatusOk);
    commit::accept_receipt_v1 receipt = {};
    assert(commit::try_accept(state.get(), offer_for(owner, 12, 8, 8), resources, &receipt) == commit::kStatusOk);
    const auto &row = commit::entry_for_request(*state,0);
    assert(row.required_ack_mask == 0x0fffffffu && row.capture_required_mask == 0x0fffffffu);
    assert(!commit::partial_payload(row)); // Control-only registration is not progress.
    std::array<unsigned, 28> order{};
    for (unsigned i = 0; i < 28; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    uint32_t captured = 0, done = 0;
    for (unsigned i : order) {
      commit::ack_v1 event = {};
      event.identity = receipt.identity;
      event.domain = i < 12 ? transition::kWritePrivate : i < 20 ? transition::kWriteContext : transition::kWritePds;
      event.write_ordinal = i < 12 ? i : i < 20 ? i - 12 : i - 20;
      bool ready = true;
      assert(commit::accept_ack(state.get(), event, &ready) == commit::kStatusWriteNotCaptured && !ready);
      assert(row.acknowledged_ack_mask == done);
      assert(commit::capture_write(state.get(), event, i + 100) == commit::kStatusOk);
      captured |= 1u << i;
      assert(row.captured_write_mask == captured);
      assert(commit::elide_write(state.get(), event, &ready) == commit::kStatusInvalidOffer);
      assert(commit::partial_payload(row) == (captured != 0x0fffffffu));
      assert(commit::capture_write(state.get(), event) == commit::kStatusDuplicateCapture);
      assert(commit::accept_ack(state.get(), event, &ready) == commit::kStatusOk);
      done |= 1u << i;
      assert(ready == (done == 0x0fffffffu));
      assert(row.acknowledged_ack_mask == done);
    }
    assert(row.last_capture_cycle == 127 && row.last_completed_capture_cycle == 127);
    commit::completion_receipt_v1 completion{};
    assert(commit::take_completion(state.get(), owner, &completion) == commit::kStatusOk);
    assert(state->completed_commits - state->observed_completion_taken == state->completion_ready_count && !state->observed_flow_invalid);
    // A new result on the same request cannot inherit priority.
    auto next = offer_for(owner, 1, 1, 0); ++next.producer_operation_seq;
    next.next_control.producer_operation_seq = next.producer_operation_seq;
    assert(commit::try_accept(state.get(), next, resources, &receipt) == commit::kStatusOk);
    assert(!commit::partial_payload(row) && row.captured_write_mask == 0);
    assert(row.last_capture_cycle == 0 && row.last_completed_capture_cycle == 127);
    commit::ack_v1 empty{}; empty.identity = receipt.identity;
    empty.domain = transition::kWritePrivate;
    bool ready = true;
    assert(commit::elide_write(state.get(), empty, &ready) == commit::kStatusOk && !ready);
    assert(row.required_ack_mask == (1u << 12) && row.elided_write_mask == 1);
    assert(!commit::partial_payload(row) && row.acknowledged_ack_mask == 0);
    empty.domain = transition::kWriteContext;
    assert(commit::elide_write(state.get(), empty, &ready) == commit::kStatusOk && ready);
    assert(commit::take_completion(state.get(), owner, &completion) == commit::kStatusOk);
    assert(state->completed_commits - state->observed_completion_taken == state->completion_ready_count && !state->observed_flow_invalid);
    assert(completion.acknowledged_mask == 0); // Empty means no fabricated ACK.
    assert(commit::retire(state.get(), owner) == commit::kStatusOk);
    assert(state->required_captures == 30 && state->captured_writes == 28 &&
           state->capture_checked_acks == 28 && state->elided_captures == 2);
  }
  puts("RC capture PASS: 500 shuffled 28-ordinal histories, early/duplicate rejects, per-result priority reset, empty-delta elision");
}
