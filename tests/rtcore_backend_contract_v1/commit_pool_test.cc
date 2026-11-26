#include "rtcore_v05_result_commit.h"
#include <cassert>
#include <cstdio>
#include <memory>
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
  for (unsigned capacity : {1u, 4u, 8u, 16u}) {
    auto state=std::unique_ptr<commit::engine_state_v1>(new commit::engine_state_v1);
    commit::initialize(state.get(),capacity);
    rtcore::v05::request_control::owner_key_v1 owners[256]{};
    commit::accept_receipt_v1 receipts[256]{};
    for(unsigned r=0;r<256;++r) {
      owners[r].request_control_index=r;
      owners[r].request_identity=r+1;owners[r].request_generation=1;
      assert(commit::bind(state.get(),owners[r])==commit::kStatusOk);
    }
    assert(state->slots.size()==capacity && state->live_count==256);
    for(const auto &slot:state->slots) assert(!slot.live);
    commit::resource_availability_v1 resources{};
    resources.private_write_slots=1;resources.capture_domain_mask=transition::kWritePrivate;
    auto row=[](unsigned i){return (i*13+37)%256;};
    for(unsigned i=0;i<capacity;++i) {
      unsigned r=row(i);
      assert(commit::try_accept(state.get(),offer_for(owners[r],1,0,0),resources,&receipts[r],10)==commit::kStatusOk);
    }
    unsigned extra=row(capacity),last=row(capacity-1);
    const auto epoch=state->bindings[extra].next_commit_epoch;
    for(unsigned cycle=11;cycle<30;++cycle) {
      assert(commit::try_accept(state.get(),offer_for(owners[extra],1,0,0),resources,&receipts[extra],cycle)==commit::kStatusCommitBackpressure);
      assert(!receipts[extra].valid && state->bindings[extra].next_commit_epoch==epoch);
    }
    // Last entry completes while older entries retain their independent ACKs.
    commit::ack_v1 event{};event.identity=receipts[last].identity;event.domain=transition::kWritePrivate;
    assert(commit::capture_write(state.get(),event,30)==commit::kStatusOk);
    bool ready=false;
    assert(commit::accept_ack(state.get(),event,&ready)==commit::kStatusOk && ready);
    commit::completion_receipt_v1 completion{};
    assert(commit::take_completion(state.get(),owners[last],&completion,31)==commit::kStatusOk);
    assert(commit::try_accept(state.get(),offer_for(owners[extra],1,0,0),resources,&receipts[extra],31)==commit::kStatusCommitBackpressure);
    assert(commit::try_accept(state.get(),offer_for(owners[extra],1,0,0),resources,&receipts[extra],32)==commit::kStatusOk);
    assert(state->peak_occupied==capacity && state->live_count==256);
    // Software duplicate check cannot affect the replacement occupant.
    assert(commit::accept_ack(state.get(),event,&ready)!=commit::kStatusOk);
    assert(commit::entry_for_request(*state,extra).acknowledged_ack_mask==0);
    for(unsigned i=0;i<=capacity;++i) {
      if(i==capacity-1)continue;
      unsigned r=row(i);event.identity=receipts[r].identity;
      assert(commit::capture_write(state.get(),event,40+i)==commit::kStatusOk);
      assert(commit::accept_ack(state.get(),event,&ready)==commit::kStatusOk && ready);
      assert(commit::take_completion(state.get(),owners[r],&completion,60)==commit::kStatusOk);
    }
    assert(!state->pending_count && !state->completion_ready_count);
    for(const auto &slot:state->slots)assert(!slot.live);
    assert(state->accepted_commits==capacity+1 && state->completed_commits==capacity+1);
    for(const auto &owner:owners)assert(commit::retire(state.get(),owner)==commit::kStatusOk);
    assert(!state->live_count && !state->observed_flow_invalid);
  }
  puts("RC_POOL_PASS capacities=1,4,8,16 bindings=256 full_backpressure=1 nonhead_completion=1 next_cycle_reuse=1 stale_ack=1");
}
