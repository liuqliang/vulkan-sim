#include "rtcore_v05_result_commit.h"
#include <cassert>
#include <cstdio>
#include <memory>
#include <array>
#include <algorithm>
#include <fstream>
#include <random>
#include <string>
namespace commit = rtcore::v05::result_commit;
namespace transition = rtcore::v05::transition_router;
namespace private_state = rtcore::v05::private_state_352;
static transition::transition_offer_v1 offer_for(
    const rtcore::v05::request_control::owner_key_v1 &owner_key, bool returning) {
  transition::transition_offer_v1 offer = {};
  offer.valid = 1;
  offer.route = transition::kRouteSimple;
  offer.exposure = transition::kExposureReady;
  if (returning) {
    offer.exposure = owner_key.request_control_index % 2
        ? transition::kExposurePaused : transition::kExposureTerminalMiss;
  }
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

// Independent vector file supplies grants/state; production code computes both.
static bool bit(const std::string &hex,unsigned index) {
  const unsigned digit=index/4;
  if(digit>=hex.size())return false;
  const char c=hex[hex.size()-1-digit];
  unsigned value=c>='a'?c-'a'+10:c-'0';return (value>>(index%4))&1;
}
int main(int argc,char **argv) {
  assert(argc==3);std::ifstream input(argv[1]);assert(input);
  std::mt19937 rng(std::stoul(argv[2]));
  auto state=std::unique_ptr<commit::engine_state_v1>(new commit::engine_state_v1);
  commit::initialize(state.get(),16);
  rtcore::v05::request_control::owner_key_v1 owners[256]{};
  for(unsigned r=0;r<256;++r) {
    owners[r].request_control_index=r;owners[r].request_identity=r+1;owners[r].request_generation=1;
    assert(commit::bind(state.get(),owners[r])==commit::kStatusOk);
  }
  unsigned cycle,cursor,count=0;std::string offers,valid,done,sources,ready,busy,returning;
  int warp_ready,expected_selection,rtl_warp_cursor;
  unsigned expected_model_cursor=0;
  while(input>>cycle>>offers>>valid>>done>>sources>>ready>>busy>>cursor>>returning>>warp_ready>>expected_selection>>rtl_warp_cursor) {
    commit::admission_offer_v1 candidates[32]{};
    for(unsigned r=0;r<256;++r)if(bit(offers,r)) {
      unsigned source=0;for(unsigned b=0;b<5;++b)source|=unsigned(bit(sources,5*r+b))<<b;
      assert(!candidates[source].valid);candidates[source]={true,static_cast<uint8_t>(r),bit(returning,r)};
    }
    commit::begin_admission(state.get(),cycle,candidates);
    const int selected=state->admission.warp_write_source;
    assert((selected<0 ? -1 : int(candidates[selected].row))==expected_selection);
    if(selected>=0 && warp_ready && bit(valid,candidates[selected].row))
      expected_model_cursor=(selected+1)%commit::kAdmissionSources;
    // A returning holder with a pool grant still needs the Warp grant,
    // even if its software callback happens before the actual winner.
    for(unsigned src=0;src<commit::kAdmissionSources;++src) {
      if(state->admission.slot[src]<0 || !candidates[src].returns_to_warp || int(src)==selected)continue;
      commit::accept_receipt_v1 receipt{};
      const auto result=commit::try_accept(state.get(),offer_for(owners[candidates[src].row],true),
                                           {},&receipt,cycle);
      assert(result==commit::kStatusCommitBackpressure && !receipt.valid);
      break;
    }
    std::array<bool,256> actual_ready{};
    for(unsigned src=0;src<32;++src)if(state->admission.slot[src]>=0)actual_ready[candidates[src].row]=true;
    for(unsigned r=0;r<256;++r)assert(actual_ready[r]==bit(ready,r));
    // Randomize both callback order and placement of completion handshakes.
    // The frozen view must prohibit same-edge reuse in every ordering.
    std::array<unsigned,512> callbacks;for(unsigned i=0;i<512;++i)callbacks[i]=i;
    std::shuffle(callbacks.begin(),callbacks.end(),rng);
    for(unsigned event:callbacks) {
      const unsigned r=event%256;
      if(event<256 && bit(valid,r)) {
        assert(!bit(returning,r) || (int(r)==expected_selection && warp_ready));
        commit::accept_receipt_v1 receipt{};commit::resource_availability_v1 resources{};
        auto staged=*state;
        auto result=commit::try_accept(&staged,offer_for(owners[r],bit(returning,r)),resources,&receipt,cycle);
        assert(result==(bit(ready,r)?commit::kStatusOk:commit::kStatusCommitBackpressure));
        if(result==commit::kStatusOk)*state=staged;
      } else if(event>=256 && bit(done,r)) {
        commit::completion_receipt_v1 receipt{};
        assert(commit::take_completion(state.get(),owners[r],&receipt,cycle)==commit::kStatusOk);
      }
    }
    assert(state->admission_rr==cursor);
    assert(state->warp_write_rr==expected_model_cursor);
    for(unsigned r=0;r<256;++r)assert(bool(commit::entry_for_request(*state,r).live)==bit(busy,r));
    ++count;
  }
  assert(!state->pending_count && !state->completion_ready_count);
  assert(state->accepted_commits==state->observed_completion_taken);
  printf("RC_ADMISSION_RR_SIM_PASS cycles=%u seed=%s final_occupied=0\n",count,argv[2]);
}
