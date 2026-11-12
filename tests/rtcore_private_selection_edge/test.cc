#include "rtcore_v05_primitive_timing_driver.h"
#include "rtcore_v05_instance_timing_driver.h"
#include "rtcore_v05_node_timing_driver.h"
#include <cassert>
#include <cstdio>
#include <memory>
namespace p=rtcore::v05::primitive_timing;
namespace i=rtcore::v05::instance_timing;
int main() {
  // Node books the shared work entry at SRAM acceptance, unlike the
  // registered Leaf/Instance compute reservation. Rejected speculative
  // attempts must not allocate in the live three-entry schedule.
  namespace n=rtcore::v05::node_timing;
  auto node=std::unique_ptr<n::state_v0>(new n::state_v0{});
  auto nc=n::candidate_profile_config();
  nc.node_unit_count=1;nc.node_issue_width=1;nc.node_latency=41;
  nc.node_initiation_interval=18;nc.return_restore_latency=1;
  nc.shared_backend_schedule=1;nc.pipeline_capacity=3;
  nc.result_commit_capacity=3;nc.result_commit_width=1;nc.operation_credit_capacity=3;
  assert(n::initialize(node.get(),nc)==n::kStatusOk);
  uint8_t node_unit=255;
  for (unsigned retry=0;retry<64;++retry) {
    auto staged=std::unique_ptr<n::state_v0>(new n::state_v0(*node));
    assert(n::reserve_private139_input(staged.get(),10,1,101+retry,&node_unit));
    assert(staged->shared_schedule.occupied()==1);
    assert(node->shared_schedule.occupied()==0);
    assert(node->shared_schedule.observed_acquires==0);
  }
  assert(n::reserve_private139_input(node.get(),10,1,165,&node_unit));
  assert(node->shared_schedule.occupied()==1);
  const auto booking=node->private139_input_reservations[node_unit];
  assert(booking.pipeline_index==booking.result_index);
  assert(booking.due_cycle==165);
  assert(!n::reserve_private139_input(node.get(),10,1,165,&node_unit));
  assert(!n::cancel_private139_input(node.get(),11,1,165,node_unit));
  assert(n::cancel_private139_input(node.get(),10,1,165,node_unit));
  assert(node->shared_schedule.occupied()==0);
  assert(node->shared_schedule.observed_acquires==1);
  assert(node->shared_schedule.observed_releases==1);
  std::puts("NODE_PRIVATE_ACCEPT_PASS 64 rejected stages allocate no live work; accepted read owns same compute/result entry; cancellation conserves lease");

  // A two-cycle Private response must not book the shared calendar at due-1.
  for (unsigned latency=2;latency<=5;++latency) {
    assert(n::initialize(node.get(),nc)==n::kStatusOk);
    assert(n::prepare_private139_input(node.get(),30,3,100+latency,100));
    assert(n::reserve_private139_input(node.get(),30,3,100+latency,&node_unit,100));
    rtcore::backend_v1::node_schedule::events event;
    for (unsigned cycle=100;cycle<100+latency;++cycle)
      assert(node->shared_schedule.tick(cycle,&event)==rtcore::backend_v1::protocol_status::ok);
    assert(n::cancel_private139_input(node.get(),30,3,100+latency,node_unit,100+latency));
    assert(node->shared_schedule.occupied()==0);
  }
  std::puts("NODE_PRIVATE_MULTICYCLE_PASS grant-time booking independent of 2..5-cycle response");

  // Lock work1 while work0 is occupied. A lower free index appearing during
  // bank refusal must not redirect the selected response landing.
  assert(n::initialize(node.get(),nc)==n::kStatusOk);
  assert(node->shared_schedule.reserve(1)==0);
  assert(n::prepare_private139_input(node.get(),20,2,3));
  assert(node->private139_prepare_work==1);
  assert(node->shared_schedule.occupied()==1); // offer is not an allocation
  assert(node->shared_schedule.cancel(0,3)==rtcore::backend_v1::protocol_status::ok);
  for (unsigned retry=0;retry<64;++retry) {
    assert(n::prepare_private139_input(node.get(),20,2,5+retry));
    assert(!n::prepare_private139_input(node.get(),21,2,5+retry));
    auto staged=std::unique_ptr<n::state_v0>(new n::state_v0(*node));
    assert(n::reserve_private139_input(staged.get(),20,2,5+retry,&node_unit));
    assert(staged->private139_input_reservations[node_unit].pipeline_index==1);
    assert(node->private139_prepare_valid && node->shared_schedule.occupied()==0);
  }
  assert(!n::cancel_private139_prepare(node.get(),21,2));
  assert(n::reserve_private139_input(node.get(),20,2,70,&node_unit));
  assert(!node->private139_prepare_valid);
  assert(node->private139_input_reservations[node_unit].pipeline_index==1);
  assert(n::cancel_private139_input(node.get(),20,2,70,node_unit));
  assert(n::prepare_private139_input(node.get(),22,3,72));
  assert(n::cancel_private139_prepare(node.get(),22,3));
  assert(!node->private139_prepare_valid && !node->shared_schedule.occupied());
  std::puts("NODE_PREPARE_STABLE_PASS held owner and work index survive 64 refusals and earlier slot release; cancel and acceptance clear lock");
  auto leaf=std::unique_ptr<p::state_v0>(new p::state_v0{});
  auto pc=p::candidate_profile_config();pc.elastic_pipeline=1;pc.pipeline_capacity=1;pc.post_capacity=1;pc.primitive_unit_count=1;pc.primitive_issue_width=1;pc.primitive_initiation_interval=65;pc.physical_payload_kind=rtcore::v05::typed_node::kQuadPayloadKind;
  assert(p::initialize(leaf.get(),pc)==p::kStatusOk);
  auto instance=std::unique_ptr<i::state_v0>(new i::state_v0{});
  auto ic=i::candidate_profile_config();ic.pipeline_capacity=1;ic.post_capacity=1;ic.instance_unit_count=1;ic.instance_issue_width=1;
  assert(i::initialize(instance.get(),ic)==i::kStatusOk);
  uint8_t unit=255;
  // Response can arrive after II, but the current selection edge is ineligible.
  leaf->units[0].next_issue_cycle=101;instance->units[0].next_issue_cycle=101;
  assert(!p::reserve_private139_input(leaf.get(),1,1,104,&unit,100));
  assert(!i::reserve_private139_input(instance.get(),1,1,104,&unit,100));
  assert(!leaf->private139_pipeline_reserved[0] && !instance->private139_pipeline_reserved[0]);
  // A position released on this edge is reusable next edge, not at the future return.
  leaf->units[0].next_issue_cycle=100;instance->units[0].next_issue_cycle=100;
  leaf->compute_used=1;leaf->compute_released_cycle=100;
  instance->compute_used[0]=1;instance->compute_released_cycle[0]=100;
  assert(!p::reserve_private139_input(leaf.get(),1,1,104,&unit,100));
  assert(!i::reserve_private139_input(instance.get(),1,1,104,&unit,100));
  assert(p::reserve_private139_input(leaf.get(),1,1,105,&unit,101));
  assert(i::reserve_private139_input(instance.get(),1,1,105,&unit,101));
  assert(leaf->private139_input_reservations[0].due_cycle==105);
  assert(instance->private139_input_reservations[0].due_cycle==105);
  assert(!p::reserve_private139_input(leaf.get(),2,1,106,&unit,102));
  assert(!i::reserve_private139_input(instance.get(),2,1,106,&unit,102));
  assert(p::cancel_private139_input(leaf.get(),1,1,105,0));
  assert(i::cancel_private139_input(instance.get(),1,1,105,0));
  // Explicit legacy calls keep their old due-edge semantics.
  assert(p::reserve_private139_input(leaf.get(),3,1,104,&unit));
  assert(i::reserve_private139_input(instance.get(),3,1,104,&unit));
  assert(p::cancel_private139_input(leaf.get(),3,1,104,0));
  assert(i::cancel_private139_input(instance.get(),3,1,104,0));
  assert(!p::reserve_private139_input(leaf.get(),4,1,100,&unit,101));
  assert(!i::reserve_private139_input(instance.get(),4,1,100,&unit,101));
  // A reserved offer owns the only compute location across arbitrarily many
  // refused SRAM attempts. Staging an acceptance must not mutate live state.
  assert(p::reserve_private139_input(leaf.get(),5,2,0,&unit,102));
  assert(i::reserve_private139_input(instance.get(),5,2,0,&unit,102));
  for (unsigned retry=0;retry<64;++retry) {
    auto lp=std::unique_ptr<p::state_v0>(new p::state_v0(*leaf));
    auto ip=std::unique_ptr<i::state_v0>(new i::state_v0(*instance));
    assert(p::commit_private139_input(lp.get(),5,2,106+retry,0));
    assert(i::commit_private139_input(ip.get(),5,2,106+retry,0));
    assert(!p::reserve_private139_input(leaf.get(),6,2,107+retry,&unit,103+retry));
    assert(!i::reserve_private139_input(instance.get(),6,2,107+retry,&unit,103+retry));
    assert(leaf->private139_input_reservations[0].due_cycle==0);
    assert(instance->private139_input_reservations[0].due_cycle==0);
  }
  assert(!p::commit_private139_input(leaf.get(),6,2,200,0));
  assert(!i::commit_private139_input(instance.get(),6,2,200,0));
  assert(p::commit_private139_input(leaf.get(),5,2,200,0));
  assert(i::commit_private139_input(instance.get(),5,2,200,0));
  assert(!p::commit_private139_input(leaf.get(),5,2,201,0));
  assert(!i::commit_private139_input(instance.get(),5,2,201,0));
  assert(p::cancel_private139_input(leaf.get(),5,2,200,0));
  assert(i::cancel_private139_input(instance.get(),5,2,200,0));
  // Pre-accept cancellation releases the same reservation without a fake reply.
  assert(p::reserve_private139_input(leaf.get(),7,3,0,&unit,201));
  assert(i::reserve_private139_input(instance.get(),7,3,0,&unit,201));
  assert(p::cancel_private139_input(leaf.get(),7,3,0,0));
  assert(i::cancel_private139_input(instance.get(),7,3,0,0));
  assert(!leaf->private139_pipeline_reserved[0] && !instance->private139_pipeline_reserved[0]);
  std::puts("PRIVATE_HELD_RESERVATION_PASS 64 refused stages preserve ownership; exact acceptance once; cancellation before and after acceptance drains");
  // A stalled Instance input offer owns selection, even before it has
  // occupied a compute slot. Another request must not prebook that slot:
  // issue_operations would keep selecting the held owner and never consume
  // the unrelated response, producing an unbounded retry loop.
  instance->preparing_reservation_id=42;
  for (unsigned retry=0;retry<64;++retry) {
    assert(!i::reserve_private139_input(instance.get(),43,3,0,&unit,300+retry));
    assert(!instance->private139_pipeline_reserved[0]);
    assert(!instance->private139_input_reservations[0].valid);
    assert(instance->preparing_reservation_id==42);
  }
  assert(i::reserve_private139_input(instance.get(),42,3,0,&unit,364));
  assert(i::commit_private139_input(instance.get(),42,3,366,unit));
  assert(i::cancel_private139_input(instance.get(),42,3,366,unit));
  instance->preparing_reservation_id=0;
  assert(i::reserve_private139_input(instance.get(),43,3,367,&unit));
  assert(i::cancel_private139_input(instance.get(),43,3,367,unit));
  assert(!instance->private139_pipeline_reserved[0]);
  assert(!instance->private139_input_reservations[0].valid);
  std::puts("INSTANCE_HELD_OFFER_PASS competing reservations blocked; same owner allowed; release restores admission; final inventory zero");
  std::puts("PRIVATE_SELECTION_EDGE_PASS II and same-edge reuse rejected; exact return reservation and compatibility preserved; final reserved inventory zero");
}
