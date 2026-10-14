#include "rtcore_v05_primitive_timing_driver.h"
#include "rtcore_v05_instance_timing_driver.h"
#include <cassert>
#include <cstdio>
#include <memory>
namespace p=rtcore::v05::primitive_timing;
namespace i=rtcore::v05::instance_timing;
int main() {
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
  std::puts("PRIVATE_SELECTION_EDGE_PASS II and same-edge reuse rejected; exact return reservation and compatibility preserved; final reserved inventory zero");
}
