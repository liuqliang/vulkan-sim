// Reuse the existing functional/RequestControl fixture, not a mock of timing.
#define main original_arbitration_main
#include "instance_result_arbitration_fixture.cc"
#undef main

namespace {
rtcore::replay_events::retry_dependency dependency;
uint64_t resource_revision;
unsigned accounted;
uint32_t held_identity;
bool release_on_accept;

bool dependency_wait(const rtcore::v05::private_frontier::owner_binding_v0 &owner, uint32_t,
                     uint64_t cycle, bool account) {
  const bool waiting = owner.request_identity == held_identity &&
      dependency.waiting(resource_revision, cycle);
  if (waiting && account) ++accounted;
  return waiting;
}
instance_timing::result_sink_kind release_sink(
    instance_timing::completed_enter_receipt_v0 *route,
    timing::state_v0 *timing_state, void *opaque) {
  if (release_on_accept) ++resource_revision;
  return selective_sink(route, timing_state, opaque);
}

void exercise(unsigned width, bool hold_older, bool release, uint64_t deadline) {
  fixture_v0 f = {}; initialize_fixture(&f);
  instance_timing::state_v0 &state = f.instance_state;
  state.config.instance_unit_count=2;
  state.config.instance_issue_width=width;
  state.replay_events_enabled=1;
  install_enter_result(&state,f,1,0,10); install_enter_result(&state,f,0,1,11);
  state.replay_pipeline.insert(1,0); state.replay_pipeline.insert(0,0);
  resource_revision=17; accounted=0; release_on_accept=release;
  held_identity=f.private_owners[hold_older?0:1].request_identity;
  dependency.arm(resource_revision,deadline);
  sink_state_v0 sink_state = {};
  instance_timing::result_sink_v0 sink = {};
  sink.accept_enter=release_sink; sink.prepare_enter=prepare_enter; sink.context=&sink_state; sink.known_wait=dependency_wait;
  instance_timing::cycle_result_v0 result = {};
  require(instance_timing::service_cycle(&state,&f.target_state,&f.timing_state,
      20,&sink,&result)==instance_timing::kStatusOk,"event service");
  const bool first_wait=hold_older && deadline>20;
  const unsigned expected = width==1 || first_wait ? 1 : 2;
  require(result.captured_result_count==expected,"same-phase wake and width");
  require(sink_state.call_count==expected,"blocked dependency avoids sink callback");
  require(accounted==(first_wait?1u:0u),"account only attempted blocked candidates");
  require(state.total_stall_result_sink_backpressure==(first_wait?1u:0u),"stall PMU preserved");
  require(instance_timing::active_pipeline_count(state)==2-expected,"held result retains credit");
  if (expected==1) {
    ++resource_revision;
    sink_state.call_count=0;
    require(instance_timing::service_cycle(&state,&f.target_state,&f.timing_state,
        21,&sink,&result)==instance_timing::kStatusOk &&
        result.captured_result_count==1 && state.replay_pipeline.live==0,
        "resource wake drains remaining result without stale event");
  }
}
}
void duplicate_future_owner() {
  fixture_v0 f = {}; initialize_fixture(&f);
  auto &state = f.instance_state;
  state.replay_events_enabled=1;
  install_enter_result(&state, f, 0, 0, 10);
  install_enter_result(&state, f, 1, 0, 11);
  state.pipeline[0].result_ready_cycle=30;
  state.pipeline[1].result_ready_cycle=40;
  state.replay_pipeline.insert(0,30); state.replay_pipeline.insert(1,40);
  sink_state_v0 sink_state = {};
  instance_timing::result_sink_v0 sink = {};
  sink.accept_enter=selective_sink; sink.prepare_enter=prepare_enter; sink.context=&sink_state;
  instance_timing::cycle_result_v0 result = {};
  require(instance_timing::service_cycle(&state,&f.target_state,&f.timing_state,
      20,&sink,&result)==instance_timing::kStatusQueueInvariant && sink_state.call_count==0,
      "future duplicate owner rejected before due or sink mutation");
}
int main() {
  original_arbitration_main();
  duplicate_future_owner();
  exercise(2,true,false,100);  // Held oldest does not block independent younger.
  exercise(2,false,true,100);  // Older winner wakes younger within this phase.
  exercise(1,false,false,100);// Width exhausted: younger waiter is not accounted.
  exercise(2,true,false,20);  // Deadline wakes before the later Complex phase.
  std::cout << "PASS producer dependency wake, timer, width and PMU\n";
}
