#include <cstdlib>
#include <cstring>
#include <iostream>

#include "rtcore_v05_node_timing_driver.h"

namespace frontier = rtcore::v05::private_frontier;
namespace node_timing = rtcore::v05::node_timing;
namespace owner_control = rtcore::v05::request_owner;
namespace result_semantic = rtcore::v05::result_semantic;
namespace target = rtcore::v05::fetch_target;
namespace timing = rtcore::v05::timing_driver;

namespace {

void require(bool condition, const char *message) {
  if (condition) return;
  std::cerr << "FAIL: " << message << "\n";
  std::exit(1);
}

struct fixture_v0 {
  timing::state_v0 timing_state;
  target::engine_state_v0 target_state;
  owner_control::lane_binding_v0 lane_owners[3];
  frontier::owner_binding_v0 private_owners[3];
  uint32_t operation_seq[3];
  uint32_t commit_epoch[3];
};

void initialize_fixture(fixture_v0 *fixture) {
  require(fixture != NULL, "fixture exists");
  *fixture = fixture_v0();
  timing::initialize(&fixture->timing_state);
  owner_control::warp_identity_v0 identity = {};
  identity.owner_hw_sid = 3;
  identity.warp_uid = 0x91;
  identity.warp_id = 2;
  identity.active_mask = 0x7;
  timing::new_submit_plan_v0 submit = {};
  require(timing::prepare_new_submit(fixture->timing_state, identity,
                                     &submit) == timing::kStatusOk &&
              timing::commit_new_submit(&fixture->timing_state, submit) ==
                  timing::kStatusOk,
          "create two live RequestControls");
  for (unsigned lane = 0; lane < 3; ++lane) {
    fixture->lane_owners[lane] = submit.owner_plan.lane_bindings[lane];
    fixture->private_owners[lane] =
        owner_control::make_private_frontier_owner(fixture->lane_owners[lane]);
    require(timing::allocate_target_operation(
                &fixture->timing_state, fixture->lane_owners[lane],
                &fixture->operation_seq[lane]) == timing::kStatusOk &&
                timing::begin_result_commit(
                    &fixture->timing_state, fixture->lane_owners[lane],
                    fixture->operation_seq[lane],
                    &fixture->commit_epoch[lane]) == timing::kStatusOk,
            "create live result commit");
  }

  target::config_v0 target_config = {};
  target_config.node_capacity = 2;
  target_config.node_reservation_width = 2;
  target_config.primitive_capacity = 1;
  target_config.primitive_reservation_width = 1;
  target_config.instance_capacity = 1;
  target_config.instance_reservation_width = 1;
  require(target::initialize(&fixture->target_state, target_config) ==
              target::kStatusOk,
          "initialize empty target queue");
}

void install_result(node_timing::state_v0 *state, const fixture_v0 &fixture,
                    unsigned result_slot, unsigned lane, uint64_t issue_age) {
  node_timing::result_commit_entry_v0 &entry =
      state->result_commits[result_slot];
  entry = node_timing::result_commit_entry_v0();
  entry.result_identity.owner = fixture.private_owners[lane];
  entry.result_identity.reservation_id = 100 + lane;
  entry.result_identity.target_operation_seq = fixture.operation_seq[lane];
  entry.result_identity.slot_generation = 1;
  entry.semantic_plan.owner = fixture.private_owners[lane];
  entry.semantic_plan.producer_operation_seq = fixture.operation_seq[lane];
  entry.semantic_plan.route_kind = result_semantic::kNodeRouteNoChild;
  entry.semantic_plan.valid = 1;
  entry.issue_age = issue_age;
  entry.commit_epoch = fixture.commit_epoch[lane];
  entry.operator_invocation_count = 1;
  entry.valid = 1;
}

struct sink_context {
  unsigned refused, calls;
};
node_timing::route_sink_result_kind accept(
    node_timing::committed_route_receipt_v0 *r, timing::state_v0 *, void *p) {
  auto &s = *static_cast<sink_context *>(p);
  ++s.calls;
  return s.refused & (1u << r->result_identity.owner.lane_id)
             ? node_timing::kRouteSinkBackpressure
             : node_timing::kRouteSinkAccepted;
}
bool held(const frontier::owner_binding_v0 &, uint32_t, uint64_t *, void *) {
  return false;
}
}  // namespace
int main() {
  for (unsigned refused = 0; refused < 8; ++refused) {
    fixture_v0 f{};
    initialize_fixture(&f);
    node_timing::config_v0 cfg{};
    cfg.node_unit_count = cfg.node_issue_width = 1;
    cfg.node_latency = 41;
    cfg.node_initiation_interval = 18;
    cfg.shared_backend_schedule = cfg.retain_final_payload =
        cfg.return_restore_latency = 1;
    cfg.operation_credit_capacity = cfg.pipeline_capacity =
        cfg.result_commit_capacity = cfg.result_commit_width = 3;
    node_timing::state_v0 state;
    require(node_timing::initialize(&state, cfg) == node_timing::kStatusOk,
            "init");
    for (unsigned j = 0; j < 3; ++j) {
      require(state.shared_schedule.reserve(0) == int(j),
              "reserve shared position");
      require(state.shared_schedule.accept_raw(j, 0) ==
                  rtcore::backend_v1::protocol_status::ok,
              "raw");
      require(state.shared_schedule.final_inputs(j, 0) ==
                  rtcore::backend_v1::protocol_status::ok,
              "inputs");
    }
    for (unsigned c = 0; c <= 150; ++c) {
      rtcore::backend_v1::node_schedule::events e;
      require(state.shared_schedule.tick(c, &e) ==
                  rtcore::backend_v1::protocol_status::ok,
              "tick");
    }
    for (unsigned j = 0; j < 3; ++j) {
      install_result(&state, f, j, j, 30 - j);
      state.final_payloads[j].prepared = 1;
    }
    sink_context context{refused, 0};
    node_timing::route_sink_v0 sink{};
    sink.accept = accept;
    sink.payload_captured = held;
    sink.context = &context;
    node_timing::cycle_result_v0 event{};
    require(node_timing::service_cycle(&state, &f.target_state, &f.timing_state,
                                       151, true, &sink,
                                       &event) == node_timing::kStatusOk,
            "first edge");
    require(context.calls == 3 && event.committed_route_count ==
                                      3 - unsigned(__builtin_popcount(refused)),
            "all three offered independently");
    for (unsigned j = 0; j < 3; ++j)
      require(bool(state.final_payloads[j].forwarded) == !(refused & (1u << j)),
              "ownership");
    context = {0, 0};
    require(node_timing::service_cycle(&state, &f.target_state, &f.timing_state,
                                       152, true, &sink,
                                       &event) == node_timing::kStatusOk,
            "retry edge");
    require(context.calls == unsigned(__builtin_popcount(refused)) &&
                event.committed_route_count == context.calls,
            "only refused retried");
    require(state.shared_schedule.occupied() == 3 &&
                state.total_operator_invocations == 0,
            "held storage, no numeric reexecution");
  }
  std::cout << "Node producer PASS: three shared holders, all eight refusal "
               "masks, no duplicate registration\n";
}
