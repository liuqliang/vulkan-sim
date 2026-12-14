#include <cstdlib>
#include <cstring>
#include <iostream>

#include "rtcore_v05_instance_timing_driver.h"

namespace instance_timing = rtcore::v05::instance_timing;
namespace owner_control = rtcore::v05::request_owner;
namespace target = rtcore::v05::fetch_target;
namespace timing = rtcore::v05::timing_driver;
namespace typed_instance = rtcore::v05::typed_instance;
namespace typed_node = rtcore::v05::typed_node;

namespace {

void require(bool condition, const char *message) {
  if (condition) return;
  std::cerr << "FAIL: " << message << "\n";
  std::exit(1);
}

struct fixture_v0 {
  timing::state_v0 timing_state;
  target::engine_state_v0 target_state;
  instance_timing::state_v0 instance_state;
  owner_control::lane_binding_v0 lane_owners[2];
  rtcore::v05::private_frontier::owner_binding_v0 private_owners[2];
  uint32_t operation_seq[2];
};

void initialize_fixture(fixture_v0 *fixture) {
  require(fixture != NULL, "fixture exists");
  *fixture = fixture_v0();
  timing::initialize(&fixture->timing_state);
  owner_control::warp_identity_v0 identity = {};
  identity.owner_hw_sid = 3;
  identity.warp_uid = 0x92;
  identity.warp_id = 2;
  identity.active_mask = 0x3;
  timing::new_submit_plan_v0 submit = {};
  require(timing::prepare_new_submit(fixture->timing_state, identity,
                                     &submit) == timing::kStatusOk &&
              timing::commit_new_submit(&fixture->timing_state, submit) ==
                  timing::kStatusOk,
          "create two live RequestControls");
  for (unsigned lane = 0; lane < 2; ++lane) {
    fixture->lane_owners[lane] = submit.owner_plan.lane_bindings[lane];
    fixture->private_owners[lane] =
        owner_control::make_private_frontier_owner(fixture->lane_owners[lane]);
    require(timing::allocate_target_operation(
                &fixture->timing_state, fixture->lane_owners[lane],
                &fixture->operation_seq[lane]) == timing::kStatusOk,
            "allocate live Instance target operation");
  }

  target::config_v0 target_config = {};
  target_config.node_capacity = 1;
  target_config.node_reservation_width = 1;
  target_config.primitive_capacity = 1;
  target_config.primitive_reservation_width = 1;
  target_config.instance_capacity = 2;
  target_config.instance_reservation_width = 1;
  require(target::initialize(&fixture->target_state, target_config) ==
              target::kStatusOk,
          "initialize empty target queue");

  instance_timing::config_v0 instance_config = {};
  instance_config.instance_unit_count = 1;
  instance_config.instance_latency = 4;
  instance_config.instance_initiation_interval = 1;
  instance_config.instance_issue_width = 1;
  instance_config.pipeline_capacity = 4;
  require(
      instance_timing::initialize(&fixture->instance_state, instance_config) ==
          instance_timing::kStatusOk,
      "initialize Instance timing driver");
}

void install_enter_result(instance_timing::state_v0 *state,
                          const fixture_v0 &fixture, unsigned pipeline_slot,
                          unsigned lane, uint64_t issue_age) {
  instance_timing::pipeline_entry_v0 &entry = state->pipeline[pipeline_slot];
  entry = instance_timing::pipeline_entry_v0();
  entry.operation_packet.owner = fixture.private_owners[lane];
  entry.operation_packet.target_reference.payload_byte_count =
      target::kInstanceRawPayloadBytes;
  entry.operation_packet.target_reference.payload_kind =
      typed_node::kInstancePayloadKind;
  entry.operation_packet.target_reference.level = typed_node::kLevelTlas;
  entry.operation_packet.target_reference.source_kind =
      target::kTargetReferenceSelectedFetchCompatibilityAdapter;
  entry.operation_packet.target_reference.proxy_delegated = 1;
  entry.operation_packet.raw_payload_base_address =
      UINT64_C(0x1000) + lane * UINT64_C(0x1000);
  entry.operation_packet.reservation_age = issue_age;
  entry.operation_packet.reservation_id = 100 + lane;
  entry.operation_packet.target_operation_seq = fixture.operation_seq[lane];
  entry.operation_packet.raw_payload_bytes = target::kInstanceRawPayloadBytes;
  entry.operation_packet.slot_generation = 1;
  entry.operation_packet.target_kind = target::kTargetInstance;
  entry.operation_packet.operation_kind = target::kOperationFetchTarget;
  entry.operation_packet.valid = 1;
  entry.enter_result.status = typed_instance::kStatusOk;
  entry.enter_result.result_kind = typed_instance::kEnterResultCulled;
  entry.issue_age = issue_age;
  entry.issue_cycle = 5;
  entry.result_ready_cycle = 10;
  entry.valid = 1;
  entry.unit_index = 0;
  entry.operator_invocation_count = 1;
}

struct sink_context {
  unsigned refused, calls;
};
instance_timing::result_sink_kind accept(
    instance_timing::completed_enter_receipt_v0 *r, timing::state_v0 *,
    void *p) {
  auto &s = *static_cast<sink_context *>(p);
  require(r->target_operation_seq == 0 && r->commit_epoch != 0,
          "culled instance commits without reserving a BLAS");
  ++s.calls;
  return s.refused & (1u << r->operation_packet.owner.lane_id)
             ? instance_timing::kResultSinkBackpressure
             : instance_timing::kResultSinkAccepted;
}
bool held(const rtcore::v05::private_frontier::owner_binding_v0 &, uint32_t,
          uint64_t *, void *) {
  return false;
}
}  // namespace
int main() {
  for (unsigned refused = 0; refused < 4; ++refused) {
    fixture_v0 f{};
    initialize_fixture(&f);
    auto &state = f.instance_state;
    auto cfg = state.config;
    cfg.post_capacity = 2;
    cfg.pipeline_capacity = 1;
    require(
        instance_timing::initialize(&state, cfg) == instance_timing::kStatusOk,
        "posts config");
    for (unsigned j = 0; j < 2; ++j) {
      install_enter_result(&state, f, 0, j, 30 - j);
      state.posts[j].value = state.pipeline[0];
      state.posts[j].ready_cycle = 10;
      state.pipeline[0] = {};
    }
    sink_context context{refused, 0};
    instance_timing::result_sink_v0 sink{};
    sink.accept_enter = accept;
    sink.payload_captured = held;
    sink.context = &context;
    instance_timing::cycle_result_v0 event{};
    require(instance_timing::service_cycle(
                &state, &f.target_state, &f.timing_state, 20, &sink, &event) ==
                instance_timing::kStatusOk,
            "first edge");
    require(context.calls == 2 && event.captured_result_count ==
                                      2 - unsigned(__builtin_popcount(refused)),
            "both offered with compute width one");
    context = {0, 0};
    require(instance_timing::service_cycle(
                &state, &f.target_state, &f.timing_state, 21, &sink, &event) ==
                instance_timing::kStatusOk,
            "retry");
    require(context.calls == unsigned(__builtin_popcount(refused)) &&
                event.captured_result_count == context.calls,
            "retry only refused");
  }
  std::cout << "Instance producer PASS: two supported post positions "
               "independent of compute width; all refusal masks\n";
}
