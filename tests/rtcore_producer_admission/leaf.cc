#include <cstdlib>
#include <cstring>
#include <iostream>

#include "rtcore_v05_instance_timing_driver.h"
#include "rtcore_v05_primitive_timing_driver.h"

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

namespace p = rtcore::v05::primitive_timing;
struct sink_context {
  unsigned refused, calls;
};
p::result_sink_kind accept(p::completed_receipt_v0 *r, timing::state_v0 *,
                           void *o) {
  auto &s = *static_cast<sink_context *>(o);
  ++s.calls;
  return s.refused & (1u << r->operation_packet.owner.lane_id)
             ? p::kResultSinkBackpressure
             : p::kResultSinkAccepted;
}
bool held(const rtcore::v05::private_frontier::owner_binding_v0 &, uint32_t,
          uint64_t *, void *) {
  return false;
}
}  // namespace
int main() {
  for (unsigned kind : {unsigned(typed_node::kQuadPayloadKind),
                        unsigned(typed_node::kProceduralPayloadKind)})
    for (unsigned refused = 0; refused < 4; ++refused) {
      fixture_v0 f{};
      initialize_fixture(&f);
      p::config_v0 cfg{};
      cfg.primitive_unit_count = cfg.primitive_issue_width =
          cfg.primitive_batch_width = cfg.primitive_batch_interval = 1;
      cfg.elastic_pipeline = cfg.pipeline_capacity = 1;
      cfg.primitive_initiation_interval = 65;
      cfg.primitive_first_batch_latency = 63;
      cfg.physical_payload_kind = kind;
      cfg.post_capacity = 2;
      p::state_v0 state{};
      require(p::initialize(&state, cfg) == p::kStatusOk, "init");
      for (unsigned j = 0; j < 2; ++j) {
        auto &v = state.posts[j].value;
        v.valid = 1;
        v.issue_age = 30 - j;
        v.result_ready_cycle = 10;
        v.operator_invocation_count = 1;
        v.operation_packet.owner = f.private_owners[j];
        v.operation_packet.target_operation_seq = f.operation_seq[j];
        v.operation_packet.target_kind = target::kTargetPrimitive;
        v.operation_packet.operation_kind = target::kOperationFetchTarget;
        v.operation_packet.valid = 1;
        v.typed_result.status = rtcore::v05::typed_primitive::kStatusOk;
        v.typed_result.result_kind =
            rtcore::v05::typed_primitive::kRouteResultIntersectionBoundary;
        state.posts[j].ready_cycle = 10;
      }
      sink_context context{refused, 0};
      p::result_sink_v0 sink{};
      sink.accept = accept;
      sink.payload_captured = held;
      sink.context = &context;
      p::cycle_result_v0 event{};
      require(p::service_cycle(&state, &f.target_state, &f.timing_state, 20,
                               &sink, &event) == p::kStatusOk,
              "first edge");
      require(
          context.calls == 2 && event.captured_result_count ==
                                    2 - unsigned(__builtin_popcount(refused)),
          "both tried regardless of first refusal");
      context = {0, 0};
      require(p::service_cycle(&state, &f.target_state, &f.timing_state, 21,
                               &sink, &event) == p::kStatusOk,
              "retry edge");
      require(context.calls == unsigned(__builtin_popcount(refused)) &&
                  event.captured_result_count == context.calls,
              "only refused retried");
    }
  std::cout << "Leaf producers PASS: independent Triangle/Procedural posts, "
               "all refusal masks, no issue-width coupling\n";
}
