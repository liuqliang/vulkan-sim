#include "rtcore_custom_instance.h"
#include "rtcore_custom_compute.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>

namespace ti = rtcore::v05::typed_instance;
namespace i = rtcore::v05::instance_timing;
namespace t = rtcore::v05::timing_driver;
namespace q = rtcore::v05::fetch_target;
namespace o = rtcore::v05::request_owner;
namespace p = rtcore::v05::private_state_139;
namespace c = rtcore::custom_compute;
static void put(uint8_t *p, uint32_t x) {
  for (unsigned b = 0; b < 4; ++b) p[b] = x >> (8 * b);
}

static ti::enter_input_v0 make_input(unsigned lane) {
  ti::enter_input_v0 in{};
  in.profile_id = ti::kGenRtDerivedProfileId;
  in.current_level = ti::kLevelTlas;
  in.policy.cull_mask = 255;
  in.world_ray.origin[0] = .25f;
  in.world_ray.origin[1] = .25f;
  in.world_ray.origin[2] = -1.f;
  in.world_ray.direction[2] = lane ? 3.f : 1.f;
  in.world_ray.t_max = 16.f;
  // Poison unused input inverse; Custom consumes O/D, then produces raw SFU.
  for (auto &v : in.world_ray.inverse_direction) v = -123.f;
  uint8_t raw[128]{};
  put(raw, 0xff000001);
  put(raw + 8, 0x4080);
  put(raw + 64, 0x10000);
  for (unsigned a = 0; a < 3; ++a) {
    put(raw + 16 + 4 * (a * 3 + a), 0x3f800000);
    put(raw + 80 + 4 * (a * 3 + a), 0x3f800000);
  }
  put(raw + 52, 0x3e000000); // forward b.x=1/8, Q(O-b). Old inverse column=0.
  assert(ti::make_raw_instance_payload(raw, &in.raw_instance));
  auto &ref = in.instance_blas_reference;
  ref.tlas_object_id = 1; ref.tlas_generation = ref.tlas_build_generation = 1;
  ref.instance_metadata_reference = 0x4080;
  ref.blas_object_id = 2; ref.blas_generation = 3; ref.valid = 1;
  auto &tlas = in.tlas_decode_context;
  tlas.bvh_format_profile_id = in.profile_id;
  tlas.as_object.object_id = 1; tlas.as_object.generation = 1; tlas.as_object.as_type = 1;
  tlas.device_base = 0x4000; tlas.device_range_bytes = 4096;
  auto &blas = in.blas_decode_context;
  blas.bvh_format_profile_id = in.profile_id;
  blas.as_object.object_id = 2; blas.as_object.generation = 3; blas.as_object.as_type = 2;
  blas.device_base = 0x10000; blas.device_range_bytes = 4096;
  auto &root = in.blas_root_descriptor;
  root.object_id = 2; root.object_generation = 3; root.build_generation = 4;
  root.root_payload_offset = 64; root.bvh_format_profile_id = in.profile_id;
  root.payload_format_id = 1; root.as_type = 2; root.valid = 1;
  return in;
}

struct fixture {
  bool domains = false;
  t::state_v0 timing{};
  q::engine_state_v0 queue{};
  i::state_v0 instance{};
  ti::enter_input_v0 inputs[2];
  i::enter_evaluation_v1 expected[2]{};
  rtcore::v05::private_frontier::owner_binding_v0 owners[2]{};
  uint32_t operations[2]{};
  uint64_t cycle = 0, captured_cycle = 0, private_due = 0;
  bool captured = false;
  unsigned evaluations = 0, callbacks = 0, accepted = 0;
};
static i::result_sink_kind prepare(const q::operation_packet_v0 *packet,
                                  ti::enter_input_v0 *out, void *opaque) {
  auto &f = *static_cast<fixture *>(opaque);
  if (packet->operation_kind == q::kOperationInstanceReturn) {
    if (!f.private_due) { f.private_due=f.cycle+5; return i::kResultSinkBackpressure; }
    assert(f.instance.preparing_reservation_id==packet->reservation_id);
    assert(!i::active_pipeline_count(f.instance));
    if (f.cycle<f.private_due) return i::kResultSinkBackpressure;
  }
  *out = f.inputs[packet->owner.lane_id];
  if (!f.domains) assert(!std::memcmp(packet->raw_payload, out->raw_instance.raw_bytes, 128));
  return i::kResultSinkAccepted;
}
static bool evaluate(const ti::enter_input_v0 &in, i::enter_evaluation_v1 *out, void *opaque) {
  ++static_cast<fixture *>(opaque)->evaluations;
  return static_cast<fixture *>(opaque)->domains ? c::evaluate_instance_prepare(in, out, nullptr) : c::evaluate_instance_enter(in, out, nullptr);
}
static i::result_sink_kind accept(i::completed_enter_receipt_v0 *receipt,
                                 t::state_v0 *, void *opaque) {
  auto &f = *static_cast<fixture *>(opaque);
  ++f.callbacks;
  const unsigned lane = receipt->operation_packet.owner.lane_id;
  const auto &expected = f.expected[lane];
  assert(receipt->result_ready_cycle - receipt->issue_cycle == expected.latency);
  assert(!std::memcmp(&receipt->typed_result, &expected.result, sizeof(expected.result)));
  assert(receipt->prepared_valid && !std::memcmp(&receipt->prepared, &expected.prepared, 9));
  assert(receipt->capture_cycle > receipt->result_ready_cycle);
  // Repeated refusal must not repeat numeric work or mutate the result.
  if (f.callbacks < 5) return i::kResultSinkBackpressure;
  p::image_v1 image{};
  std::memcpy(image.ray, receipt->typed_result.object_ray.origin, 12);
  std::memcpy(image.ray + 12, receipt->typed_result.object_ray.direction, 12);
  std::memcpy(image.ray + 24, receipt->typed_result.object_ray.inverse_direction, 12);
  uint8_t slot = 255;
  assert(i::store_private_result(&f.instance, receipt->operation_packet.owner,
      receipt->producer_operation_seq, image, &slot, &receipt->prepared));
  ++f.accepted;
  return i::kResultSinkAccepted;
}
static bool captured(const rtcore::v05::private_frontier::owner_binding_v0 &,
                     uint32_t, uint64_t *cycle, void *opaque) {
  auto &f = *static_cast<fixture *>(opaque);
  *cycle = f.captured_cycle;
  return f.captured;
}

static void run(bool domains) {
  auto f = std::unique_ptr<fixture>(new fixture{});
  f->domains = domains;
  t::initialize(&f->timing);
  o::warp_identity_v0 identity{3, 0x92, 2, 3};
  t::new_submit_plan_v0 submit{};
  assert(t::prepare_new_submit(f->timing, identity, &submit) == t::kStatusOk);
  assert(t::commit_new_submit(&f->timing, submit) == t::kStatusOk);
  q::config_v0 qc{};
  qc.node_capacity = qc.primitive_capacity = 1;
  qc.node_reservation_width = qc.primitive_reservation_width = qc.instance_reservation_width = 1;
  qc.instance_capacity = 8;
  assert(q::initialize(&f->queue, qc) == q::kStatusOk);
  auto ic = i::candidate_profile_config();
  ic.instance_unit_count = ic.instance_issue_width = ic.pipeline_capacity = ic.post_capacity = 1;
  ic.instance_initiation_interval = 1; ic.custom_compute = 1;
  assert(i::initialize(&f->instance, ic) == i::kStatusOk);
  auto invalid = ic; invalid.pipeline_capacity = 2;
  i::state_v0 rejected{};
  assert(i::initialize(&rejected, invalid) == i::kStatusInvalidConfiguration);
  for (unsigned lane = 0; lane < 2; ++lane) {
    f->inputs[lane] = make_input(lane);
    assert(evaluate(f->inputs[lane], &f->expected[lane], f.get()));
    --f->evaluations;
    assert(f->expected[lane].latency > 4 && f->expected[lane].prepared_valid);
    assert(f->expected[lane].result.object_ray.origin[0] == (domains ? .25f : .125f));
    if (!domains) assert(f->expected[lane].result.root_fetch.encoded_reference == 64);
    assert(ti::execute_enter(f->inputs[lane]).status == ti::kStatusInvalidRay);
    const auto owner = submit.owner_plan.lane_bindings[lane];
    f->owners[lane] = o::make_private_frontier_owner(owner);
    assert(t::allocate_target_operation(&f->timing, owner, &f->operations[lane]) == t::kStatusOk);
    q::reservation_input_v0 input{};
    input.owner = f->owners[lane]; input.target_operation_seq = f->operations[lane];
    input.target_kind = q::kTargetInstance; input.raw_payload_bytes = 128;
    input.raw_payload_base_address = 0x4080;
    input.required_operand_mask = q::kOperandTargetReferenceValid | q::kOperandRawPayloadValid |
        q::kOperandMutableRayValid | q::kOperandRayPolicyValid | q::kOperandDecodeContextValid |
        q::kOperandCommittedHitValid;
    auto &ref = input.target_reference;
    ref.payload_offset = 128; ref.payload_byte_count = 128;
    ref.payload_kind = rtcore::v05::typed_node::kInstancePayloadKind;
    ref.level = rtcore::v05::typed_node::kLevelTlas;
    ref.source_kind = q::kTargetReferenceSelectedFetchCompatibilityAdapter;
    ref.proxy_delegated = 1; ref.build_generation = 1;
    q::reservation_receipt_v0 reserved{};
    if (domains) {
      input.raw_payload_bytes = 64;
      input.required_operand_mask = q::kOperandTargetReferenceValid | q::kOperandRawPayloadValid;
      assert(q::try_reserve_instance_domain(&f->queue, input, lane ? q::kOperationInstanceReturn : q::kOperationInstanceInitialize,
          lane, &reserved) == q::kStatusOk);
      if (!lane) f->queue.instance_slots[reserved.slot_index].metadata.context_install_pending = 1;
      assert(q::fill_raw_payload(&f->queue, reserved, f->inputs[lane].raw_instance.raw_bytes, 64) == q::kStatusOk);
      if (!lane) {
        q::operation_packet_v0 blocked{};
        assert(q::peek_ready_operation_kind(f->queue,q::kTargetInstance,q::kOperationInstanceInitialize,&blocked) != q::kStatusOk);
        assert(q::complete_context_install(&f->queue,f->owners[lane].private_slot_id) == q::kStatusOk);
        assert(q::peek_ready_operation_kind(f->queue,q::kTargetInstance,q::kOperationInstanceInitialize,&blocked) == q::kStatusOk);
      }
      if (lane) {
        q::operation_packet_v0 blocked{};
        assert(q::peek_ready_operation_kind(f->queue, q::kTargetInstance, q::kOperationInstanceReturn, &blocked) == q::kStatusOk); // B-ready work selects compute before Private.
      }
      continue;
    }
    assert(q::try_reserve(&f->queue, input, lane, &reserved) == q::kStatusOk);
    assert(q::configure_private139_target_slot(&f->queue, reserved,
        f->inputs[lane].tlas_decode_context, &reserved) == q::kStatusOk);
    assert(q::require_private139_read(&f->queue, reserved) == q::kStatusOk);
    assert(q::fill_raw_payload(&f->queue, reserved, f->inputs[lane].raw_instance.raw_bytes, 128) == q::kStatusOk);
    rtcore::v05::private_frontier::root_private_operands_v0 operands{};
    rtcore::v05::private_frontier::instance_shader_projection_v0 projection{};
    rtcore::v05::typed_node::ray_policy_v0 policy{};
    assert(q::fill_private139_target_projection(&f->queue, reserved, operands, projection, policy) == q::kStatusOk);
    assert(q::complete_private139_read(&f->queue, reserved) == q::kStatusOk);
  }
  i::result_sink_v0 sink{};
  sink.context = f.get(); sink.prepare_enter = prepare; sink.accept_enter = accept;
  sink.prepare_domain = prepare; sink.accept_domain = accept; sink.evaluate_domain = evaluate;
  sink.payload_captured = captured; sink.evaluate_enter = evaluate;
  sink.hold_enter_offer = domains;
  unsigned handoffs = 0;
  uint64_t first_due = 0, second_due = 0;
  for (f->cycle = 2; f->cycle < 400; ++f->cycle) {
    i::cycle_result_v0 result{};
    assert(i::service_cycle(&f->instance, &f->queue, &f->timing, f->cycle, &sink, &result) == i::kStatusOk);
    if (result.issued_count) {
      assert(f->instance.pipeline[0].prepared_valid);
      if (f->evaluations == 1) first_due = f->instance.pipeline[0].result_ready_cycle;
      else {
        second_due = f->instance.pipeline[0].result_ready_cycle;
        if(domains) assert(f->cycle==f->private_due);
      }
    }
    if (f->cycle < first_due) assert(!i::active_post_count(f->instance));
    if (second_due && f->cycle >= second_due && !handoffs) {
      assert(i::active_pipeline_count(f->instance) == 1);
      assert(f->instance.total_post_blocked_cycles > 0);
      if (f->cycle >= second_due + 9) {
        assert(i::capture_private_result(&f->instance, 0, f->owners[0], f->operations[0]));
        f->captured = true; f->captured_cycle = f->cycle; ++handoffs;
      }
    } else if (handoffs == 1 && f->accepted == 2) {
      assert(i::capture_private_result(&f->instance, 0, f->owners[1], f->operations[1]));
      f->captured_cycle = f->cycle; ++handoffs;
    }
    if (handoffs == 2 && !i::active_post_count(f->instance) && !i::active_pipeline_count(f->instance)) break;
  }
  assert(f->cycle < 400 && f->evaluations == 2 && f->accepted == 2);
  assert(!q::ready_slot_count(f->queue, q::kTargetInstance));
  assert(f->instance.total_post_handoffs == 2 && f->instance.total_post_releases == 2);
  assert(!f->instance.compute_events.calendar.live && !f->instance.post_events.calendar.live);
  // Culled and malformed work do not fabricate a prepared companion.
  auto culled = make_input(0); culled.policy.cull_mask = 0;
  i::enter_evaluation_v1 e{};
  assert(c::evaluate_instance_enter(culled, &e, nullptr) && e.latency == 1 && !e.prepared_valid);
  auto bad = make_input(0); bad.blas_root_descriptor.valid = 0;
  assert(!c::evaluate_instance_enter(bad, &e, nullptr));
  std::printf("CUSTOM_INSTANCE_DRIVER_PASS domains=%u owners=2 compute_calls=2 post_handoffs=2 post_releases=2 latency=%llu,%llu blocked=%llu\n",
      unsigned(domains), (unsigned long long)f->expected[0].latency, (unsigned long long)f->expected[1].latency,
      (unsigned long long)f->instance.total_post_blocked_cycles);
}

int main() { run(false); run(true); }
