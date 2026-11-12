#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include "rtcore_custom_triangle.h"
#include "rtcore_simplified_pipeline.h"
#include "rtcore_v05_canonical_ray.h"
#include "rtcore_v05_primitive_timing_driver.h"
namespace p = rtcore::v05::primitive_timing;
namespace q = rtcore::v05::fetch_target;
namespace t = rtcore::v05::timing_driver;
namespace o = rtcore::v05::request_owner;
namespace n = rtcore::v05::typed_node;
namespace c = rtcore::custom_compute;
using owner = rtcore::v05::private_frontier::owner_binding_v0;
static void word(uint8_t* p, uint32_t x) { std::memcpy(p, &x, 4); }
struct fixture {
  p::state_v0 driver{};
  q::engine_state_v0 target{};
  t::state_v0 control{};
  t::new_submit_plan_v0 plan{};
  unsigned cycle = 0, evaluations = 0, next = 0, accepted = 0, rejected = 0;
  unsigned count = 12, latency = 7;
  unsigned wrong_fields = 0, reused_posts = 0;
  bool private_mode = false;
  uint64_t forwarded[32]{};
  bool captured[32]{};
  owner owners[32]{};
  uint32_t operations[32]{};
  q::reservation_receipt_v0 reserved{};
  bool awaiting = false;
  uint64_t due = 0;
  std::vector<uint64_t> issue_times;
  std::vector<unsigned> issued_lanes;
};
static bool evaluate(const q::operation_packet_v0& packet,
                     const rtcore::v05::typed_primitive::route_input_v0& input,
                     rtcore::v05::typed_primitive::route_result_v0* result,
                     uint64_t* latency, void* opaque) {
  auto& f = *static_cast<fixture*>(opaque);
  c::triangle_evaluation e{};
  assert(c::evaluate_triangle(input, &e));
  assert(e.latency == f.latency);
  assert(e.result.triangle_hit.hit_t_bits == [](float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
  }(1.f + packet.owner.lane_id));
  *result = e.result;
  *latency = e.latency;
  f.issued_lanes.push_back(packet.owner.lane_id);
  ++f.evaluations;
  return true;
}
static p::result_sink_kind accept(p::completed_receipt_v0* r, t::state_v0*,
                                  void* opaque) {
  auto& f = *static_cast<fixture*>(opaque);
  unsigned lane = r->operation_packet.owner.lane_id;
  // Target arbitration may reorder ready requests; compute must preserve
  // the actual admission order, independently of reused array indices.
  assert(lane == f.issued_lanes.at(f.accepted));
  assert(r->issue_age == f.accepted + 1);
  assert(r->operator_invocation_count == 1);
  if (f.cycle < 25) {
    ++f.rejected;
    return p::kResultSinkBackpressure;
  }
  assert(r->capture_cycle >= r->issue_cycle + f.latency);
  uint8_t fragments[2][32];
  std::memset(fragments[0], int(lane + 11), 32);
  std::memset(fragments[1], int(lane + 37), 32);
  rtcore::v05::private_state_139::image_v1 image{};
  image.ray[0] = uint8_t(lane + 1);
  uint8_t slot = 255;
  assert(p::store_final_result(&f.driver, f.owners[lane], f.operations[lane],
                               &image, fragments, 2, &slot));
  assert(slot == 0);
  assert(!p::capture_private_result(&f.driver, 0, f.owners[lane],
                                    f.operations[lane]));  // not forwarded yet
  assert(!p::store_final_result(&f.driver, f.owners[lane], f.operations[lane],
                                &image, fragments, 2, &slot));
  f.forwarded[lane] = f.cycle;
  ++f.accepted;
  return p::kResultSinkAccepted;
}
static bool captured(const owner& owner, uint32_t seq, uint64_t* last,
                     void* opaque) {
  auto& f = *static_cast<fixture*>(opaque);
  const unsigned lane = owner.lane_id;
  assert(seq == f.operations[lane]);
  *last = f.forwarded[lane] + 6;
  return f.captured[lane];
}
static void capture(fixture& f) {
  for (unsigned lane = 0; lane < f.count; ++lane) {
    if (!f.forwarded[lane] || f.captured[lane]) continue;
    // Probe while both carriers are still valid: a rejection must not be
    // explained by an already consumed/empty slot, and must not mutate it.
    if (f.cycle == f.forwarded[lane] + 1) {
      auto reject = [&](const owner& bad, uint32_t seq) {
        const auto before = f.driver.posts[0];
        const auto pc = f.driver.total_private_captured;
        const auto mc = f.driver.total_memory_captured;
        assert(!p::private_result(f.driver, 0, bad, seq));
        assert(!p::memory_result(f.driver, 0, bad, seq, 0));
        assert(!p::memory_result(f.driver, 0, bad, seq, 1));
        assert(!p::capture_private_result(&f.driver, 0, bad, seq));
        assert(!p::capture_memory_result(&f.driver, 0, bad, seq, 0));
        assert(!p::capture_memory_result(&f.driver, 0, bad, seq, 1));
        assert(f.driver.total_private_captured == pc &&
               f.driver.total_memory_captured == mc);
        const auto& after = f.driver.posts[0];
        assert(after.memory_pending_mask == before.memory_pending_mask &&
               after.private_result_valid == before.private_result_valid &&
               after.forwarded == before.forwarded);
        assert(!std::memcmp(after.memory_result, before.memory_result,
                            sizeof(after.memory_result)));
        assert(!std::memcmp(&after.private_result, &before.private_result,
                            sizeof(after.private_result)));
      };
      // Each component must be checked independently; do not change multiple
      // fields together or an unrelated match could hide a missing check.
      for (unsigned field = 0; field != 7; ++field) {
        auto bad = f.owners[lane];
        auto seq = f.operations[lane];
        switch (field) {
          case 0: bad.owner_hw_sid ^= 1; break;
          case 1: bad.request_identity ^= 1; break;
          case 2: bad.generation ^= 1; break;
          case 3: bad.resident_warp_id ^= 1; break;
          case 4: bad.private_slot_id ^= 1; break;
          case 5: bad.lane_id ^= 1; break;
          case 6: ++seq; break;
        }
        reject(bad, seq);
        ++f.wrong_fields;
      }
      // Slot zero is NOW occupied by a newer result. Replay the previous
      // owner's old response against that live slot, not just after drain.
      if (f.accepted > 1) {
        const unsigned old_lane = f.issued_lanes.at(f.accepted - 2);
        assert(f.captured[old_lane] && old_lane != lane);
        reject(f.owners[old_lane], f.operations[old_lane]);
        ++f.reused_posts;
      }
      assert(p::private_result(f.driver, 0, f.owners[lane], f.operations[lane]));
      assert(p::memory_result(f.driver, 0, f.owners[lane], f.operations[lane], 0));
      assert(p::memory_result(f.driver, 0, f.owners[lane], f.operations[lane], 1));
      std::printf("OWNER_REJECTION cycle=%u lane=%u post=0 fields=7 reused=%u\n",
                  f.cycle, lane, f.accepted > 1);
    }
    if (f.cycle == f.forwarded[lane] + 2) {
      auto data =
          p::memory_result(f.driver, 0, f.owners[lane], f.operations[lane], 1);
      assert(data && data[31] == lane + 37);
      assert(p::capture_memory_result(&f.driver, 0, f.owners[lane],
                                      f.operations[lane], 1));
      assert(!p::capture_memory_result(&f.driver, 0, f.owners[lane],
                                       f.operations[lane], 1));
    }
    if (f.cycle == f.forwarded[lane] + 4) {
      auto data =
          p::private_result(f.driver, 0, f.owners[lane], f.operations[lane]);
      assert(data && data->ray[0] == lane + 1);
      assert(p::capture_private_result(&f.driver, 0, f.owners[lane],
                                       f.operations[lane]));
      assert(!p::capture_private_result(&f.driver, 0, f.owners[lane],
                                        f.operations[lane]));
    }
    if (f.cycle == f.forwarded[lane] + 6) {
      auto data =
          p::memory_result(f.driver, 0, f.owners[lane], f.operations[lane], 0);
      assert(data && data[0] == lane + 11);
      assert(p::capture_memory_result(&f.driver, 0, f.owners[lane],
                                      f.operations[lane], 0));
      f.captured[lane] = true;
      std::printf("PAYLOAD_CAPTURE cycle=%u lane=%u post=0\n", f.cycle, lane);
    }
  }
}
static void enqueue(fixture& f, unsigned lane, bool delayed) {
  q::reservation_input_v0 in{};
  in.owner =
      o::make_private_frontier_owner(f.plan.owner_plan.lane_bindings[lane]);
  f.owners[lane] = in.owner;
  assert(t::allocate_target_operation(
             &f.control, f.plan.owner_plan.lane_bindings[lane],
             &in.target_operation_seq) == t::kStatusOk);
  f.operations[lane] = in.target_operation_seq;
  in.target_kind = q::kTargetPrimitive;
  in.raw_payload_base_address = 0x8100 + lane * 64;
  in.raw_payload_bytes = 64;
  in.target_reference.payload_kind = n::kQuadPayloadKind;
  in.target_reference.payload_byte_count = 64;
  in.target_reference.level = n::kLevelBlas;
  in.target_reference.source_kind =
      q::kTargetReferenceSelectedFetchCompatibilityAdapter;
  in.target_reference.proxy_delegated = 1;
  in.required_operand_mask = q::kOperandTargetReferenceValid |
                             q::kOperandRawPayloadValid |
                             q::kOperandRayPolicyValid;
  if (delayed)
    in.required_operand_mask |= q::kOperandMutableRayValid |
        q::kOperandDecodeContextValid | q::kOperandCommittedHitValid |
        q::kOperandCurrentInstanceValid;
  in.forwarded_operand_mask = q::kOperandRayPolicyValid;
  in.forwarded_ray_policy.cull_mask = 255;
  q::reservation_receipt_v0 rec{};
  assert(q::try_reserve(&f.target, in, f.cycle, &rec) == q::kStatusOk);
  auto& m = f.target.primitive_slots[rec.slot_index].metadata;
  auto& operands = m.private_state_384_root_projection;
  auto& ray = operands.mutable_ray;
  ray.origin[0] = ray.origin[1] = .25f;
  ray.origin[2] = -1.f - lane;
  ray.direction[2] = 1;
  ray.t_max = 100;
  for (unsigned i = 0; i < 3; ++i)
    ray.inverse_direction[i] =
        rtcore::v05::canonical_ray::inverse_direction(ray.direction[i]);
  auto& as = operands.decode_context;
  as.bvh_format_profile_id =
      rtcore::v05::typed_primitive::kGenRtDerivedProfileId;
  as.as_object.object_id = 0x77;
  as.as_object.generation = 3;
  as.as_object.as_type = rtcore::v05::typed_blas::kAsTypeBlas;
  as.device_base = 0x8000;
  as.device_range_bytes = 0x1000;
  m.private_state_384_current_instance_projection.instance_metadata_ref =
      0x1400;
  if (delayed) {
    // Production API reserves a bounded compute credit BEFORE Private returns.
    auto saved = operands;
    auto projection = m.private_state_384_current_instance_projection;
    assert(q::configure_private139_target_slot(&f.target, rec, as, &rec) ==
           q::kStatusOk);
    assert(q::require_private139_read(&f.target, rec) == q::kStatusOk);
    assert(q::fill_private139_target_projection(
               &f.target, rec, saved, projection, in.forwarded_ray_policy) ==
           q::kStatusOk);
    f.reserved = rec;
    f.awaiting = true;
  }
  uint8_t raw[64]{};
  word(raw, 7u | (0xffu << 24));
  word(raw + 4, 9u | (1u << 30));
  word(raw + 8, lane + 17);
  word(raw + 12, 1u << 22);
  const float vertices[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 0}};
  std::memcpy(raw + 16, vertices, sizeof(vertices));
  assert(q::fill_raw_payload(&f.target, rec, raw, 64) == q::kStatusOk);
}
static void run(bool private_mode) {
  auto f = std::unique_ptr<fixture>(new fixture);
  f->private_mode = private_mode;
  t::initialize(&f->control);
  o::warp_identity_v0 id{};
  id.owner_hw_sid = 3;
  id.warp_uid = 10;
  id.warp_id = 1;
  id.active_mask = (1u << f->count) - 1;
  assert(t::prepare_new_submit(f->control, id, &f->plan) == t::kStatusOk);
  assert(t::commit_new_submit(&f->control, f->plan) == t::kStatusOk);
  q::config_v0 qc{};
  qc.node_capacity = qc.node_reservation_width = qc.instance_capacity =
      qc.instance_reservation_width = 1;
  qc.primitive_capacity = 16;
  qc.primitive_reservation_width = 1;
  qc.triangle_capacity = qc.procedural_capacity = 8;
  assert(q::initialize(&f->target, qc) == q::kStatusOk);
  auto cfg = p::candidate_profile_config();
  cfg.custom_compute = 1;
  cfg.post_capacity = 1;
  cfg.physical_payload_kind = n::kQuadPayloadKind;
  assert(p::configure_full_pipeline(&cfg, f->latency));
  assert(p::initialize(&f->driver, cfg) == p::kStatusOk);
  auto bad = cfg;
  bad.full_pipeline = 0;
  auto dummy = std::unique_ptr<p::state_v0>(new p::state_v0);
  assert(p::initialize(dummy.get(), bad) == p::kStatusInvalidConfiguration);
  bad = cfg;
  bad.pipeline_capacity = 6;
  assert(p::initialize(dummy.get(), bad) == p::kStatusInvalidConfiguration);
  assert(!p::configure_full_pipeline(&bad, 65));
  p::result_sink_v0 sink{};
  sink.context = f.get();
  sink.evaluate = evaluate;
  sink.accept = accept;
  sink.payload_captured = captured;
  c::simplified_pipeline stages(c::kind::triangle, f->latency);
  bool peak = false, cancelled = false;
  unsigned reserved_waits = 0;
  for (f->cycle = 0; f->cycle < 500; ++f->cycle) {
    capture(*f);
    if (private_mode) {
      if (!f->awaiting && f->next < f->count) {
        enqueue(*f, f->next++, true);
      }
      if (f->awaiting && !f->due) {
        uint8_t unit = 255;
        if (p::reserve_private139_input(&f->driver, f->reserved.reservation_id,
                                        f->reserved.target_operation_seq, 0,
                                        &unit, f->cycle)) {
          assert(unit == 0);
          if (!cancelled) {
            assert(p::cancel_private139_input(
                &f->driver, f->reserved.reservation_id,
                f->reserved.target_operation_seq, 0, unit));
            assert(!p::cancel_private139_input(
                &f->driver, f->reserved.reservation_id,
                f->reserved.target_operation_seq, 0, unit));
            cancelled = true;
            assert(p::reserve_private139_input(
                &f->driver, f->reserved.reservation_id,
                f->reserved.target_operation_seq, 0, &unit, f->cycle));
          }
          f->due = f->cycle + 2;
          assert(p::commit_private139_input(
              &f->driver, f->reserved.reservation_id,
              f->reserved.target_operation_seq, f->due, unit));
          assert(!p::commit_private139_input(
              &f->driver, f->reserved.reservation_id,
              f->reserved.target_operation_seq, f->due, unit));
          assert(q::configure_private139_input_reservation(
                     &f->target, f->reserved, unit, 1, f->due) == q::kStatusOk);
        } else
          ++reserved_waits;
      }
      if (f->awaiting && f->due == f->cycle) {
        assert(q::complete_private139_read(&f->target, f->reserved) ==
               q::kStatusOk);
        f->awaiting = false;
        f->due = 0;
      }
    } else
      if (f->next < f->count &&
             q::active_slot_count(f->target, q::kTargetPrimitive) < 8)
        enqueue(*f, f->next++, false);
    const uint64_t handoffs_before = f->driver.total_post_handoffs;
    p::cycle_result_v0 result{};
    auto status = p::service_cycle(&f->driver, &f->target, &f->control,
                                   f->cycle, &sink, &result);
    if (status != p::kStatusOk) {
      std::fprintf(stderr, "cycle=%u mode=%d status=%s\n", f->cycle,
                   private_mode, p::status_name(status));
      std::abort();
    }
    if (result.issued_count) {
      f->issue_times.push_back(f->cycle);
      std::printf("TRIANGLE_ISSUE cycle=%u lane=%u\n", f->cycle, f->issued_lanes.back());
    }
    c::request probe{};
    if (result.issued_count) probe.tag = f->issued_lanes.back() + 1;
    const bool handoff = f->driver.total_post_handoffs != handoffs_before;
    const auto edge = stages.step(result.issued_count ? &probe : nullptr, handoff);
    assert(edge.accepted == bool(result.issued_count));
    assert(edge.consumed == handoff);
    if (handoff)
      std::printf("POST_HANDOFF cycle=%u lane=%u post=0\n", f->cycle,
                  f->driver.posts[0].value.operation_packet.owner.lane_id);
    if (handoff)
      assert(edge.result.tag ==
             f->driver.posts[0].value.operation_packet.owner.lane_id + 1);
    assert(p::output_pending_count(f->driver) <= 1);
    assert(p::executing_unit_count(f->driver) +
           p::output_pending_count(f->driver) == p::active_unit_count(f->driver));
    const unsigned live = p::active_unit_count(f->driver);
    unsigned booked = 0;
    for (auto x : f->driver.private139_pipeline_reserved) booked += x != 0;
    assert(live + booked <= f->latency);
    peak |= live > 1;
    if (f->driver.total_post_releases == f->count) break;
  }
  assert(f->wrong_fields == 7 * f->count && f->reused_posts == f->count - 1);
  // Require positive nonzero-field coverage, independent of negative probes.
  assert(f->owners[3].lane_id && f->owners[3].private_slot_id);
  assert(peak && f->cycle < 500 && f->accepted == f->count &&
         f->evaluations == f->count);
  assert(f->driver.total_issued == f->count &&
         f->driver.total_post_handoffs == f->count &&
         f->driver.total_post_releases == f->count);
  assert(f->driver.total_private_stored == f->count &&
         f->driver.total_private_captured == f->count);
  assert(f->driver.total_memory_stored == 2 * f->count &&
         f->driver.total_memory_captured == 2 * f->count);
  assert(!p::active_unit_count(f->driver) && !p::active_post_count(f->driver) &&
         !q::active_slot_count(f->target, q::kTargetPrimitive));
  assert(!f->driver.compute_events.calendar.live &&
         !f->driver.post_events.calendar.live);
  for (auto r : f->driver.private139_input_reservations) assert(!r.valid);
  for (auto r : f->driver.private139_pipeline_reserved) assert(!r);
  if (!private_mode) {
    for (unsigned i = 0; i < f->latency; ++i) assert(f->issue_times[i] == i);
    assert(f->driver.max_active_unit_count == f->latency);
  } else
    assert(cancelled && reserved_waits);
  // Old response cannot capture newly reused or empty storage.
  assert(!p::capture_private_result(&f->driver, 0, f->owners[0],
                                    f->operations[0]));
  std::printf(
      "TRIANGLE_MULTI_OWNER_PASS private=%u owners=%u peak=%u ii1_prefix=%u "
      "evaluations=%u handoffs=%llu releases=%llu post_blocked=%llu "
      "reserved_waits=%u wrong_fields=%u reused_posts=%u drain=1\n",
      unsigned(private_mode), f->count, f->driver.max_active_unit_count,
      private_mode ? 0 : f->latency, f->evaluations,
      (unsigned long long)f->driver.total_post_handoffs,
      (unsigned long long)f->driver.total_post_releases,
      (unsigned long long)f->driver.total_post_blocked_cycles, reserved_waits,
      f->wrong_fields, f->reused_posts);
}
int main() {
  setenv("VULKAN_SIM_RTCORE_CUSTOM_COMPUTE", "1", 1);
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "simplified", 1);
  setenv("VULKAN_SIM_RTCORE_COMPUTE_TIMING", "pipeline", 1);
  setenv("VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY", "3", 1);
  setenv("VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY", "7", 1);
  run(false);
  run(true);
}
