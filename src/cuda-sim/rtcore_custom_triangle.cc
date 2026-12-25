#include "rtcore_custom_triangle.h"
#include <algorithm>
#include <cstring>
namespace rtcore { namespace custom_compute {
namespace {
uint32_t word(const uint8_t *p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 |
         uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
uint32_t bits(float v) { uint32_t b; std::memcpy(&b, &v, 4); return b; }
float value(uint32_t b) { float v; std::memcpy(&v, &b, 4); return v; }
}
bool evaluate_triangle(const v05::typed_primitive::route_input_v0 &input,
                       triangle_evaluation *out) {
  namespace tp = v05::typed_primitive;
  if (!out) return false;
  *out = triangle_evaluation();
  const auto &h = input.raw_primitive.header;
  const auto *raw = input.raw_primitive.raw_bytes;
  const uint32_t d0 = word(raw), d1 = word(raw + 4);
  if (h.expected_payload_kind != tp::kQuadPayloadKind || h.payload_byte_count != 64 ||
      h.expected_chunk_count != 2 || h.received_chunk_mask != 3 ||
      ((d1 >> 29) & 1) || (d1 >> 30) > 1 || word(raw + 12) != (1u << 22)) return false;
  ray_bits ray{}; inverse_words inverse{};
  std::memcpy(ray.data(), input.ray.origin, 12);
  std::memcpy(ray.data() + 3, input.ray.direction, 12);
  std::memcpy(inverse.data(), input.ray.inverse_direction, 12);
  std::array<uint8_t, 64> geometry{};
  std::copy_n(raw, geometry.size(), geometry.begin());
  request offer;
  offer.ray = expand(ray, inverse);
  const float bound = input.current_committed_hit.valid
      ? std::min(input.ray.t_max, input.current_committed_hit.hit_t) : input.ray.t_max;
  offer.data = triangle_operands(geometry, bits(input.ray.t_min), bits(bound));
  engine compute(kind::triangle);
  if (!compute.step(&offer, true).accepted) return false;
  for (uint64_t cycle = 1; cycle < 4096; ++cycle) {
    const auto edge = compute.step(nullptr, true);
    if (!edge.consumed) continue;
    if (edge.result.status || edge.result.tag || edge.result.ray_tag) return false;
    auto &c = out->candidate;
    c.status = tp::kStatusOk;
    c.shader_index = d0 & 0xffffff; c.geometry_ray_mask = d0 >> 24;
    c.geometry_index = d1 & 0x1fffffff; c.geometry_flags = d1 >> 30;
    c.primitive_index = word(raw + 8); c.raw_quad_control = word(raw + 12);
    c.geometric_hit = edge.result.hit;
    if (edge.result.hit) {
      c.object_t_bits = c.world_t_bits = edge.result.data[0];
      c.bary_vertex1_bits = edge.result.data[1]; c.bary_vertex2_bits = edge.result.data[2];
      // Component word 3 is clockwise-facing, not a floating determinant.
      c.counter_clockwise_facing = !(edge.result.data[3] & 1);
      // Match the typed route: positive determinant faces the incoming ray.
      c.front_facing = bool(c.counter_clockwise_facing) !=
          bool(input.current_instance.instance_policy_flags & tp::kTriangleFrontCounterclockwise);
      c.hit_kind = c.front_facing ? tp::kHitKindFrontFacing : tp::kHitKindBackFacing;
      c.candidate_hit = value(c.world_t_bits) > input.ray.t_min && value(c.world_t_bits) < bound;
    }
    out->result = tp::finish_route(input, &c);
    out->latency = cycle;
    return out->result.status == tp::kStatusOk;
  }
  return false;
}
} }
