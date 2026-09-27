#include "rtcore_v05_typed_primitive_kernel.cc"
#include "rtcore_v05_typed_node_kernel.cc"
#include "rtcore_procedural_hit_ordering.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace primitive = rtcore::v05::typed_primitive;
namespace node = rtcore::v05::typed_node;

static void put_u32(uint8_t *destination, uint32_t value) {
  std::memcpy(destination, &value, sizeof(value));
}

static void put_fp32(uint8_t *destination, float value) {
  std::memcpy(destination, &value, sizeof(value));
}

static primitive::candidate_result_v0 triangle_at(
    float triangle_t, float t_min, float ray_t_max, float committed_t) {
  primitive::candidate_input_v0 input = {};
  input.profile_id = primitive::kGenRtDerivedProfileId;
  input.object_ray.origin[0] = 0.25f;
  input.object_ray.origin[1] = 0.25f;
  input.object_ray.direction[2] = 1.0f;
  input.object_ray.t_min = t_min;
  input.object_ray.t_max = ray_t_max;
  input.world_to_object_t_multiplier = 1.0f;
  input.world_t_min = t_min;
  input.world_t_max = ray_t_max;
  input.committed_world_t = committed_t;
  input.raw_primitive.header.expected_payload_kind =
      primitive::kQuadPayloadKind;
  input.raw_primitive.header.expected_chunk_count = 2;
  input.raw_primitive.header.payload_byte_count = 64;
  input.raw_primitive.header.received_chunk_mask = 3;
  uint8_t *raw = input.raw_primitive.raw_bytes;
  put_u32(raw, 0x123456u | (0xffu << 24));
  put_u32(raw + 4, 0x10000001u | (1u << 30));
  put_u32(raw + 8, 42);
  put_u32(raw + 12, 1u << 22);
  const float vertices[4][3] = {
      {0.0f, 0.0f, triangle_t}, {1.0f, 0.0f, triangle_t},
      {0.0f, 1.0f, triangle_t}, {0.0f, 0.0f, triangle_t}};
  for (unsigned vertex = 0; vertex < 4; ++vertex) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      put_fp32(raw + 16 + 12 * vertex + 4 * axis, vertices[vertex][axis]);
    }
  }
  return primitive::execute(input);
}

static bool aabb_hit(float near_t, float far_t, float current_tmax) {
  node::ray_state_v0 ray = {};
  ray.direction[2] = 1.0f;
  ray.t_min = 0.0f;
  ray.t_max = current_tmax;
  for (unsigned axis = 0; axis < 3; ++axis) {
    ray.inverse_direction[axis] =
        rtcore::v05::canonical_ray::inverse_direction(ray.direction[axis]);
  }
  const float low[3] = {-1.0f, -1.0f, near_t};
  const float high[3] = {1.0f, 1.0f, far_t};
  const node::interval_result result =
      node::intersect_aabb_strict(ray, low, high, current_tmax);
  return result.valid && result.hit;
}

static bool expect(bool condition, const char *message) {
  if (condition) return true;
  std::fprintf(stderr, "FAIL: %s\n", message);
  return false;
}

int main() {
  bool ok = true;
  const float t_min = 1.0f;
  const float current_tmax = 5.0f;
  const float below_min = std::nextafter(t_min, -INFINITY);
  const float above_min = std::nextafter(t_min, INFINITY);
  const float below_max = std::nextafter(current_tmax, -INFINITY);
  const float above_max = std::nextafter(current_tmax, INFINITY);

  const primitive::candidate_result_v0 at_min =
      triangle_at(t_min, t_min, 10.0f, current_tmax);
  const primitive::candidate_result_v0 below =
      triangle_at(below_min, t_min, 10.0f, current_tmax);
  const primitive::candidate_result_v0 just_inside_min =
      triangle_at(above_min, t_min, 10.0f, current_tmax);
  const primitive::candidate_result_v0 just_inside_max =
      triangle_at(below_max, t_min, 10.0f, current_tmax);
  const primitive::candidate_result_v0 at_max =
      triangle_at(current_tmax, t_min, 10.0f, current_tmax);
  const primitive::candidate_result_v0 above =
      triangle_at(above_max, t_min, 10.0f, current_tmax);
  ok &= expect(at_min.status == primitive::kStatusOk && !at_min.candidate_hit,
               "triangle must reject tmin");
  ok &= expect(below.status == primitive::kStatusOk && !below.candidate_hit,
               "triangle must reject the value immediately below tmin");
  ok &= expect(just_inside_min.status == primitive::kStatusOk &&
                   just_inside_min.candidate_hit,
               "triangle must accept the first representable value above tmin");
  ok &= expect(just_inside_max.status == primitive::kStatusOk &&
                   just_inside_max.candidate_hit,
               "triangle must accept the last representable value below current_tmax");
  ok &= expect(at_max.status == primitive::kStatusOk && !at_max.candidate_hit,
               "triangle must reject current_tmax");
  ok &= expect(above.status == primitive::kStatusOk && !above.candidate_hit,
               "triangle must reject the value immediately above current_tmax");

  using rtcore::classify_procedural_report;
  using rtcore::RTCORE_PROCEDURAL_REPORT_COMMIT;
  using rtcore::RTCORE_PROCEDURAL_REPORT_INVALID;
  using rtcore::RTCORE_PROCEDURAL_REPORT_KEEP_EXISTING;
  ok &= expect(classify_procedural_report(0.0f, 0.0f, 10.0f, false, 0.0f) ==
                   RTCORE_PROCEDURAL_REPORT_COMMIT,
               "procedural report must include initial tmin");
  ok &= expect(classify_procedural_report(10.0f, 0.0f, 10.0f, false, 0.0f) ==
                   RTCORE_PROCEDURAL_REPORT_COMMIT,
               "procedural report must include initial tmax");
  ok &= expect(classify_procedural_report(5.0f, 0.0f, 10.0f, true, 5.0f) ==
                   RTCORE_PROCEDURAL_REPORT_COMMIT,
               "equal procedural report must remain eligible");
  ok &= expect(classify_procedural_report(4.0f, 0.0f, 10.0f, true, 5.0f) ==
                   RTCORE_PROCEDURAL_REPORT_COMMIT,
               "closer procedural report must remain eligible");
  ok &= expect(classify_procedural_report(6.0f, 0.0f, 10.0f, true, 5.0f) ==
                   RTCORE_PROCEDURAL_REPORT_KEEP_EXISTING,
               "farther procedural report must preserve the existing hit");
  ok &= expect(classify_procedural_report(-1.0f, 0.0f, 10.0f, false, 0.0f) ==
                   RTCORE_PROCEDURAL_REPORT_INVALID,
               "procedural report below tmin must be invalid");

  ok &= expect(aabb_hit(current_tmax, current_tmax + 1.0f, current_tmax),
               "AABB touching current_tmax must remain eligible");
  ok &= expect(!aabb_hit(current_tmax + 1.0f, current_tmax, current_tmax),
               "AABB with near greater than far must be rejected");

  if (!ok) return 1;
  std::puts("PASS rtcore_v05_traversal_boundaries");
  return 0;
}
