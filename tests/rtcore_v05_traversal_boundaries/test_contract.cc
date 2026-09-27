#include "rtcore_v05_typed_primitive_kernel.cc"
#include "rtcore_v05_typed_node_kernel.cc"
#include "rtcore_procedural_hit_ordering.h"
#include "rtcore_procedural_report_effects.h"
#include "rtcore_cross_as_input_response.h"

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

struct report_hit_fixture {
  uint32_t identity;
  float t;
};

struct report_attribute_fixture {
  uint32_t word[2];
};

static bool same_hit(const report_hit_fixture &left,
                     const report_hit_fixture &right) {
  return left.identity == right.identity && left.t == right.t;
}

static bool same_attributes(const report_attribute_fixture &left,
                            const report_attribute_fixture &right) {
  return std::memcmp(&left, &right, sizeof(left)) == 0;
}

static bool test_equal_report_effects() {
  bool ok = true;
  const report_hit_fixture old_hit = {17u, 5.0f};
  const report_attribute_fixture old_attributes = {{0x11111111u, 0x22222222u}};
  const report_hit_fixture equal_hit = {29u, 5.0f};
  const report_attribute_fixture equal_attributes = {{0xaaaaaaaau, 0xbbbbbbbbu}};

  report_hit_fixture committed_hit = old_hit;
  report_attribute_fixture committed_attributes = old_attributes;
  rtcore::procedural_report_effect_plan effect =
      rtcore::apply_procedural_report_effect(
          rtcore::RTCORE_PROCEDURAL_ANYHIT_ACCEPT, equal_hit,
          equal_attributes, &committed_hit, &committed_attributes);
  ok &= expect(effect.commit_candidate && effect.report_result &&
                   !effect.terminate_search &&
                   same_hit(committed_hit, equal_hit) &&
                   same_attributes(committed_attributes, equal_attributes),
               "equal accept must replace the complete hit and attributes");

  committed_hit = old_hit;
  committed_attributes = old_attributes;
  effect = rtcore::apply_procedural_report_effect(
      rtcore::RTCORE_PROCEDURAL_ANYHIT_IGNORE, equal_hit,
      equal_attributes, &committed_hit, &committed_attributes);
  ok &= expect(!effect.commit_candidate && !effect.report_result &&
                   effect.restore_committed_attributes &&
                   !effect.terminate_search &&
                   same_hit(committed_hit, old_hit) &&
                   same_attributes(committed_attributes, old_attributes),
               "equal ignore must preserve the complete old hit and attributes");

  committed_hit = old_hit;
  committed_attributes = old_attributes;
  effect = rtcore::apply_procedural_report_effect(
      rtcore::RTCORE_PROCEDURAL_ANYHIT_TERMINATE, equal_hit,
      equal_attributes, &committed_hit, &committed_attributes);
  ok &= expect(effect.commit_candidate && effect.report_result &&
                   effect.terminate_search &&
                   same_hit(committed_hit, equal_hit) &&
                   same_attributes(committed_attributes, equal_attributes),
               "equal accept-and-end-search must commit before terminating");

  const report_hit_fixture equal_hit_2 = {31u, 5.0f};
  const report_attribute_fixture equal_attributes_2 = {{0xccccccccu, 0xddddddddu}};
  effect = rtcore::apply_procedural_report_effect(
      rtcore::RTCORE_PROCEDURAL_ANYHIT_ACCEPT, equal_hit_2,
      equal_attributes_2, &committed_hit, &committed_attributes);
  ok &= expect(effect.commit_candidate &&
                   same_hit(committed_hit, equal_hit_2) &&
                   same_attributes(committed_attributes, equal_attributes_2),
               "a repeated equal report must execute and commit independently");
  return ok;
}

static bool test_cross_as_response_envelope() {
  bool ok = true;
  unsigned char response[32] = {};
  rtcore_memory_unit_request_snapshot request = {};
  request.valid = true;
  request.address_space = RTCORE_MEMORY_ADDRESS_SPACE_GLOBAL;
  request.operation = RTCORE_MEMORY_OPERATION_READ;
  request.destination = RTCORE_MEMORY_DESTINATION_TRACE_INPUT_FILL;
  request.access_kind = RTCORE_MEMORY_ACCESS_CONTEXT480_B_READ;
  request.chunk_count = 3;
  request.chunk_id = 1;
  request.lane_id = 7;
  request.aligned_32b_addr = 0x1000 + 96 + 32;
  ok &= expect(rtcore::v05::validate_cross_as_input_response_envelope(
                   &request, response, sizeof(response), true),
               "Context480 response envelope must accept its exact descriptor");
  ok &= expect(rtcore::v05::validate_cross_as_input_response_address(
                   request, 0x1000, 96),
               "Context480 response must match the requested B chunk address");

  rtcore_memory_unit_request_snapshot bad = request;
  bad.destination = RTCORE_MEMORY_DESTINATION_TARGET_QUEUE_FILL;
  ok &= expect(!rtcore::v05::validate_cross_as_input_response_envelope(
                   &bad, response, sizeof(response), true),
               "wrong response destination must fail closed");
  bad = request;
  bad.access_kind = RTCORE_MEMORY_ACCESS_CONTEXT192_INPUT_READ;
  ok &= expect(!rtcore::v05::validate_cross_as_input_response_envelope(
                   &bad, response, sizeof(response), true),
               "wrong response layout must fail closed");
  bad = request;
  bad.chunk_count = 2;
  ok &= expect(!rtcore::v05::validate_cross_as_input_response_envelope(
                   &bad, response, sizeof(response), true),
               "wrong Context480 chunk count must fail closed");
  bad = request;
  bad.chunk_id = 3;
  ok &= expect(!rtcore::v05::validate_cross_as_input_response_envelope(
                   &bad, response, sizeof(response), true),
               "out-of-range chunk must fail closed");
  bad = request;
  bad.aligned_32b_addr += 32;
  ok &= expect(!rtcore::v05::validate_cross_as_input_response_address(
                   bad, 0x1000, 96),
               "wrong response address must fail closed");

  request.access_kind = RTCORE_MEMORY_ACCESS_CONTEXT192_INPUT_READ;
  request.chunk_count = 2;
  request.chunk_id = 0;
  request.aligned_32b_addr = 0x2000;
  ok &= expect(rtcore::v05::validate_cross_as_input_response_envelope(
                   &request, response, sizeof(response), false),
               "Context192 response envelope must accept its exact descriptor");
  ok &= expect(rtcore::v05::validate_cross_as_input_response_address(
                   request, 0x2000, 0),
               "Context192 response must match the requested payload chunk");
  return ok;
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
  ok &= test_equal_report_effects();
  ok &= test_cross_as_response_envelope();

  ok &= expect(aabb_hit(current_tmax, current_tmax + 1.0f, current_tmax),
               "AABB touching current_tmax must remain eligible");
  ok &= expect(!aabb_hit(current_tmax + 1.0f, current_tmax, current_tmax),
               "AABB with near greater than far must be rejected");

  if (!ok) return 1;
  std::puts("PASS rtcore_v05_traversal_boundaries");
  return 0;
}
