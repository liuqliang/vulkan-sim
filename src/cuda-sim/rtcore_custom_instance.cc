#include "rtcore_custom_instance.h"
#include "rtcore_custom_compute.h"

#include <algorithm>
#include <cstring>

namespace rtcore {
namespace custom_compute {

bool evaluate_instance_enter(const v05::typed_instance::enter_input_v0 &input,
                             v05::instance_timing::enter_evaluation_v1 *output,
                             void *) {
  namespace ti = v05::typed_instance;
  if (!output) return false;
  *output = v05::instance_timing::enter_evaluation_v1();
  ti::boundary_input_v0 decode{};
  decode.profile_id = input.profile_id;
  decode.raw_instance = input.raw_instance;
  const auto descriptor = ti::execute(decode);
  if (descriptor.status != ti::kStatusOk) return false;
  if (!(descriptor.geometry_ray_mask & input.policy.cull_mask)) {
    // No numeric invocation for a masked instance. The existing descriptor
    // decision occupies the compute position for one cycle, then local post.
    output->result = ti::finish_enter(input, ti::mutable_ray_state_v0());
    output->latency = 1;
    return output->result.status == ti::kStatusOk &&
           output->result.result_kind == ti::kEnterResultCulled;
  }

  std::array<uint8_t, 128> raw{};
  std::copy_n(input.raw_instance.raw_bytes, raw.size(), raw.begin());
  ray_bits ray{};
  std::memcpy(ray.data(), input.world_ray.origin, 3 * sizeof(uint32_t));
  std::memcpy(ray.data() + 3, input.world_ray.direction, 3 * sizeof(uint32_t));
  request offer;
  offer.data = instance_operands(raw, ray);
  engine compute(kind::instance);
  if (!compute.step(&offer, true).accepted) return false;
  // V bounded diagnostic, not a hardware timeout or fixed execution latency.
  for (uint64_t cycle = 1; cycle < 4096; ++cycle) {
    const auto edge = compute.step(nullptr, true);
    if (!edge.consumed) continue;
    if (edge.result.status || !edge.result.hit || edge.result.tag ||
        edge.result.ray_tag) return false;
    ti::mutable_ray_state_v0 object = input.world_ray;
    std::memcpy(object.origin, edge.result.data.data(), 3 * sizeof(uint32_t));
    std::memcpy(object.direction, edge.result.data.data() + 3, 3 * sizeof(uint32_t));
    std::memcpy(object.inverse_direction, edge.result.inverse.data(), 3 * sizeof(uint32_t));
    output->result = ti::finish_enter(input, object);
    if (output->result.status != ti::kStatusOk ||
        output->result.result_kind != ti::kEnterResultBlasRoot) return false;
    const auto compact = pack(edge.result.data);
    std::copy(compact.begin(), compact.end(), output->prepared.bytes);
    output->prepared_valid = 1;
    output->latency = cycle;
    return true;
  }
  return false;
}

bool evaluate_instance_prepare(const v05::typed_instance::enter_input_v0 &input,
    v05::instance_timing::enter_evaluation_v1 *output, void *) {
  if (!output) return false;
  *output = v05::instance_timing::enter_evaluation_v1();
  request offer; offer.prepare_only = true;
  std::memcpy(offer.data.data() + 12, input.world_ray.origin, 12);
  std::memcpy(offer.data.data() + 15, input.world_ray.direction, 12);
  engine compute(kind::instance);
  if (!compute.step(&offer, true).accepted) return false;
  for (uint64_t cycle = 1; cycle < 4096; ++cycle) {
    const auto edge = compute.step(nullptr, true);
    if (!edge.consumed) continue;
    if (edge.result.status || !edge.result.hit || edge.result.tag || edge.result.ray_tag) return false;
    output->result.status = v05::typed_instance::kStatusOk;
    output->result.result_kind = v05::typed_instance::kEnterResultPreparedRay;
    output->result.object_ray = input.world_ray;
    std::memcpy(output->result.object_ray.inverse_direction, edge.result.inverse.data(), 12);
    const auto compact = pack(edge.result.data);
    std::copy(compact.begin(), compact.end(), output->prepared.bytes);
    output->prepared_valid = 1; output->latency = cycle;
    return true;
  }
  return false;
}

}  // namespace custom_compute
}  // namespace rtcore
