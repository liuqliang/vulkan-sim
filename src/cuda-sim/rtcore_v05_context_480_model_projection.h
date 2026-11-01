#ifndef RTCORE_V05_CONTEXT_480_MODEL_PROJECTION_H
#define RTCORE_V05_CONTEXT_480_MODEL_PROJECTION_H

#include <cstring>
#include "rtcore_v05_context_480_codec.h"
#include "rtcore_v05_shadow_trace_input.h"

namespace rtcore { namespace v05 { namespace context_480 {
// V-only adapter for existing semantic oracles. The packed words are a local
// C++ value, never a memory object, memory transaction or hardware storage.
inline bool project_trace_input_model(
    uint64_t context_address, const input_b_v1 &b,
    std::array<uint32_t, abi_v04::kWordCount> *words) {
  abi_v04::shadow::trace_input_values v = {};
  v.context_address = context_address;
  v.traversable_reference = b.tlas_base;
  std::memcpy(v.world_ray_origin_fp32, b.origin, sizeof(b.origin));
  std::memcpy(v.world_ray_direction_fp32, b.direction, sizeof(b.direction));
  std::memcpy(&v.ray_tmin_fp32, &b.t_min, sizeof(b.t_min));
  std::memcpy(&v.launch_ray_tmax_fp32, &b.t_max, sizeof(b.t_max));
  v.ray_flags = b.ray_flags;
  v.cull_mask = b.cull_mask;
  v.sbt_record_offset = b.sbt_record_offset;
  v.sbt_record_stride = b.sbt_record_stride;
  v.miss_index = b.miss_index;
  return context_address != 0 && abi_v04::shadow::pack_trace_input_words(v, words);
}

// V-only stage-dependent boundary view. Reports are ordinary CALL parameters;
// the old report mirrors are reconstructed solely for historical oracles.
inline bool project_boundary_model(
    uint32_t reason, uint64_t context_address, const input_b_v1 &b,
    const committed_c_v1 &c, const event_e_v1 &e, const checkpoint_t_v1 &t,
    std::array<uint32_t, abi_v04::kWordCount> *words) {
  using namespace abi_v04;
  if (!project_trace_input_model(context_address, b, words)) return false;
  const bool committed = reason == kReasonClosestHitReady;
  const bool event = reason == kReasonAnyHitRequired ||
                     reason == kReasonIntersectionRequired;
  if (committed || event) {
    const uint64_t metadata = committed ? c.instance_metadata_base : e.instance_metadata_base;
    const float bound = committed ? c.hit_t :
        (reason == kReasonIntersectionRequired ? t.current_t_max : e.candidate_t);
    uint32_t bound_bits = 0;
    std::memcpy(&bound_bits, &bound, sizeof(bound_bits));
    const uint32_t count = committed ? c.attribute_word_count :
        (reason == kReasonAnyHitRequired ? 2u : 0u);
    const uint32_t location = committed ? c.attribute_location : (count ? 1u : 0u);
    const uint32_t format = committed ? c.attribute_format : (count ? 1u : 0u);
    if (!insert_field(*words, kInstanceMetadataReferenceLow32, uint32_t(metadata)) ||
        !insert_field(*words, kInstanceMetadataReferenceHigh32, uint32_t(metadata >> 32)) ||
        !insert_field(*words, kInstanceSbtContribution,
                      committed ? c.instance_sbt_contribution : e.instance_sbt_contribution) ||
        !insert_field(*words, kGeometryIndex, committed ? c.geometry_index : e.geometry_index) ||
        !insert_field(*words, kBoundaryRayTmaxFp32, bound_bits) ||
        !insert_field(*words, kPrimitiveIndex, committed ? c.primitive_index : e.primitive_index) ||
        !insert_field(*words, kInstanceIndex, committed ? c.instance_index : e.instance_index) ||
        !insert_field(*words, kInstanceCustomIndex,
                      committed ? c.instance_custom_index : e.instance_custom_index) ||
        !insert_field(*words, kHitKind, committed ? c.hit_kind :
                      (reason == kReasonAnyHitRequired ? ((e.geometry_flags >> 16) & 255u) : 0u)) ||
        !insert_field(*words, kInputAttributeWordCount, count) ||
        !insert_field(*words, kInputAttributeLocation, location) ||
        !insert_field(*words, kInputAttributeFormat, format)) return false;
    for (unsigned n = 0; n < 4; ++n)
      (*words)[28 + n] = n < count ? (committed ? c.attributes[n] : e.attributes[n]) : 0;
  } else if (reason != kReasonMiss && reason != kReasonTraceDoneNoShader)
    return false;
  (*words)[24] = (c.valid_fields >> 4) & 7u;
  if (c.valid_fields & 0x20u) {
    std::memcpy(&(*words)[25], &c.hit_t, sizeof(c.hit_t));
    (*words)[26] = c.hit_kind | (uint32_t(c.attribute_word_count) << 8) |
        (uint32_t(c.attribute_format) << 16);
  }
  return true;
}

inline bool context_warp_base(uint64_t context_address, unsigned lane,
                              uint64_t *base) {
  const uint64_t offset = warp_prefix() + uint64_t(lane) * lane_stride();
  if (!base || lane >= 32 || context_address < offset ||
      (context_address & 31u)) return false;
  *base = context_address - offset;
  return *base != 0 && (*base % task_alignment()) == 0;
}
}}}
#endif
