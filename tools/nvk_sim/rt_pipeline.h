#ifndef NVK_SIM_RT_PIPELINE_H
#define NVK_SIM_RT_PIPELINE_H

#include "sim.h"

#define SIM_MAX_RT_STAGES 20
struct sim_stage {
  VkShaderStageFlagBits type;
  uint32_t id, stack, record_bytes;
};
struct sim_group {
  VkRayTracingShaderGroupTypeKHR type;
  uint32_t member[3];  // General or closest hit, intersection, any hit
  uint32_t handle[8];
};
struct sim_pipeline {
  struct vk_object_base base;
  struct vsim_continuation continuation;
  uint32_t mode, compiled_mode, count, stage_count;
  bool dynamic_stack;
  uint64_t default_stack;
  struct sim_stage stages[SIM_MAX_RT_STAGES];
  struct sim_group groups[];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sim_pipeline, base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

// Stack metadata is emitted from NAK's machine layout by resident.py. The
// files and runtime use the same little-endian SM75 host ABI as the SBT.
static bool read_stack_table(struct sim_pipeline *p, const char *dir,
                             uint32_t depth) {
  char path[256];
  if (snprintf(path, sizeof(path), "%sstack.bin", dir) >= (int)sizeof(path))
    return false;
  FILE *file = fopen(path, "rb");
  if (!file) return false;
  uint32_t words[3];
  bool ok = fread(words, sizeof(words), 1, file) == 1 &&
            !memcmp(words, "VST1", 4) && words[1] == p->stage_count &&
            words[2] == depth;
  for (unsigned j = 0; ok && j < p->stage_count; ++j) {
    struct sim_stage *s = &p->stages[j];
    ok = fread(words, sizeof(words), 1, file) == 1 && words[0] == s->id &&
         words[1] == s->type;
    if (ok) s->stack = words[2];
  }
  size_t tag = fread(words, 1, 4, file);
  if (ok && tag) {
    ok = tag == 4 && !memcmp(words, "SBT1", 4);
    for (unsigned i = 0; ok && i < p->stage_count; i++)
      ok = fread(&p->stages[i].record_bytes, 4, 1, file) == 1;
  }
  ok = ok && fgetc(file) == EOF && !ferror(file);
  fclose(file);
  return ok;
}

static bool init_groups(struct sim_pipeline *p,
                        const VkRayTracingPipelineCreateInfoKHR *info) {
  uint64_t raygen = 0, miss = 0, closest = 0, any = 0, intersection = 0,
           callable = 0;
  bool has_raygen = false;
  for (unsigned j = 0; j < p->count; ++j) {
    const VkRayTracingShaderGroupCreateInfoKHR *g = &info->pGroups[j];
    struct sim_group *out = &p->groups[j];
    out->type = g->type;
    bool general = g->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    bool procedural =
        g->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    if ((!general && !procedural &&
         g->type != VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR) ||
        general != (g->generalShader != VK_SHADER_UNUSED_KHR) ||
        procedural != (g->intersectionShader != VK_SHADER_UNUSED_KHR) ||
        (general && (g->closestHitShader != VK_SHADER_UNUSED_KHR ||
                     g->anyHitShader != VK_SHADER_UNUSED_KHR)))
      return false;

    out->member[0] = general ? g->generalShader : g->closestHitShader;
    out->member[1] = g->intersectionShader;
    out->member[2] = g->anyHitShader;
    for (unsigned slot = 0; slot < 3; ++slot) {
      const unsigned idx = out->member[slot];
      if (idx == VK_SHADER_UNUSED_KHR) {
        out->handle[slot] = VK_SHADER_UNUSED_KHR;
        continue;
      }
      if (idx >= p->stage_count) return false;
      const struct sim_stage *s = &p->stages[idx];
      uint64_t *maximum = NULL;
      if (general) {
        switch (s->type) {
          case VK_SHADER_STAGE_RAYGEN_BIT_KHR:
            has_raygen = true;
            maximum = &raygen;
            break;
          case VK_SHADER_STAGE_MISS_BIT_KHR:
            maximum = &miss;
            break;
          case VK_SHADER_STAGE_CALLABLE_BIT_KHR:
            maximum = &callable;
            break;
          default:
            return false;
        }
      } else if (!slot && s->type == VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR) {
        maximum = &closest;
      } else if (slot == 1 && s->type == VK_SHADER_STAGE_INTERSECTION_BIT_KHR) {
        maximum = &intersection;
      } else if (slot == 2 && s->type == VK_SHADER_STAGE_ANY_HIT_BIT_KHR) {
        maximum = &any;
      } else {
        return false;
      }
      *maximum = MAX2(*maximum, s->stack);
      out->handle[slot] = s->id;
    }
    // The first three words are read by shader code. Preserve the remaining
    // words for opaque ownership, including groups with no hit shaders.
    out->handle[3] = p->stages[0].id + 1;
    out->handle[4] = j;
  }
  const uint64_t depth = info->maxPipelineRayRecursionDepth;
  const uint64_t terminal = MAX2(miss, closest);
  p->default_stack = raygen +
                     MIN2(depth, 1u) * MAX2(terminal, intersection + any) +
                     (depth ? depth - 1 : 0) * terminal + 2 * callable;
  return has_raygen;
}

static VkDeviceSize group_stack(VkDevice dev, VkPipeline pipeline,
                                uint32_t group, VkShaderGroupShaderKHR which) {
  const struct sim_pipeline *p = sim_pipeline_from_handle(pipeline);
  if (group >= p->count) return 0;
  const struct sim_group *g = &p->groups[group];
  bool general = g->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
  if (general != (which == VK_SHADER_GROUP_SHADER_GENERAL_KHR)) return 0;
  unsigned slot;
  switch (which) {
    case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
    case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      slot = 0;
      break;
    case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      slot = 1;
      break;
    case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
      slot = 2;
      break;
    default:
      return 0;
  }
  unsigned member = g->member[slot];
  return member == VK_SHADER_UNUSED_KHR ? 0 : p->stages[member].stack;
}

static bool valid_group(const void *data, unsigned region, const void *record) {
  const struct sim_pipeline *p = data;
  uint32_t words[8];
  memcpy(words, record, sizeof(words));
  // limits.tables keeps the application handles even when the SM reads a
  // translated SBT. Only 32 zero bytes mean an empty group, never a prefix.
  static const uint32_t empty[8] = {0};
  if (region != 0 && !memcmp(words, empty, sizeof(words))) return true;
  if (words[4] >= p->count) return false;
  const struct sim_group *g = &p->groups[words[4]];
  if (memcmp(g->handle, words, sizeof(words))) return false;
  if (g->type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR)
    return region == 2;
  const VkShaderStageFlagBits stage = p->stages[g->member[0]].type;
  return (region == 0 && stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) ||
         (region == 1 && stage == VK_SHADER_STAGE_MISS_BIT_KHR) ||
         (region == 3 && stage == VK_SHADER_STAGE_CALLABLE_BIT_KHR);
}
#endif
