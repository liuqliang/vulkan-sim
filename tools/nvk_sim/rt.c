#include <pthread.h>

#include "rt_pipeline.h"
#include "sim.h"
#include "util/u_atomic.h"
#include "vk_shader_module.h"
#include "vk_util.h"
#include "vsim_bvh_build.h"
#include "vsim_rt_pipeline_tools.h"

extern uint32_t gpgpusim_registerShader(char *, uint32_t);
// The runtime registers PTX in a process-wide module registry.
pthread_mutex_t sim_runtime_lock = PTHREAD_MUTEX_INITIALIZER;
// Keep specialization data adjacent to the exact SPIR-V handed to NVK.
// All fields in this process-local format are native uint32_t.
static bool write_specialization(const char *dir, unsigned id,
                                 const VkSpecializationInfo *info) {
  if (!info || !info->mapEntryCount) return true;
  if (!info->pMapEntries || !info->pData || info->dataSize > UINT32_MAX)
    return false;
  char name[768];
  if (snprintf(name, sizeof(name), "%.*s.nvk/stage-%u.spv.spec",
               (int)strlen(dir) - 1, dir, id) >= sizeof(name))
    return false;
  FILE *file = fopen(name, "wbx");
  if (!file) return false;
  uint32_t header[] = {info->mapEntryCount, info->dataSize};
  bool ok = fwrite(header, sizeof(header), 1, file) == 1;
  for (unsigned i = 0; ok && i < info->mapEntryCount; ++i) {
    VkSpecializationMapEntry entry = info->pMapEntries[i];
    if (entry.offset >= info->dataSize || !entry.size ||
        entry.size > info->dataSize - entry.offset) {
      ok = false;
      break;
    }
    for (unsigned j = 0; j < i; ++j)
      if (info->pMapEntries[j].constantID == entry.constantID) ok = false;
    uint32_t map[] = {entry.constantID, entry.offset, entry.size};
    ok &= fwrite(map, sizeof(map), 1, file) == 1;
  }
  ok &= fwrite(info->pData, info->dataSize, 1, file) == 1;
  return fclose(file) == 0 && ok;
}

static uint32_t next_pipeline, next_stage;
static VkResult pipeline_create(VkDevice h,
                                const VkRayTracingPipelineCreateInfoKHR *i,
                                const VkAllocationCallbacks *a,
                                VkPipeline *out) {
  const char *root = getenv("VULKAN_SIM_ARTIFACT_DIR");
  if (!root || !*root) root = getenv("MESA_ROOT");  // existing direct ICD clients
  const char *sim = getenv("GPGPUSIM_ROOT");
  uint32_t mode;
  const struct vk_properties *props =
      &sim_device(h)->nvk.vk.physical->properties;
  if (i->flags) {
    fprintf(stderr, "NVK_SIM_UNSUPPORTED api=vkCreateRayTracingPipelinesKHR "
                    "reason=pipeline_flags flags=0x%x\n", i->flags);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  if (i->maxPipelineRayRecursionDepth == 0 ||
      i->maxPipelineRayRecursionDepth > props->maxRayRecursionDepth)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  if (!root || !sim || !i->stageCount || i->stageCount > SIM_MAX_RT_STAGES ||
      !i->pStages || !i->groupCount || !i->pGroups ||
      vsim_rtcore_execution_mode_from_pipeline(i, &mode) != VSIM_RTCORE_MODE_OK)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  const VkPipelineDynamicStateCreateInfo *dynamic = i->pDynamicState;
  if (dynamic && dynamic->dynamicStateCount &&
      (dynamic->dynamicStateCount != 1 ||
       dynamic->pDynamicStates[0] !=
           VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR))
    return VK_ERROR_FEATURE_NOT_PRESENT;
  struct sim_pipeline *p =
      vk_object_zalloc(&sim_device(h)->nvk.vk, a,
                       sizeof(*p) + i->groupCount * sizeof(p->groups[0]),
                       VK_OBJECT_TYPE_PIPELINE);
  if (!p) return VK_ERROR_OUT_OF_HOST_MEMORY;
  p->mode = mode;
  p->count = i->groupCount;
  p->stage_count = i->stageCount;
  p->dynamic_stack = dynamic && dynamic->dynamicStateCount;
  VkResult result = VK_ERROR_FEATURE_NOT_PRESENT;
  char directory[200], path[SIM_MAX_RT_STAGES][200] = {{0}}, tool[1024],
                       depth[16];
  pthread_mutex_lock(&sim_runtime_lock);
  // The legacy PTX loader parses signed decimal shader identifiers.
  if (next_stage > INT32_MAX - i->stageCount) goto done;
  // Reserve the original ID range even for stages omitted from compilation.
  // SBT words and registration IDs must never use compacted stage indices.
  for (uint32_t j = 0; j < i->stageCount; ++j) {
    const VkPipelineShaderStageCreateInfo *s = &i->pStages[j];
    const struct vk_shader_module *m = vk_shader_module_from_handle(s->module);
    if (!m || m->nir || !m->size || s->flags || !s->pName || !*s->pName ||
        s->stage < VK_SHADER_STAGE_RAYGEN_BIT_KHR ||
        s->stage > VK_SHADER_STAGE_CALLABLE_BIT_KHR ||
        !util_is_power_of_two_nonzero(s->stage))
      goto done;
    p->stages[j].id = next_stage + j;
    p->stages[j].type = s->stage;
  }
  if (!init_groups(p, i)) goto done;
  char parent[sizeof(directory)];
  if (!*root ||
      snprintf(parent, sizeof(parent), "%s%sgpgpusimShaders", root,
               root[strlen(root) - 1] == '/' ? "" : "/") >= (int)sizeof(parent))
    goto done;
  if (mkdir(parent, 0777) && errno != EEXIST) goto done;
  do {
    if (next_pipeline == UINT32_MAX) goto done;
    if (snprintf(directory, sizeof(directory), "%s/pipeline_%u/", parent,
                 next_pipeline++) >= (int)sizeof(directory))
      goto done;
    if (!mkdir(directory, 0777)) break;
    if (errno != EEXIST) goto done;
  } while (true);
  for (uint32_t j = 0; j < i->stageCount; j++) {
    const VkPipelineShaderStageCreateInfo *s = &i->pStages[j];
    const struct vk_shader_module *m = vk_shader_module_from_handle(s->module);
    gl_shader_stage stage = vk_to_mesa_shader_stage(s->stage);
    if (!vsim_prepare_spirv_stage(m->data, m->size, s->stage, s->pName,
                                  gl_shader_stage_name(stage), next_stage + j,
                                  p->stage_mask & BITFIELD_BIT(j), path[j],
                                  sizeof(path[j]), directory) ||
        !write_specialization(directory, next_stage + j,
                              s->pSpecializationInfo))
      goto done;
  }
  if (snprintf(tool, sizeof(tool), "%s/tools/nak_rt/link_rt.py", sim) >=
      (int)sizeof(tool))
    goto done;
  snprintf(depth, sizeof(depth), "%u", i->maxPipelineRayRecursionDepth);
  char *args[] = {"python3",
                  "-B",
                  tool,
                  directory,
                  "--pipeline-trace-depth",
                  depth,
                  "--execution-mode",
                  (char *)vsim_rtcore_execution_mode_name(mode),
                  NULL};
  if (vsim_run_prepare_tool(args) ||
      !vsim_validate_compiled_continuation_stack(
          i, path, mode, &p->compiled_mode, &p->continuation))
    goto done;
  if (!read_stack_table(p, directory, i->maxPipelineRayRecursionDepth)) goto done;
  set_default_stack(p, i->maxPipelineRayRecursionDepth);
  fprintf(stderr, "NVK_SIM_STAGE_SET first=%u declared=%u compiled=%u mask=0x%x\n",
          next_stage, i->stageCount, util_bitcount(p->stage_mask), p->stage_mask);
  // All recoverable validation precedes publication. Never recycle IDs from
  // a failed import, as code objects outlive their host registrations.
  next_stage += i->stageCount;
  u_foreach_bit(j, p->stage_mask) {
    uint32_t id = gpgpusim_registerShader(
        path[j], vk_to_mesa_shader_stage(i->pStages[j].stage));
    if (id != p->stages[j].id) {
      vsim_unregister_shader(id);
      u_foreach_bit(k, p->stage_mask & BITFIELD_MASK(j))
        vsim_unregister_shader(p->stages[k].id);
      goto done;
    }
  }
  *out = sim_pipeline_to_handle(p);
  result = VK_SUCCESS;
done:
  pthread_mutex_unlock(&sim_runtime_lock);
  if (result != VK_SUCCESS) vk_object_free(&sim_device(h)->nvk.vk, a, p);
  return result;
}
static VkResult pipelines(VkDevice h, VkDeferredOperationKHR deferred,
                          VkPipelineCache cache, uint32_t count,
                          const VkRayTracingPipelineCreateInfoKHR *infos,
                          const VkAllocationCallbacks *a, VkPipeline *out) {
  VkResult result = VK_SUCCESS;
  for (unsigned i = 0; i < count; i++) {
    out[i] = VK_NULL_HANDLE;
    VkResult r = pipeline_create(h, &infos[i], a, &out[i]);
    if (r != VK_SUCCESS) {
      fprintf(stderr, "NVK_SIM_PIPELINE_ERROR index=%u stages=%u flags=0x%x "
                      "depth=%u result=%d\n", i, infos[i].stageCount,
              infos[i].flags, infos[i].maxPipelineRayRecursionDepth, r);
      result = r;
    }
  }
  return result == VK_SUCCESS && deferred ? VK_OPERATION_NOT_DEFERRED_KHR
                                          : result;
}
static void pipeline_destroy(VkDevice h, VkPipeline p,
                             const VkAllocationCallbacks *a) {
  if (!p) return;
  struct sim_pipeline *rt = sim_pipeline_from_handle(p);
  pthread_mutex_lock(&sim_runtime_lock);
  u_foreach_bit(j, rt->stage_mask)
    vsim_unregister_shader(rt->stages[j].id);
  pthread_mutex_unlock(&sim_runtime_lock);
  vk_object_free(&sim_device(h)->nvk.vk, a, rt);
}
static VkResult handles(VkDevice h, VkPipeline handle, uint32_t first,
                        uint32_t count, size_t size, void *out) {
  struct sim_pipeline *p = sim_pipeline_from_handle(handle);
  if (first > p->count || count > p->count - first ||
      size < (size_t)count * sizeof(p->groups[0].handle))
    return VK_ERROR_UNKNOWN;
  for (unsigned j = 0; j < count; ++j) {
    const struct sim_group *g = &p->groups[first + j];
    memcpy((uint8_t *)out + j * sizeof(g->handle), g->handle,
           sizeof(g->handle));
  }
  return VK_SUCCESS;
}
// A Vulkan zero handle has no shaders. The resident SM ABI represents each
// absent slot by UINT32_MAX (shader ID 0 is legal). Translate only tables
// containing such records. The application's mapping remains immutable, and
// the runtime validates the original bytes at the selected record index.
static VkResult launch(const struct sim_pipeline *p, struct vsim_dispatch *d,
                       uint64_t budget) {
  struct vsim_sbt checks[4];
  memcpy(checks, d->sbt, sizeof(checks));
  struct vsim_rt_limits limits = {budget, checks, p, valid_group};
  static const uint32_t empty[8] = {0};
  uint8_t *copies[4] = {0};
  VkResult result = VK_SUCCESS;
  for (unsigned i = 1; i < 4; ++i) {
    struct vsim_sbt *s = &d->sbt[i];
    if (!s->size) continue;
    const uint8_t *source = s->host;
    // The resident selection observer runs after the handle fetch. Preserve
    // one readable guard stride for the first incomplete record. Never extend
    // the logical range checked by the observer or published to the shader.
    if (s->size > SIZE_MAX - s->stride) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto done;
    }
    size_t capacity = s->size + s->stride;
    unsigned translated = 0;
    for (uint64_t off = 0; off <= s->size - sizeof(empty); off += s->stride) {
      if (memcmp(source + off, empty, sizeof(empty))) continue;
      if (!copies[i]) {
        copies[i] = calloc(1, capacity);
        if (!copies[i]) {
          result = VK_ERROR_OUT_OF_HOST_MEMORY;
          goto done;
        }
        memcpy(copies[i], source, s->size);
      }
      memset(copies[i] + off, 0xff, 3 * sizeof(uint32_t));
      ++translated;
    }
    if (!copies[i]) continue;
    s->host = copies[i];
    s->device = (uintptr_t)gpgpusim_allocBuffer(copies[i], capacity);
    checks[i].device = s->device;
    fprintf(stderr, "NVK_SIM_NULL_GROUP region=%u records=%u\n", i, translated);
  }
  vsim_trace_rays_checked(d, &limits);
done:
  for (unsigned i = 1; i < 4; ++i) {
    if (copies[i]) {
      vsim_release_memory(d->sbt[i].device);
      free(copies[i]);
    }
  }
  return result;
}

VkResult sim_execute_rt(struct sim_device *dev,
                        const struct vk_cmd_queue_entry *cmd,
                        struct sim_rt_state *state) {
  switch (cmd->type) {
    case VK_CMD_BUILD_ACCELERATION_STRUCTURES_KHR:
    case VK_CMD_COPY_ACCELERATION_STRUCTURE_KHR:
    case VK_CMD_WRITE_ACCELERATION_STRUCTURES_PROPERTIES_KHR:
    case VK_CMD_RESET_QUERY_POOL:
    case VK_CMD_COPY_QUERY_POOL_RESULTS:
      return sim_execute_as(dev, cmd);
    case VK_CMD_BIND_PIPELINE:
      if (cmd->u.bind_pipeline.pipeline_bind_point !=
          VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)
        return VK_ERROR_FEATURE_NOT_PRESENT;
      state->pipeline = cmd->u.bind_pipeline.pipeline;
      if (!sim_pipeline_from_handle(state->pipeline)->dynamic_stack)
        state->stack_set = false;
      return VK_SUCCESS;
    case VK_CMD_SET_RAY_TRACING_PIPELINE_STACK_SIZE_KHR:
      state->stack_bytes =
          cmd->u.set_ray_tracing_pipeline_stack_size_khr.pipeline_stack_size;
      state->stack_set = true;
      return VK_SUCCESS;
    case VK_CMD_BIND_DESCRIPTOR_SETS:
      return sim_bind_sets(state, &cmd->u.bind_descriptor_sets);
    case VK_CMD_PUSH_CONSTANTS: {
      const struct vk_cmd_push_constants *pc = &cmd->u.push_constants;
      if (pc->offset > VSIM_PUSH_SIZE || pc->size > VSIM_PUSH_SIZE - pc->offset)
        return VK_ERROR_FEATURE_NOT_PRESENT;
      for (unsigned j = 0; j < VSIM_RT_STAGES; ++j) {
        if (!(pc->stage_flags & (VK_SHADER_STAGE_RAYGEN_BIT_KHR << j)))
          continue;
        memcpy(&state->push[j][pc->offset], pc->values, pc->size);
        state->pushed[j] = true;
      }
      return VK_SUCCESS;
    }
    case VK_CMD_TRACE_RAYS_KHR: {
      if (!state->pipeline) return VK_ERROR_DEVICE_LOST;
      const struct vk_cmd_trace_rays_khr *t = &cmd->u.trace_rays_khr;
      const struct sim_pipeline *p = sim_pipeline_from_handle(state->pipeline);
      if (p->dynamic_stack && !state->stack_set) {
        fprintf(stderr, "NVK_SIM_STACK_UNSET\n");
        return VK_ERROR_DEVICE_LOST;
      }
      if (!t->width || !t->height || !t->depth) return VK_SUCCESS;
      if (t->depth != 1 ||
          (uint64_t)t->width * t->height >
              dev->nvk.vk.physical->properties.maxRayDispatchInvocationCount)
        return VK_ERROR_FEATURE_NOT_PRESENT;
      const uint64_t budget =
          p->dynamic_stack ? state->stack_bytes : p->default_stack;
      const VkStridedDeviceAddressRegionKHR *regions[] = {
          t->raygen_shader_binding_table, t->miss_shader_binding_table,
          t->hit_shader_binding_table, t->callable_shader_binding_table};
      struct vsim_dispatch dispatch = {
          .resources = sim_resources(state),
          .width = t->width,
          .height = t->height,
          .depth = t->depth,
          .queue_owns_completion = true,
          .continuation = p->continuation,
          .execution_mode = p->mode,
          .compiled_execution_mode = p->compiled_mode};
      state->raygen_record = (struct vsim_sbt){0};
      const struct vk_properties *props = &dev->nvk.vk.physical->properties;
      for (unsigned i = 0; i < 4; i++) {
        const VkStridedDeviceAddressRegionKHR *r = regions[i];
        if (i && (!r || !r->size)) continue;
        if (!r || r->size < props->shaderGroupHandleSize ||
            r->deviceAddress % props->shaderGroupBaseAlignment ||
            r->stride < props->shaderGroupHandleSize ||
            r->stride % props->shaderGroupHandleAlignment ||
            (!i && r->size != r->stride) ||
            (i && r->stride > props->maxShaderGroupStride))
          return VK_ERROR_DEVICE_LOST;
        const uint8_t *host = sim_map(dev, r->deviceAddress, r->size);
        if (!host) return VK_ERROR_DEVICE_LOST;
        dispatch.sbt[i] =
            (struct vsim_sbt){host, r->deviceAddress, r->stride, r->size};
        /* Validate declared inline data against both stride and the
         * logical region. Never use a neighboring handle as data. Hit
         * and miss holes remain subject to selected-record validation. */
        static const uint8_t zero[32] = {0};
        for (uint64_t off = 0; off <= r->size - sizeof(zero);
             off += r->stride) {
          if (i && !memcmp(host + off, zero, sizeof(zero))) continue;
          if (!valid_group(p, i, host + off)) {
            if (i == 1 || i == 2) continue;
            fprintf(stderr, "NVK_SIM_SBT_INVALID region=%u offset=%llu\n", i,
                    (unsigned long long)off);
            return VK_ERROR_DEVICE_LOST;
          }
          uint32_t group;
          memcpy(&group, host + off + 16, sizeof(group));
          const struct sim_group *g = &p->groups[group];
          for (unsigned slot = 0; slot < 3; slot++) {
            if (g->member[slot] == VK_SHADER_UNUSED_KHR) continue;
            uint32_t bytes = p->stages[g->member[slot]].record_bytes;
            if (!bytes) continue;
            if (bytes > r->stride - 32 || bytes > r->size - off - 32) {
              fprintf(stderr, "NVK_SIM_SBT_SHORT region=%u offset=%llu data=%u\n",
                      i, (unsigned long long)off, bytes);
              return VK_ERROR_DEVICE_LOST;
            }
            if (!i) state->raygen_record = dispatch.sbt[0];
          }
        }
      }
      fprintf(
          stderr,
          "NVK_SIM_RT_PIPELINE first=%u default=%llu dynamic=%u budget=%llu\n",
          p->stages[0].id, (unsigned long long)p->default_stack,
          p->dynamic_stack, (unsigned long long)budget);
      fprintf(stderr, "NVK_SIM_TRACE width=%u height=%u depth=%u\n", t->width,
              t->height, t->depth);
      pthread_mutex_lock(&sim_runtime_lock);
      VkResult result = launch(p, &dispatch, budget);
      pthread_mutex_unlock(&sim_runtime_lock);
      return result;
    }
    default:
      return VK_ERROR_FEATURE_NOT_PRESENT;
  }
}
void sim_rt_dispatch(struct vk_device_dispatch_table *d) {
  sim_descriptor_dispatch(d);
  sim_as_dispatch(d);
  d->CreateRayTracingPipelinesKHR = pipelines;
  d->DestroyPipeline = pipeline_destroy;
  d->GetRayTracingShaderGroupHandlesKHR = handles;
  d->GetRayTracingShaderGroupStackSizeKHR = group_stack;
}
