#include <pthread.h>
#include "rt_pipeline.h"
#include "sim.h"
#include "util/u_atomic.h"
#include "vk_shader_module.h"
#include "vk_util.h"
#include "vsim_bvh_build.h"
#include "vsim_rt_pipeline_tools.h"

extern void gpgpusim_allocTLAS(void *, void *, uint64_t, void *);
extern void gpgpusim_allocBLAS(void *, void *, uint64_t, void *);
extern void gpgpusim_releaseTLAS(void *, void *, void *);
extern void gpgpusim_releaseBLAS(void *, void *, void *);
extern uint32_t gpgpusim_registerShader(char *, uint32_t);
struct sim_as {
  struct vk_object_base base;
  VkAccelerationStructureTypeKHR type;
  uint64_t address, size;
  void *host;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(sim_as, base, VkAccelerationStructureKHR,
                               VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR)
void *sim_as_host(VkAccelerationStructureKHR h) {
  return sim_as_from_handle(h)->host;
}

static void sizes(VkDevice h, VkAccelerationStructureBuildTypeKHR type,
                  const VkAccelerationStructureBuildGeometryInfoKHR *i,
                  const uint32_t *counts,
                  VkAccelerationStructureBuildSizesInfoKHR *out) {
  vsim_bvh_sizes(i, counts, out);
}
static VkResult as_create(VkDevice h,
                          const VkAccelerationStructureCreateInfoKHR *i,
                          const VkAllocationCallbacks *a,
                          VkAccelerationStructureKHR *out) {
  struct sim_device *dev = sim_device(h);
  struct vk_buffer *b = vk_buffer_from_handle(i->buffer);
  if (i->offset > b->size || i->size > b->size - i->offset)
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  uint64_t address = vk_buffer_address(b, i->offset);
  void *host = sim_map(dev, address, i->size);
  if (!host) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  struct sim_as *as = vk_object_zalloc(
      &dev->nvk.vk, a, sizeof(*as), VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
  if (!as) return VK_ERROR_OUT_OF_HOST_MEMORY;
  as->host = host;
  as->address = address;
  as->size = i->size;
  as->type = i->type;
  if (as->type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
      as->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) {
    vk_object_free(&dev->nvk.vk, a, as);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  pthread_mutex_lock(&sim_runtime_lock);
  if (as->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
    gpgpusim_allocTLAS(as, host, i->size, (void *)(uintptr_t)address);
  else
    gpgpusim_allocBLAS(as, host, i->size, (void *)(uintptr_t)address);
  pthread_mutex_unlock(&sim_runtime_lock);
  *out = sim_as_to_handle(as);
  return VK_SUCCESS;
}
static void as_destroy(VkDevice h, VkAccelerationStructureKHR handle,
                       const VkAllocationCallbacks *a) {
  if (!handle) return;
  struct sim_as *as = sim_as_from_handle(handle);
  pthread_mutex_lock(&sim_runtime_lock);
  if (as->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
    gpgpusim_releaseTLAS(as, as->host, (void *)(uintptr_t)as->address);
  else
    gpgpusim_releaseBLAS(as, as->host, (void *)(uintptr_t)as->address);
  pthread_mutex_unlock(&sim_runtime_lock);
  vk_object_free(&sim_device(h)->nvk.vk, a, as);
}
static uint64_t as_address(
    VkDevice h, const VkAccelerationStructureDeviceAddressInfoKHR *i) {
  return sim_as_from_handle(i->accelerationStructure)->address;
}
static void *map_bda(void *dev, uint64_t address) {
  return address ? sim_map(dev, address, 1) : NULL;
}
// Check the entire read span against the allocation containing the original
// BDA. Mapping only base + offset could silently select an adjacent buffer.
static bool triangle_input(
    struct sim_device *dev,
    const VkAccelerationStructureGeometryTrianglesDataKHR *t,
    const VkAccelerationStructureBuildRangeInfoKHR *range) {
  if (!range->primitiveCount) return true;
  unsigned width;
  switch (t->vertexFormat) {
    case VK_FORMAT_R32G32B32_SFLOAT:
      width = 12;
      break;
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_SNORM:
      width = 8;
      break;
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_SNORM:
      width = 4;
      break;
    default:
      return false;
  }
  if (t->transformData.deviceAddress &&
      !sim_map(dev, t->transformData.deviceAddress,
               (uint64_t)range->transformOffset + sizeof(VkTransformMatrixKHR)))
    return false;

  const uint64_t count = 3ull * range->primitiveCount;
  if (count > UINT32_MAX) return false;
  uint64_t last = count - 1, offset = range->primitiveOffset;
  if (t->indexType != VK_INDEX_TYPE_NONE_KHR) {
    const unsigned bytes = t->indexType == VK_INDEX_TYPE_UINT32      ? 4
                           : t->indexType == VK_INDEX_TYPE_UINT16    ? 2
                           : t->indexType == VK_INDEX_TYPE_UINT8_EXT ? 1
                                                                     : 0;
    if (!bytes || offset % bytes) return false;
    const uint8_t *indices =
        sim_map(dev, t->indexData.deviceAddress, offset + bytes * count);
    if (!indices) return false;
    last = 0;
    for (uint64_t i = 0; i < count; i++) {
      uint32_t index = 0;
      memcpy(&index, indices + offset + i * bytes, bytes);
      if (index > last) last = index;
    }
    offset = 0;
  }
  last += range->firstVertex;
  if (last > t->maxVertex ||
      (last && t->vertexStride > (UINT64_MAX - offset - width) / last))
    return false;
  return sim_map(dev, t->vertexData.deviceAddress,
                 offset + last * t->vertexStride + width) != NULL;
}

static VkResult build(
    struct sim_device *dev,
    const struct vk_cmd_build_acceleration_structures_khr *c) {
  for (unsigned i = 0; i < c->info_count; i++) {
    const VkAccelerationStructureBuildGeometryInfoKHR *g = &c->infos[i];
    struct sim_as *as = sim_as_from_handle(g->dstAccelerationStructure);
    if (g->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR || !as ||
        as->type != g->type)
      return VK_ERROR_FEATURE_NOT_PRESENT;
    uint32_t *counts = calloc(g->geometryCount, sizeof(*counts));
    if (!counts) return VK_ERROR_OUT_OF_HOST_MEMORY;
    for (unsigned j = 0; j < g->geometryCount; ++j) {
      const VkAccelerationStructureGeometryKHR *geo =
          g->pGeometries ? &g->pGeometries[j] : g->ppGeometries[j];
      const VkAccelerationStructureBuildRangeInfoKHR *range =
          &c->pp_build_range_infos[i][j];
      counts[j] = range->primitiveCount;
      if (geo->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
          !triangle_input(dev, &geo->geometry.triangles, range)) {
        fprintf(stderr,
                "NVK_SIM_INVALID_TRIANGLE_INPUT geometry=%u first=%u max=%u\n",
                j, range->firstVertex, geo->geometry.triangles.maxVertex);
        free(counts);
        return VK_ERROR_DEVICE_LOST;
      }
    }
    VkAccelerationStructureBuildSizesInfoKHR needed = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vsim_bvh_sizes(g, counts, &needed);
    free(counts);
    if (as->size < needed.accelerationStructureSize ||
        !sim_map(dev, g->scratchData.deviceAddress, needed.buildScratchSize))
      return VK_ERROR_DEVICE_LOST;
  }
  // Validate all geometry in this command before publishing any new root.
  for (unsigned i = 0; i < c->info_count; i++) {
    const VkAccelerationStructureBuildGeometryInfoKHR *g = &c->infos[i];
    struct sim_as *as = sim_as_from_handle(g->dstAccelerationStructure);
    struct vsim_bvh_target t = {as, as->host, dev, map_bda, map_bda};
    pthread_mutex_lock(&sim_runtime_lock);
    VkResult r = vsim_bvh_build(&t, g, c->pp_build_range_infos[i]);
    pthread_mutex_unlock(&sim_runtime_lock);
    if (r != VK_SUCCESS) return r;
  }
  return VK_SUCCESS;
}
// The runtime registers PTX in a process-wide module registry.
pthread_mutex_t sim_runtime_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t next_pipeline, next_stage;
static VkResult pipeline_create(VkDevice h,
                                const VkRayTracingPipelineCreateInfoKHR *i,
                                const VkAllocationCallbacks *a,
                                VkPipeline *out) {
  const char *root = getenv("MESA_ROOT"), *sim = getenv("GPGPUSIM_ROOT");
  uint32_t mode;
  const struct vk_properties *props =
      &sim_device(h)->nvk.vk.physical->properties;
  if (i->maxPipelineRayRecursionDepth == 0 ||
      i->maxPipelineRayRecursionDepth > props->maxRayRecursionDepth)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  if (!root || !sim || !i->stageCount || i->stageCount > SIM_MAX_RT_STAGES ||
      !i->groupCount || i->flags ||
      lvp_rtcore_execution_mode_from_pipeline(i, &mode) != LVP_RTCORE_MODE_OK)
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
    p->stages[j].id = next_stage + j;
    p->stages[j].type = s->stage;
    const struct vk_shader_module *m = vk_shader_module_from_handle(s->module);
    gl_shader_stage stage = vk_to_mesa_shader_stage(s->stage);
    if (!m || m->nir || !m->size || s->flags ||
        (s->pSpecializationInfo && s->pSpecializationInfo->mapEntryCount) ||
        stage < MESA_SHADER_RAYGEN || stage > MESA_SHADER_CALLABLE ||
        !vsim_compile_spirv_stage(m->data, m->size, s->stage, s->pName,
                                  gl_shader_stage_name(stage), next_stage + j,
                                  path[j], sizeof(path[j]), directory))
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
                  (char *)lvp_rtcore_execution_mode_name(mode),
                  NULL};
  if (vsim_run_prepare_tool(args) ||
      !vsim_validate_compiled_continuation_stack(
          i, path, mode, &p->compiled_mode, &p->continuation))
    goto done;
  if (!read_stack_table(p, directory, i->maxPipelineRayRecursionDepth) ||
      !init_groups(p, i))
    goto done;
  // All recoverable validation precedes publication. Never recycle IDs from
  // a failed import, as code objects outlive their host registrations.
  next_stage += i->stageCount;
  for (unsigned j = 0; j < i->stageCount; j++) {
    uint32_t id = gpgpusim_registerShader(
        path[j], vk_to_mesa_shader_stage(i->pStages[j].stage));
    if (id != p->stages[j].id) {
      vsim_unregister_shader(id);
      while (j) vsim_unregister_shader(p->stages[--j].id);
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
    if (r != VK_SUCCESS) result = r;
  }
  return result == VK_SUCCESS && deferred ? VK_OPERATION_NOT_DEFERRED_KHR
                                          : result;
}
static void pipeline_destroy(VkDevice h, VkPipeline p,
                             const VkAllocationCallbacks *a) {
  if (!p) return;
  struct sim_pipeline *rt = sim_pipeline_from_handle(p);
  pthread_mutex_lock(&sim_runtime_lock);
  for (unsigned j = 0; j < rt->stage_count; ++j)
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
VkResult sim_execute_rt(struct sim_device *dev,
                        const struct vk_cmd_queue_entry *cmd,
                        struct sim_rt_state *state) {
  switch (cmd->type) {
    case VK_CMD_BUILD_ACCELERATION_STRUCTURES_KHR:
      return build(dev, &cmd->u.build_acceleration_structures_khr);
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
    case VK_CMD_BIND_DESCRIPTOR_SETS: {
      const struct vk_cmd_bind_descriptor_sets *s =
          &cmd->u.bind_descriptor_sets;
      if (s->pipeline_bind_point != VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR ||
          s->first_set || s->descriptor_set_count != 1 ||
          s->dynamic_offset_count)
        return VK_ERROR_FEATURE_NOT_PRESENT;
      state->set = s->descriptor_sets[0];
      return VK_SUCCESS;
    }
    case VK_CMD_TRACE_RAYS_KHR: {
      if (!state->pipeline || !state->set) return VK_ERROR_DEVICE_LOST;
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
          .resources = sim_resources(state->set),
          .width = t->width,
          .height = t->height,
          .depth = t->depth,
          .queue_owns_completion = true,
          .continuation = p->continuation,
          .execution_mode = p->mode,
          .compiled_execution_mode = p->compiled_mode};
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
        // Match selected hit and miss records on actual dispatch. Unused
        // records can be holes. Callable selection has no dispatch observer.
        if (i == 1 || i == 2) continue;
        const uint32_t zero[8] = {0};
        for (uint64_t off = 0; off <= r->size - sizeof(zero);
             off += r->stride) {
          if (i == 3 && !memcmp(host + off, zero, sizeof(zero))) continue;
          if (!valid_group(p, i, host + off)) {
            fprintf(stderr, "NVK_SIM_SBT_INVALID region=%u offset=%llu\n", i,
                    (unsigned long long)off);
            return VK_ERROR_DEVICE_LOST;
          }
        }
      }
      const struct vsim_rt_limits limits = {budget, dispatch.sbt, p,
                                            valid_group};
      fprintf(
          stderr,
          "NVK_SIM_RT_PIPELINE first=%u default=%llu dynamic=%u budget=%llu\n",
          p->stages[0].id, (unsigned long long)p->default_stack,
          p->dynamic_stack, (unsigned long long)budget);
      fprintf(stderr, "NVK_SIM_TRACE width=%u height=%u depth=%u\n", t->width,
              t->height, t->depth);
      pthread_mutex_lock(&sim_runtime_lock);
      vsim_trace_rays_checked(&dispatch, &limits);
      pthread_mutex_unlock(&sim_runtime_lock);
      return VK_SUCCESS;
    }
    default:
      return VK_ERROR_FEATURE_NOT_PRESENT;
  }
}
void sim_rt_dispatch(struct vk_device_dispatch_table *d) {
  sim_descriptor_dispatch(d);
  d->GetAccelerationStructureBuildSizesKHR = sizes;
  d->CreateAccelerationStructureKHR = as_create;
  d->DestroyAccelerationStructureKHR = as_destroy;
  d->GetAccelerationStructureDeviceAddressKHR = as_address;
  d->CreateRayTracingPipelinesKHR = pipelines;
  d->DestroyPipeline = pipeline_destroy;
  d->GetRayTracingShaderGroupHandlesKHR = handles;
  d->GetRayTracingShaderGroupStackSizeKHR = group_stack;
}
