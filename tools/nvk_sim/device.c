// Mesa NVK device with a synchronous Vulkan-Sim command submission backend.
#include <stdio.h>
#include "sim.h"
#include "vsim_rt_target.h"
#include "util/u_queue.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_sync.h"

struct sim_sync {
  struct vk_sync vk;
  struct util_queue_fence fence;
};
static VkResult sync_init(struct vk_device *dev, struct vk_sync *sync,
                          uint64_t value) {
  struct sim_sync *s = (struct sim_sync *)sync;
  util_queue_fence_init(&s->fence);
  if (!value) util_queue_fence_reset(&s->fence);
  return VK_SUCCESS;
}
static void sync_finish(struct vk_device *dev, struct vk_sync *sync) {
  struct sim_sync *s = (struct sim_sync *)sync;
  if (!util_queue_fence_is_signalled(&s->fence))
    util_queue_fence_signal(&s->fence);
  util_queue_fence_destroy(&s->fence);
}
static VkResult sync_reset(struct vk_device *dev, struct vk_sync *sync) {
  struct sim_sync *s = (struct sim_sync *)sync;
  if (util_queue_fence_is_signalled(&s->fence))
    util_queue_fence_reset(&s->fence);
  return VK_SUCCESS;
}
static VkResult sync_signal(struct vk_device *dev, struct vk_sync *sync,
                            uint64_t value) {
  util_queue_fence_signal(&((struct sim_sync *)sync)->fence);
  return VK_SUCCESS;
}
static VkResult sync_wait(struct vk_device *dev, struct vk_sync *sync,
                          uint64_t value, enum vk_sync_wait_flags flags,
                          uint64_t timeout) {
  return util_queue_fence_wait_timeout(&((struct sim_sync *)sync)->fence,
                                       timeout)
             ? VK_SUCCESS
             : VK_TIMEOUT;
}
static const struct vk_sync_type sync_type = {
    .size = sizeof(struct sim_sync),
    .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_CPU_RESET |
                VK_SYNC_FEATURE_CPU_SIGNAL | VK_SYNC_FEATURE_CPU_WAIT |
                VK_SYNC_FEATURE_GPU_WAIT,
    .init = sync_init,
    .finish = sync_finish,
    .signal = sync_signal,
    .reset = sync_reset,
    .wait = sync_wait,
};
static const struct vk_sync_type *const sync_types[] = {&sync_type, NULL};

static const struct vk_command_buffer_ops command_ops;
static VkResult command_create(struct vk_command_pool *pool,
                               VkCommandBufferLevel level,
                               struct vk_command_buffer **out) {
  struct vk_command_buffer *cmd = vk_zalloc(&pool->alloc, sizeof(*cmd), 8,
                                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
  if (!cmd) return VK_ERROR_OUT_OF_HOST_MEMORY;
  VkResult r = vk_command_buffer_init(pool, cmd, &command_ops, level);
  if (r == VK_SUCCESS)
    *out = cmd;
  else
    vk_free(&pool->alloc, cmd);
  return r;
}
static void command_reset(struct vk_command_buffer *cmd,
                          VkCommandBufferResetFlags flags) {
  vk_command_buffer_reset(cmd);
}
static void command_destroy(struct vk_command_buffer *cmd) {
  struct vk_command_pool *pool = cmd->pool;
  vk_command_buffer_finish(cmd);
  vk_free(&pool->alloc, cmd);
}
static const struct vk_command_buffer_ops command_ops = {
    .create = command_create,
    .reset = command_reset,
    .destroy = command_destroy,
};
static VkResult begin(VkCommandBuffer cmd,
                      const VkCommandBufferBeginInfo *info) {
  vk_command_buffer_begin(vk_command_buffer_from_handle(cmd), info);
  return VK_SUCCESS;
}
static VkResult end(VkCommandBuffer cmd) {
  return vk_command_buffer_end(vk_command_buffer_from_handle(cmd));
}

// vk_device_init supplies common Mesa implementations for these APIs. They
// depend on a hardware shader backend or on a command the simulator lacks.
static VkResult unsupported_pipeline(const char *api, uint32_t count,
                                     VkPipeline *out) {
  for (uint32_t i = 0; i < count; ++i) out[i] = VK_NULL_HANDLE;
  fprintf(stderr, "NVK_SIM_UNSUPPORTED api=%s reason=rt_pipelines_only\n", api);
  return VK_ERROR_FEATURE_NOT_PRESENT;
}
static VkResult compute_pipelines(VkDevice h, VkPipelineCache cache,
                                  uint32_t count,
                                  const VkComputePipelineCreateInfo *infos,
                                  const VkAllocationCallbacks *a,
                                  VkPipeline *out) {
  return unsupported_pipeline("vkCreateComputePipelines", count, out);
}
static VkResult graphics_pipelines(VkDevice h, VkPipelineCache cache,
                                   uint32_t count,
                                   const VkGraphicsPipelineCreateInfo *infos,
                                   const VkAllocationCallbacks *a,
                                   VkPipeline *out) {
  return unsupported_pipeline("vkCreateGraphicsPipelines", count, out);
}
static void unsupported_command(VkCommandBuffer h, const char *api) {
  fprintf(stderr, "NVK_SIM_UNSUPPORTED api=%s reason=unsupported_command\n", api);
  vk_command_buffer_set_error(vk_command_buffer_from_handle(h),
                              VK_ERROR_FEATURE_NOT_PRESENT);
}
static void dispatch_base(VkCommandBuffer h, uint32_t bx, uint32_t by,
                          uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
  unsupported_command(h, "vkCmdDispatchBase");
}
static void dispatch_indirect(VkCommandBuffer h, VkBuffer b, VkDeviceSize off) {
  unsupported_command(h, "vkCmdDispatchIndirect");
}
static void blit(VkCommandBuffer h, const VkBlitImageInfo2 *info) {
  unsupported_command(h, "vkCmdBlitImage2");
}
static void resolve(VkCommandBuffer h, const VkResolveImageInfo2 *info) {
  unsupported_command(h, "vkCmdResolveImage2");
}
static VkResult submit(struct vk_queue *queue, struct vk_queue_submit *s) {
  struct sim_device *dev = (struct sim_device *)queue->base.device;
  VkResult r = vk_sync_wait_many(&dev->nvk.vk, s->wait_count, s->waits,
                                 VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
  if (r != VK_SUCCESS) return r;
  for (uint32_t i = 0; i < s->command_buffer_count; ++i) {
    struct sim_rt_state state = {0};
    list_for_each_entry(struct vk_cmd_queue_entry, cmd,
                        &s->command_buffers[i]->cmd_queue.cmds, cmd_link) {
      switch (cmd->type) {
        case VK_CMD_PIPELINE_BARRIER2:
          break;  // Prior synchronous commands have completed.
        case VK_CMD_COPY_BUFFER2:
        case VK_CMD_COPY_BUFFER_TO_IMAGE2:
        case VK_CMD_COPY_IMAGE_TO_BUFFER2:
        case VK_CMD_COPY_IMAGE2:
          r = sim_execute_copy(dev, cmd);
          break;
        default:
          r = sim_execute_rt(dev, cmd, &state);
          break;
      }
      if (r != VK_SUCCESS) {
        fprintf(stderr, "NVK_SIM_SUBMIT_ERROR command=%s result=%d\n",
                vk_cmd_queue_type_names[cmd->type], r);
        return vk_errorf(&dev->nvk, r, "NVK simulator submit failed at %s",
                         vk_cmd_queue_type_names[cmd->type]);
      }
    }
  }
  for (uint32_t i = 0; i < s->signal_count; ++i) {
    r = vk_sync_signal(&dev->nvk.vk, s->signals[i].sync,
                       s->signals[i].signal_value);
    if (r != VK_SUCCESS) return r;
  }
  return VK_SUCCESS;
}
static void destroy(VkDevice h, const VkAllocationCallbacks *alloc) {
  if (!h) return;
  struct sim_device *dev = sim_device(h);
  vk_queue_finish(&dev->nvk.queue.vk);
  simple_mtx_destroy(&dev->memory_lock);
  struct vk_instance *instance = dev->nvk.vk.physical->instance;
  vk_device_finish(&dev->nvk.vk);
  vk_free2(&instance->alloc, alloc, dev);
}
static VkResult create(VkPhysicalDevice h, const VkDeviceCreateInfo *info,
                       const VkAllocationCallbacks *alloc, VkDevice *out) {
  struct nvk_physical_device *pdev = nvk_physical_device_from_handle(h);
  if (info->queueCreateInfoCount != 1 ||
      info->pQueueCreateInfos[0].queueFamilyIndex ||
      info->pQueueCreateInfos[0].queueCount != 1)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  struct sim_device *dev =
      vk_zalloc2(&pdev->vk.instance->alloc, alloc, sizeof(*dev), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
  if (!dev) return VK_ERROR_OUT_OF_HOST_MEMORY;
  struct vk_device_dispatch_table d = {0};
  struct vk_device_dispatch_table enqueue;
  vk_device_dispatch_table_from_entrypoints(
      &enqueue, &vk_cmd_enqueue_device_entrypoints, true);
  d.DestroyDevice = destroy;
  d.BeginCommandBuffer = begin;
  d.EndCommandBuffer = end;
  d.CreateComputePipelines = compute_pipelines;
  d.CreateGraphicsPipelines = graphics_pipelines;
  d.CmdDispatchBase = dispatch_base;
  d.CmdDispatchIndirect = dispatch_indirect;
  d.CmdBlitImage2 = blit;
  d.CmdResolveImage2 = resolve;
  d.CmdCopyBuffer2 = enqueue.CmdCopyBuffer2;
  d.CmdCopyImage2 = enqueue.CmdCopyImage2;
  d.CmdCopyBufferToImage2 = enqueue.CmdCopyBufferToImage2;
  d.CmdCopyImageToBuffer2 = enqueue.CmdCopyImageToBuffer2;
  d.CmdPipelineBarrier2 = enqueue.CmdPipelineBarrier2;
  d.CmdBindPipeline = enqueue.CmdBindPipeline;
  d.CmdPushConstants = enqueue.CmdPushConstants;
  d.CmdBindDescriptorSets = enqueue.CmdBindDescriptorSets;
  d.CmdTraceRaysKHR = enqueue.CmdTraceRaysKHR;
  d.CmdSetRayTracingPipelineStackSizeKHR =
      enqueue.CmdSetRayTracingPipelineStackSizeKHR;
  d.CmdBuildAccelerationStructuresKHR =
      enqueue.CmdBuildAccelerationStructuresKHR;
  d.CmdCopyAccelerationStructureKHR = enqueue.CmdCopyAccelerationStructureKHR;
  d.CmdWriteAccelerationStructuresPropertiesKHR =
      enqueue.CmdWriteAccelerationStructuresPropertiesKHR;
  d.CmdResetQueryPool = enqueue.CmdResetQueryPool;
  d.CmdCopyQueryPoolResults = enqueue.CmdCopyQueryPoolResults;
  sim_resource_dispatch(&d);
  sim_rt_dispatch(&d);
  VkResult r = vk_device_init(&dev->nvk.vk, &pdev->vk, &d, info, alloc);
  if (r != VK_SUCCESS) goto fail;
  dev->nvk.vk.command_buffer_ops = &command_ops;
  list_inithead(&dev->allocations);
  list_inithead(&dev->as_objects);
  simple_mtx_init(&dev->memory_lock, mtx_plain);
  r = vk_queue_init(&dev->nvk.queue.vk, &dev->nvk.vk, info->pQueueCreateInfos,
                    0);
  if (r != VK_SUCCESS) {
    simple_mtx_destroy(&dev->memory_lock);
    vk_device_finish(&dev->nvk.vk);
    goto fail;
  }
  dev->nvk.queue.vk.driver_submit = submit;
  *out = nvk_device_to_handle(&dev->nvk);
  fprintf(stderr,
          "NVK_SIM_DEVICE submit=vulkan rtcore_bvh=1 descriptor_stride=64 "
          "sm=%u chipset=%x\n", pdev->info.sm, pdev->info.chipset);
  return VK_SUCCESS;
fail:
  vk_free2(&pdev->vk.instance->alloc, alloc, dev);
  return r;
}
VkResult __real_nvk_create_drm_physical_device(struct vk_instance *,
                                               struct _drmDevice *,
                                               struct vk_physical_device **);
VkResult __wrap_nvk_create_drm_physical_device(struct vk_instance *,
                                               struct _drmDevice *,
                                               struct vk_physical_device **);
VkResult __wrap_nvk_create_drm_physical_device(
    struct vk_instance *inst, struct _drmDevice *drm,
    struct vk_physical_device **out) {
  VkResult r = __real_nvk_create_drm_physical_device(inst, drm, out);
  if (r != VK_SUCCESS) return r;
  struct vk_physical_device *vk = *out;
  struct nvk_physical_device *pdev =
      container_of(vk, struct nvk_physical_device, vk);
  if (pdev->info.chipset != VSIM_RT_CHIPSET || pdev->info.sm != VSIM_RT_SM ||
      vk->properties.deviceID != VSIM_RT_PCI_DEVICE) {
    fprintf(stderr, "NVK_SIM_TARGET_ERROR chipset=%x sm=%u pci=%04x expected=GB206_SM120\n",
            pdev->info.chipset, pdev->info.sm, vk->properties.deviceID);
    nvk_physical_device_destroy(vk);
    *out = NULL;
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  }
  vk->supported_extensions = (struct vk_device_extension_table){
      .KHR_acceleration_structure = true,
      .KHR_ray_tracing_pipeline = true,
      .KHR_deferred_host_operations = true,
      .KHR_buffer_device_address = true,
      .KHR_spirv_1_4 = true,
      .KHR_shader_float_controls = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_bind_memory2 = true,
  };
  vk->supported_features = (struct vk_features){
      .hostQueryReset = true,
      .bufferDeviceAddress = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .accelerationStructure = true,
      .rayTracingPipeline = true,
  };
  vk->properties.apiVersion = VK_API_VERSION_1_2;
  snprintf(vk->properties.deviceName, sizeof(vk->properties.deviceName),
           "NVK Vulkan-Sim (GB206 SM120)");
  vk->properties.shaderGroupHandleSize = 32;
  vk->properties.shaderGroupHandleAlignment = 16;
  vk->properties.shaderGroupBaseAlignment = 16;
  vk->properties.maxShaderGroupStride = 4096;
  vk->properties.maxBoundDescriptorSets = VSIM_SET_COUNT;
  vk->properties.maxPushConstantsSize = VSIM_PUSH_SIZE;
  vk->properties.maxRayRecursionDepth = 8;
  vk->properties.maxRayDispatchInvocationCount = 1u << 30;
  vk->properties.maxRayHitAttributeSize = VSIM_RT_MAX_HIT_ATTRIBUTE_BYTES;
  vk->properties.maxPerStageDescriptorAccelerationStructures =
      SIM_MAX_AS_DESCRIPTORS;
  vk->properties.maxDescriptorSetAccelerationStructures =
      SIM_MAX_AS_DESCRIPTORS;
  vk->properties.minAccelerationStructureScratchOffsetAlignment = 256;
  vk->properties.maxGeometryCount = vk->properties.maxInstanceCount =
      vk->properties.maxPrimitiveCount = UINT32_MAX;
  vk->properties.maxSamplerAnisotropy = 1;
  vk->properties.maxSamplerLodBias = 0;
  vk->properties.sampledImageColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
  vk->properties.storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;
  // TraceRays and AS builds require a compute-capable queue. A compute
  // pipeline still has no executable representation in this RT backend.
  pdev->queue_family_count = 1;
  pdev->queue_families[0].queue_count = 1;
  pdev->queue_families[0].queue_flags =
      VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
  pdev->mem_type_count = 1;
  pdev->mem_types[0] = (VkMemoryType){VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                      0};
  vk->supported_sync_types = sync_types;
  vk->dispatch_table.CreateDevice = create;
  sim_format_dispatch(&vk->dispatch_table);
  return VK_SUCCESS;
}
