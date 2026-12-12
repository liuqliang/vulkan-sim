// LD_PRELOAD adapter for the single-pipeline offscreen RayTracer fixtures.
// Query valid group members and optionally record an explicit stack budget.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static PFN_vkCreateRayTracingPipelinesKHR create_rt;
static PFN_vkGetRayTracingShaderGroupStackSizeKHR query_stack;
static PFN_vkCmdSetRayTracingPipelineStackSizeKHR set_stack;
static PFN_vkCmdTraceRaysKHR trace;
static const char *requested;

static VkResult create(VkDevice dev, VkDeferredOperationKHR deferred,
                       VkPipelineCache cache, uint32_t count,
                       const VkRayTracingPipelineCreateInfoKHR *in,
                       const VkAllocationCallbacks *allocator,
                       VkPipeline *out) {
  if (count != 1 || in->pDynamicState || !query_stack || !set_stack)
    abort();
  VkDynamicState state = VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
  VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &state};
  VkRayTracingPipelineCreateInfoKHR info = *in;
  requested = getenv("NVK_TEST_STACK");
  if (requested)
    info.pDynamicState = &dyn;
  VkResult result = create_rt(dev, deferred, cache, 1, &info, allocator, out);
  if (result != VK_SUCCESS)
    return result;
  for (uint32_t i = 0; i < info.groupCount; ++i) {
    const VkRayTracingShaderGroupCreateInfoKHR *g = &info.pGroups[i];
    const uint32_t index[] = {g->generalShader, g->closestHitShader,
                              g->anyHitShader, g->intersectionShader};
    for (uint32_t slot = 0; slot < 4; ++slot) {
      if (index[slot] == VK_SHADER_UNUSED_KHR)
        continue;
      VkDeviceSize bytes =
          query_stack(dev, *out, i, (VkShaderGroupShaderKHR)slot);
      fprintf(stderr,
              "STACK_QUERY group=%u slot=%u stage=%u type=%u bytes=%llu\n", i,
              slot, index[slot], info.pStages[index[slot]].stage,
              (unsigned long long)bytes);
    }
  }
  return result;
}

static void dispatch(VkCommandBuffer cmd,
                     const VkStridedDeviceAddressRegionKHR *r,
                     const VkStridedDeviceAddressRegionKHR *m,
                     const VkStridedDeviceAddressRegionKHR *h,
                     const VkStridedDeviceAddressRegionKHR *c, uint32_t w,
                     uint32_t height, uint32_t depth) {
  if (requested) {
    char *end;
    unsigned long bytes = strtoul(requested, &end, 10);
    if (!*requested || *end || bytes > UINT32_MAX)
      abort();
    set_stack(cmd, 1); // overwritten before trace
    set_stack(cmd, (uint32_t)bytes);
  }
  trace(cmd, r, m, h, c, w, height, depth);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                             const char *name) {
  PFN_vkGetDeviceProcAddr get =
      (PFN_vkGetDeviceProcAddr)dlsym(RTLD_NEXT, "vkGetDeviceProcAddr");
  PFN_vkVoidFunction fn = get(device, name);
  if (fn && !strcmp(name, "vkCreateRayTracingPipelinesKHR")) {
    create_rt = (PFN_vkCreateRayTracingPipelinesKHR)fn;
    query_stack = (PFN_vkGetRayTracingShaderGroupStackSizeKHR)get(
        device, "vkGetRayTracingShaderGroupStackSizeKHR");
    set_stack = (PFN_vkCmdSetRayTracingPipelineStackSizeKHR)get(
        device, "vkCmdSetRayTracingPipelineStackSizeKHR");
    return (PFN_vkVoidFunction)create;
  }
  if (fn && !strcmp(name, "vkCmdTraceRaysKHR")) {
    trace = (PFN_vkCmdTraceRaysKHR)fn;
    return (PFN_vkVoidFunction)dispatch;
  }
  return fn;
}
