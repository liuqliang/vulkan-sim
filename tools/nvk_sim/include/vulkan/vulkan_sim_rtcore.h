#ifndef VULKAN_SIM_RTCORE_H
#define VULKAN_SIM_RTCORE_H

#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Simulator-private pNext contract. This is not a Khronos extension and must
 * not be used with a non-Vulkan-Sim implementation. */
#define VK_STRUCTURE_TYPE_VULKAN_SIM_RTCORE_EXECUTION_MODE_CREATE_INFO         \
  ((VkStructureType)0x7fff5254)

typedef enum VkVulkanSimRtcoreExecutionMode {
  VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_RESIDENT_MEGAKERNEL = 0,
  VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_CONTINUATION_MEGAKERNEL = 1,
  VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_MAX_ENUM = 0x7fffffff
} VkVulkanSimRtcoreExecutionMode;

typedef struct VkVulkanSimRtcoreExecutionModeCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkVulkanSimRtcoreExecutionMode executionMode;
} VkVulkanSimRtcoreExecutionModeCreateInfo;

#ifdef __cplusplus
}
#endif

#endif
