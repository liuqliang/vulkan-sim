#ifndef VSIM_RTCORE_EXECUTION_MODE_H
#define VSIM_RTCORE_EXECUTION_MODE_H

#include "vulkan/vulkan_sim_rtcore.h"

#include <stdbool.h>
#include <string.h>

enum vsim_rtcore_mode_status {
   VSIM_RTCORE_MODE_OK = 0,
   VSIM_RTCORE_MODE_INVALID_VALUE,
   VSIM_RTCORE_MODE_DUPLICATE_INFO,
   VSIM_RTCORE_MODE_UNAVAILABLE,
};

static inline const char *
vsim_rtcore_execution_mode_name(uint32_t mode)
{
   switch (mode) {
   case VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_RESIDENT_MEGAKERNEL:
      return "resident-megakernel";
   case VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_CONTINUATION_MEGAKERNEL:
      return "continuation-megakernel";
   default:
      return "invalid";
   }
}

static inline bool
vsim_rtcore_execution_mode_parse(const char *name, uint32_t *mode_out)
{
   if (!name || !mode_out)
      return false;
   for (uint32_t mode = 0; mode <= VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_CONTINUATION_MEGAKERNEL;
        ++mode) {
      if (!strcmp(name, vsim_rtcore_execution_mode_name(mode))) {
         *mode_out = mode;
         return true;
      }
   }
   return false;
}

/* The choice is copied from one pipeline create request. There is no process
 * global setter and no mutable last-launch state. */
static inline enum vsim_rtcore_mode_status
vsim_rtcore_execution_mode_from_pipeline(const VkRayTracingPipelineCreateInfoKHR *info,
                                        uint32_t *mode_out)
{
   if (!info || !mode_out)
      return VSIM_RTCORE_MODE_INVALID_VALUE;

   const VkVulkanSimRtcoreExecutionModeCreateInfo *selected = NULL;
   for (const VkBaseInStructure *node = info->pNext; node; node = node->pNext) {
      if (node->sType != VK_STRUCTURE_TYPE_VULKAN_SIM_RTCORE_EXECUTION_MODE_CREATE_INFO)
         continue;
      if (selected)
         return VSIM_RTCORE_MODE_DUPLICATE_INFO;
      selected = (const VkVulkanSimRtcoreExecutionModeCreateInfo *)node;
   }

   const uint32_t mode =
      selected ? selected->executionMode : VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_RESIDENT_MEGAKERNEL;
   if (mode > VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_CONTINUATION_MEGAKERNEL)
      return VSIM_RTCORE_MODE_INVALID_VALUE;
   if (mode == VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_CONTINUATION_MEGAKERNEL)
      return VSIM_RTCORE_MODE_UNAVAILABLE;
   *mode_out = mode;
   return VSIM_RTCORE_MODE_OK;
}

#endif
