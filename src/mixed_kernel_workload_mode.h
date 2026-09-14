#ifndef VULKAN_SIM_MIXED_KERNEL_WORKLOAD_MODE_H
#define VULKAN_SIM_MIXED_KERNEL_WORKLOAD_MODE_H

#include <stdlib.h>

// Both default-off frontends use concurrent streams and per-kernel retirement.
inline bool mixed_kernel_workload_mode_active() {
  const char *manifest = getenv("VULKAN_SIM_WORKLOAD_MANIFEST");
  const char *probe = getenv("VULKAN_SIM_MIXED_KERNEL_PROBE_PTX");
  return (manifest && manifest[0]) || (probe && probe[0]);
}

#endif  // VULKAN_SIM_MIXED_KERNEL_WORKLOAD_MODE_H
