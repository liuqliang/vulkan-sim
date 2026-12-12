#ifndef NVK_SIM_H
#define NVK_SIM_H
#include "nvk_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_image.h"
#include "nvk_physical_device.h"
#include "util/list.h"
#include "vk_cmd_queue.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_device_memory.h"
#include "vk_image.h"
#include "vk_sync.h"
#include "vsim_driver.h"

#include <pthread.h>

// CUDA-Sim owns one module registry, allocator and RT unit per process.
extern pthread_mutex_t sim_runtime_lock;

// Scalar AS descriptors occupy independent bindings in the single RT set.
#define SIM_MAX_AS_DESCRIPTORS 16u

struct sim_device {
  struct nvk_device nvk;
  struct list_head allocations;
  simple_mtx_t memory_lock;
};
struct sim_memory {
  struct vk_device_memory vk;
  struct list_head link;
  uint8_t *host;
  uint64_t address;
};
struct sim_image {
  struct nvk_image nvk;
  uint64_t size, pitch, address;
  uint8_t *host;
  unsigned texel_size;
};
static inline struct sim_device *sim_device(VkDevice h) {
  return (struct sim_device *)nvk_device_from_handle(h);
}
static inline struct sim_image *sim_image(VkImage h) {
  return (struct sim_image *)nvk_image_from_handle(h);
}
void *sim_map(struct sim_device *dev, uint64_t address, uint64_t size);
void sim_resource_dispatch(struct vk_device_dispatch_table *d);
struct vsim_resources sim_resources(VkDescriptorSet h);
void *sim_as_host(VkAccelerationStructureKHR h);
void sim_descriptor_dispatch(struct vk_device_dispatch_table *d);
void sim_rt_dispatch(struct vk_device_dispatch_table *d);
struct sim_rt_state {
  VkPipeline pipeline;
  VkDescriptorSet set;
  bool stack_set;
  uint32_t stack_bytes;
};
VkResult sim_execute_rt(struct sim_device *dev,
                        const struct vk_cmd_queue_entry *cmd,
                        struct sim_rt_state *state);
VkResult sim_execute_copy(struct sim_device *dev,
                          const struct vk_cmd_queue_entry *cmd);
#endif
