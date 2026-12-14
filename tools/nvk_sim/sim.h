#ifndef NVK_SIM_H
#define NVK_SIM_H
#include <pthread.h>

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
#include "vk_sampler.h"
#include "vk_sync.h"
#include "vsim_driver.h"

// CUDA-Sim owns one module registry, allocator and RT unit per process.
extern pthread_mutex_t sim_runtime_lock;

// Scalar AS descriptors occupy independent bindings across the bound RT sets.
#define SIM_MAX_AS_DESCRIPTORS 16u

struct sim_device {
  struct nvk_device nvk;
  struct list_head allocations, as_objects;
  uint64_t next_as_id;
  simple_mtx_t memory_lock;
};
struct sim_memory {
  struct vk_device_memory vk;
  struct list_head link;
  uint8_t *host;
  uint64_t address;
};
struct sim_sampler {
  struct vk_sampler vk;
  struct vk_sampler_state state;
};
struct sim_level {
  uint64_t offset, pitch;
  uint32_t width, height;
};
struct sim_image {
  struct nvk_image nvk;
  struct sim_level levels[32];
  uint64_t size, layer_stride, address;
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
void sim_format_dispatch(struct vk_physical_device_dispatch_table *d);
unsigned sim_vertex_width(VkFormat format);

void *sim_as_host(VkAccelerationStructureKHR h);
VkResult sim_execute_as(struct sim_device *, const struct vk_cmd_queue_entry *);
void sim_as_dispatch(struct vk_device_dispatch_table *);
void sim_descriptor_dispatch(struct vk_device_dispatch_table *d);
void sim_rt_dispatch(struct vk_device_dispatch_table *d);
struct sim_rt_state {
  VkPipeline pipeline;
  struct {
    VkDescriptorSet set;
    uint32_t dynamic[VSIM_BINDINGS];
  } sets[VSIM_SET_COUNT];
  uint8_t push[VSIM_RT_STAGES][VSIM_PUSH_SIZE];
  bool pushed[VSIM_RT_STAGES];
  struct vsim_sbt raygen_record;
  bool stack_set;
  uint32_t stack_bytes;
};
struct vsim_resources sim_resources(const struct sim_rt_state *state);
VkResult sim_bind_sets(struct sim_rt_state *state,
                       const struct vk_cmd_bind_descriptor_sets *info);
VkResult sim_execute_rt(struct sim_device *dev,
                        const struct vk_cmd_queue_entry *cmd,
                        struct sim_rt_state *state);
VkResult sim_execute_copy(struct sim_device *dev,
                          const struct vk_cmd_queue_entry *cmd);
#endif
