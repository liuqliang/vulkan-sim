// Host interface between the Vulkan driver and the blocking RT dispatch.
#ifndef VSIM_DRIVER_H
#define VSIM_DRIVER_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Set 4 is reserved for per-stage push constant storage in the simulator.
enum { VSIM_SET_COUNT=4, VSIM_BINDINGS=32, VSIM_PUSH_BASE=128,
       VSIM_RT_STAGES=6, VSIM_PUSH_SIZE=128,
       VSIM_RAYGEN_SLOT=VSIM_PUSH_BASE+VSIM_RT_STAGES };
// Byte offsets in the GPU records read by compiled RT shaders.
enum { VSIM_DESCRIPTOR_STRIDE = 64, VSIM_IMAGE_EXTENT_OFFSET = 24,
       VSIM_BUFFER_RANGE_OFFSET = 40, VSIM_SAMPLED_INFO_OFFSET = 40 };
enum { VSIM_VIEW_ARRAY = 1, VSIM_VIEW_CUBE = 2, VSIM_MIP_LINEAR = 4 };
struct vsim_sampled_info {
  uint64_t layer_stride;
  uint32_t layers;
  uint16_t levels, flags;
  float min_lod, max_lod;
};
enum vsim_resource_kind {
  VSIM_UNBOUND,
  VSIM_BUFFER,
  VSIM_STORAGE,
  VSIM_SAMPLED,
  VSIM_AS,
  VSIM_PUSH
};
struct vsim_resource {
  uint64_t base, size, offset, row_stride;
  uint32_t width, height, format, type;
  // Optional host identity for an AS built with the RTcore BVH packer.
  const void *as_host;
  struct vsim_sampled_info sampled;
};
struct vsim_resources {
  const void *set;
  uint32_t (*count)(const void *set, uint32_t binding);
  bool (*read)(const void *set, uint32_t binding, uint32_t element,
               struct vsim_resource *out);
};
struct vsim_sbt {
  const void *host;
  uint64_t device, stride, size;
};
struct vsim_continuation {
  uint32_t version, trace_depth, callable_depth, report_depth;
  uint32_t trace_frame_bytes, callable_frame_bytes, report_frame_bytes;
  uint32_t stack_bytes_per_lane, ccs_depth_class;
};
struct vsim_dispatch {
  struct vsim_resources resources;
  struct vsim_sbt sbt[4]; // raygen, miss, hit, callable
  struct vsim_continuation continuation;
  uint32_t width, height, depth, execution_mode, compiled_execution_mode;
  bool queue_owns_completion;
};
void vsim_trace_rays(const struct vsim_dispatch *dispatch);
// Optional validation state is passed only by the NVK simulator. Preserve the
// shared dispatch layout for the original Lavapipe client.
struct vsim_rt_limits {
  uint64_t stack_bytes;
  const struct vsim_sbt *tables;
  const void *pipeline;
  bool (*valid_group)(const void *pipeline, unsigned region, const void *handle);
};
void vsim_trace_rays_checked(const struct vsim_dispatch *dispatch,
                             const struct vsim_rt_limits *limits);
void vsim_unregister_shader(uint32_t stage_id);
void vsim_release_memory(uint64_t address);
void *gpgpusim_allocBuffer(void *host, uint64_t size);
#ifdef __cplusplus
}
#endif
#endif
