#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(expr)                                                \
  do {                                                             \
    if (!(expr)) {                                                 \
      fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr); \
      exit(1);                                                     \
    }                                                              \
  } while (0)
#define OK(expr) CHECK((expr) == VK_SUCCESS)
#define INFO(name) .sType = VK_STRUCTURE_TYPE_##name
struct buffer {
  VkBuffer handle;
  VkDeviceMemory memory;
  VkDeviceAddress address;
  VkDeviceSize size;
};
struct image {
  VkImage handle;
  VkImageView view;
  VkDeviceMemory memory;
};
struct acceleration {
  VkAccelerationStructureKHR handle;
  struct buffer store, scratch;
  VkAccelerationStructureGeometryKHR geometry;
  VkAccelerationStructureBuildGeometryInfoKHR build;
};
static VkDevice dev;
static VkDeviceSize scratch_alignment = 1;
static VkPhysicalDeviceMemoryProperties memory_props;
static PFN_vkCreateAccelerationStructureKHR create_as;
static PFN_vkDestroyAccelerationStructureKHR destroy_as;
static PFN_vkGetAccelerationStructureBuildSizesKHR as_sizes;
static PFN_vkGetAccelerationStructureDeviceAddressKHR as_address;
static PFN_vkCmdBuildAccelerationStructuresKHR cmd_build;
static PFN_vkCreateRayTracingPipelinesKHR create_pipelines;
static PFN_vkGetRayTracingShaderGroupHandlesKHR get_handles;
static PFN_vkCmdTraceRaysKHR trace;
static VkDeviceMemory allocate(VkMemoryRequirements req, VkBool32 needs_address,
                               bool host) {
  const VkMemoryPropertyFlags flags =
      host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
           : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  unsigned i = 0;
  while (i < memory_props.memoryTypeCount &&
         (!(req.memoryTypeBits & (1u << i)) ||
          (memory_props.memoryTypes[i].propertyFlags & flags) != flags))
    ++i;
  CHECK(i < memory_props.memoryTypeCount);
  VkMemoryAllocateFlagsInfo address = {
      INFO(MEMORY_ALLOCATE_FLAGS_INFO),
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
  VkMemoryAllocateInfo info = {
      INFO(MEMORY_ALLOCATE_INFO), .pNext = needs_address ? &address : NULL,
      .allocationSize = req.size, .memoryTypeIndex = i};
  VkDeviceMemory mem;
  OK(vkAllocateMemory(dev, &info, NULL, &mem));
  return mem;
}

static struct buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
  struct buffer b = {.size = size};
  VkBufferCreateInfo info = {INFO(BUFFER_CREATE_INFO), .size = size,
                             .usage = usage};
  OK(vkCreateBuffer(dev, &info, NULL, &b.handle));
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev, b.handle, &req);
  b.memory = allocate(
      req, usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      !(usage & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
  OK(vkBindBufferMemory(dev, b.handle, b.memory, 0));
  if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
    VkBufferDeviceAddressInfo address = {INFO(BUFFER_DEVICE_ADDRESS_INFO),
                                         .buffer = b.handle};
    b.address = vkGetBufferDeviceAddress(dev, &address);
    CHECK(b.address);
  }
  return b;
}
static void upload(struct buffer b, const void *src, size_t size) {
  void *dst;
  OK(vkMapMemory(dev, b.memory, 0, size, 0, &dst));
  memcpy(dst, src, size);
  vkUnmapMemory(dev, b.memory);
}
static void drop_buffer(struct buffer b) {
  vkDestroyBuffer(dev, b.handle, NULL);
  vkFreeMemory(dev, b.memory, NULL);
}
static struct image output_image_level(unsigned width, unsigned height,
                                       unsigned mip) {
  struct image img;
  VkImageCreateInfo ci = {
      INFO(IMAGE_CREATE_INFO),
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      .extent = {width, height, 1},
      .mipLevels = mip + 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
  OK(vkCreateImage(dev, &ci, NULL, &img.handle));
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(dev, img.handle, &req);
  img.memory = allocate(req, VK_FALSE, false);
  OK(vkBindImageMemory(dev, img.handle, img.memory, 0));
  VkImageViewCreateInfo vi = {
      INFO(IMAGE_VIEW_CREATE_INFO), .image = img.handle,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ci.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1}};
  OK(vkCreateImageView(dev, &vi, NULL, &img.view));
  return img;
}
static struct image output_image(void) {
  return output_image_level(WIDTH, HEIGHT, 0);
}
static void prepare_as_build(struct acceleration *a,
                             VkAccelerationStructureTypeKHR type,
                             uint32_t count,
                             VkBuildAccelerationStructureFlagsKHR flags) {
  a->build = (VkAccelerationStructureBuildGeometryInfoKHR){
      INFO(ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR), .type = type,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1, .pGeometries = &a->geometry};
  a->build.flags = flags;
  VkAccelerationStructureBuildSizesInfoKHR sizes = {
      INFO(ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR)};
  as_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &a->build,
           &count, &sizes);
  a->store = buffer(sizes.accelerationStructureSize,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  VkDeviceSize scratch = sizes.buildScratchSize > sizes.updateScratchSize
                             ? sizes.buildScratchSize
                             : sizes.updateScratchSize;
  a->scratch = buffer(scratch + scratch_alignment - 1,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  VkAccelerationStructureCreateInfoKHR ci = {
      INFO(ACCELERATION_STRUCTURE_CREATE_INFO_KHR), .buffer = a->store.handle,
      .size = sizes.accelerationStructureSize, .type = type};
  OK(create_as(dev, &ci, NULL, &a->handle));
  a->build.dstAccelerationStructure = a->handle;
  a->build.scratchData.deviceAddress =
      (a->scratch.address + scratch_alignment - 1) & ~(scratch_alignment - 1);
}

static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage,
                    VkAccessFlags src, VkPipelineStageFlags dst_stage,
                    VkAccessFlags dst) {
  VkMemoryBarrier b = {INFO(MEMORY_BARRIER), .srcAccessMask = src,
                       .dstAccessMask = dst};
  vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &b, 0, NULL, 0, NULL);
}

static VkShaderModule module(const char *file) {
  FILE *f = fopen(file, "rb");
  CHECK(f && fseek(f, 0, SEEK_END) == 0);
  long size = ftell(f);
  CHECK(size > 0 && size % 4 == 0 && fseek(f, 0, SEEK_SET) == 0);
  uint32_t *data = malloc(size);
  CHECK(data && fread(data, 1, size, f) == (size_t)size && fclose(f) == 0);
  VkShaderModuleCreateInfo ci = {INFO(SHADER_MODULE_CREATE_INFO),
                                 .codeSize = size, .pCode = data};
  VkShaderModule m;
  OK(vkCreateShaderModule(dev, &ci, NULL, &m));
  free(data);
  return m;
}
