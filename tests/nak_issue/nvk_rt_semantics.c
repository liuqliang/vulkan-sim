// One warp. All lanes hit the same triangle unless masked, culled or ignored.
enum { WIDTH = 21, HEIGHT = 1, PLANE_BYTES = WIDTH * HEIGHT * 16 };
#include "nvk_probe.h"
int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "flags";
  const bool first = !strcmp(mode, "callfirst") || !strcmp(mode, "empty");
  const bool record = !strncmp(mode, "record", 6);
  const bool swap = !strcmp(mode, "record-swap");
  const bool short_hit = !strcmp(mode, "record-short");
  const bool callable = first || !strcmp(mode, "calllast") || record;
  const unsigned nstage = 4 + callable, ngroup = 3 + callable;
  const unsigned entry[] = {first, 1 + first, 2 + first, 3 + first,
                            first ? 0 : 4};
  VkApplicationInfo ai = {INFO(APPLICATION_INFO),
                          .apiVersion = VK_API_VERSION_1_2};
  VkInstanceCreateInfo ic = {INFO(INSTANCE_CREATE_INFO),
                             .pApplicationInfo = &ai};
  VkInstance instance;
  OK(vkCreateInstance(&ic, NULL, &instance));
  VkPhysicalDevice pd;
  uint32_t count = 1;
  OK(vkEnumeratePhysicalDevices(instance, &count, &pd));
  CHECK(count == 1);
  VkPhysicalDeviceAccelerationStructurePropertiesKHR as_limits = {
      INFO(PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR)};
  VkPhysicalDeviceDriverProperties driver = {
      INFO(PHYSICAL_DEVICE_DRIVER_PROPERTIES), .pNext = &as_limits};
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR props = {
      INFO(PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR),
      .pNext = &driver};
  VkPhysicalDeviceProperties2 properties = {INFO(PHYSICAL_DEVICE_PROPERTIES_2),
                                            .pNext = &props};
  vkGetPhysicalDeviceProperties2(pd, &properties);
  scratch_alignment = as_limits.minAccelerationStructureScratchOffsetAlignment;
  CHECK(scratch_alignment);
  printf("DEVICE %s %s\n", properties.properties.deviceName, driver.driverInfo);
  vkGetPhysicalDeviceMemoryProperties(pd, &memory_props);
  float priority = 1;
  VkDeviceQueueCreateInfo qc = {INFO(DEVICE_QUEUE_CREATE_INFO), .queueCount = 1,
                                .pQueuePriorities = &priority};
  const char *extensions[] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                              VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
                              VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
  VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
      INFO(PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES),
      .bufferDeviceAddress = VK_TRUE};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR as = {
      INFO(PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR), .pNext = &bda,
      .accelerationStructure = VK_TRUE};
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt = {
      INFO(PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR), .pNext = &as,
      .rayTracingPipeline = VK_TRUE};
  VkDeviceCreateInfo dc = {
      INFO(DEVICE_CREATE_INFO),   .pNext = &rt,
      .queueCreateInfoCount = 1,  .pQueueCreateInfos = &qc,
      .enabledExtensionCount = 3, .ppEnabledExtensionNames = extensions};
  OK(vkCreateDevice(pd, &dc, NULL, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, 0, 0, &queue);
#define LOAD(dst, proc)                                \
  do {                                                 \
    dst = (PFN_##proc)vkGetDeviceProcAddr(dev, #proc); \
    CHECK(dst);                                        \
  } while (0)
  LOAD(create_as, vkCreateAccelerationStructureKHR);
  LOAD(destroy_as, vkDestroyAccelerationStructureKHR);
  LOAD(as_sizes, vkGetAccelerationStructureBuildSizesKHR);
  LOAD(as_address, vkGetAccelerationStructureDeviceAddressKHR);
  LOAD(cmd_build, vkCmdBuildAccelerationStructuresKHR);
  LOAD(get_handles, vkGetRayTracingShaderGroupHandlesKHR);
  LOAD(create_pipelines, vkCreateRayTracingPipelinesKHR);
  LOAD(trace, vkCmdTraceRaysKHR);
  struct acceleration blas = {0}, tlas = {0};
  VkBufferUsageFlags geom_usage =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  const float vertices[] = {-2, -1, 0, 2, -1, 0, 0, 2, 0};
  struct buffer vb = buffer(sizeof(vertices), geom_usage);
  upload(vb, vertices, sizeof(vertices));
  blas.geometry = (VkAccelerationStructureGeometryKHR){
      INFO(ACCELERATION_STRUCTURE_GEOMETRY_KHR),
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR,
      .geometry.triangles = {
          INFO(ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR),
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = vb.address, .vertexStride = 12,
          .maxVertex = 2, .indexType = VK_INDEX_TYPE_NONE_KHR}};
  prepare_as_build(&blas, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 1,
                   0);
  VkAccelerationStructureDeviceAddressInfoKHR addr = {
      INFO(ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR),
      .accelerationStructure = blas.handle};
  VkAccelerationStructureInstanceKHR inst[3];
  for (int i = 0; i < 3; i++) {
    inst[i] = (VkAccelerationStructureInstanceKHR){
        .transform.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, i}},
        .mask = 1u << i,
        .instanceCustomIndex = 7,
        .flags = i == 1   ? VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR
                 : i == 2 ? VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR
                          : 0,
        .accelerationStructureReference = as_address(dev, &addr)};
  }
  struct buffer ib = buffer(sizeof(inst), geom_usage);
  upload(ib, inst, sizeof(inst));
  tlas.geometry = (VkAccelerationStructureGeometryKHR){
      INFO(ACCELERATION_STRUCTURE_GEOMETRY_KHR),
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
          INFO(ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR),
          .data.deviceAddress = ib.address}};
  prepare_as_build(&tlas, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, 3, 0);
  VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       NULL},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       NULL}};
  VkDescriptorSetLayoutCreateInfo li = {INFO(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
                                        .bindingCount = 3,
                                        .pBindings = bindings};
  VkDescriptorSetLayout layout;
  OK(vkCreateDescriptorSetLayout(dev, &li, NULL, &layout));
  VkPipelineLayoutCreateInfo pi = {INFO(PIPELINE_LAYOUT_CREATE_INFO),
                                   .setLayoutCount = 1, .pSetLayouts = &layout};
  VkPipelineLayout pl;
  OK(vkCreatePipelineLayout(dev, &pi, NULL, &pl));
  const char *files[] = {"ray.spv", "miss.spv", "hit.spv", "any.spv",
                         "call.spv"};
  VkShaderStageFlagBits types[] = {
      VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR,
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
      VK_SHADER_STAGE_CALLABLE_BIT_KHR};
  VkPipelineShaderStageCreateInfo stages[5];
  VkRayTracingShaderGroupCreateInfoKHR groups[4];
  for (unsigned i = 0; i < nstage; i++)
    stages[entry[i]] = (VkPipelineShaderStageCreateInfo){
        INFO(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = types[i],
        .module = module(files[i]), .pName = "main"};
  for (unsigned i = 0; i < ngroup; i++)
    groups[i] = (VkRayTracingShaderGroupCreateInfoKHR){
        INFO(RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR),
        .type = i == 2
                    ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR
                    : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
        .generalShader = i == 2 ? VK_SHADER_UNUSED_KHR : entry[i == 3 ? 4 : i],
        .closestHitShader = i == 2 ? entry[2] : VK_SHADER_UNUSED_KHR,
        .anyHitShader = i == 2 ? entry[3] : VK_SHADER_UNUSED_KHR,
        .intersectionShader = VK_SHADER_UNUSED_KHR};
  VkRayTracingPipelineCreateInfoKHR ci = {
      INFO(RAY_TRACING_PIPELINE_CREATE_INFO_KHR),
      .layout = pl,
      .stageCount = nstage,
      .pStages = stages,
      .groupCount = ngroup,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1};
  VkPipeline pipeline;
  OK(create_pipelines(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &ci, NULL,
                      &pipeline));
  for (unsigned i = 0; i < nstage; i++)
    vkDestroyShaderModule(dev, stages[i].module, NULL);
  const unsigned stride = 64;
  CHECK(stride % props.shaderGroupBaseAlignment == 0 &&
        stride % props.shaderGroupHandleAlignment == 0 &&
        stride >= props.shaderGroupHandleSize &&
        stride <= props.maxShaderGroupStride);
  struct buffer sbt =
      buffer(stride * 6, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  CHECK(sbt.address % props.shaderGroupBaseAlignment == 0);
  unsigned char records[6 * 64] = {0};
  VkStridedDeviceAddressRegionKHR region[4] = {0};
  for (unsigned i = 0; i < ngroup; i++) {
    OK(get_handles(dev, pipeline, i, 1, props.shaderGroupHandleSize,
                   records + i * stride));
    region[i] = (VkStridedDeviceAddressRegionKHR){sbt.address + i * stride,
                                                  stride, stride};
  }
  if (!strcmp(mode, "empty"))
    memset(records + 3 * stride, 0, props.shaderGroupHandleSize);
  if (record) {
    // Record 1 deliberately has the same opaque group handle.
    CHECK(props.shaderGroupHandleSize == 32);
    memcpy(records + 4 * stride, records + 3 * stride, stride);
    memcpy(records + 5 * stride, records + 3 * stride, stride);
    memcpy(records + 3 * stride, records + 2 * stride, stride);
    region[2].size = short_hit ? stride + 32 : 2 * stride;
    region[3].deviceAddress += stride;
    region[3].size = 2 * stride;
    for (unsigned i = 0; i < 6; ++i) {
      const unsigned j = swap && i >= 2 ? (i ^ 1) : i;
      float value = 10 * (j + 1);
      memset(records + i * stride + 32, swap ? 0x55 : 0xaa, stride - 32);
      memcpy(records + i * stride + 32 + 12, &value, 4);
    }
  }
  upload(sbt, records, sizeof(records));
  struct image target = output_image();
  // flags, instance mask. Lanes 3 and 12 see two non-opaque candidates.
  const uint32_t inputs[WIDTH][2] = {
      {0, 1},  {1, 1},   {2, 2},  {4, 5},  {8, 1}, {16, 1}, {32, 1},
      {64, 1}, {128, 1}, {0, 0},  {0, 8},  {0, 1}, {0, 5},  {0, 2},
      {64, 2}, {128, 2}, {16, 4}, {32, 4}, {8, 2}, {8, 0},  {8, 5}};
  struct buffer in = buffer(sizeof(inputs), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  upload(in, inputs, sizeof(inputs));
  struct buffer staging = buffer(PLANE_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  VkDescriptorPoolSize sizes[] = {{bindings[0].descriptorType, 1},
                                  {bindings[1].descriptorType, 1},
                                  {bindings[2].descriptorType, 1}};
  VkDescriptorPoolCreateInfo dpi = {INFO(DESCRIPTOR_POOL_CREATE_INFO),
                                    .maxSets = 1, .poolSizeCount = 3,
                                    .pPoolSizes = sizes};
  VkDescriptorPool pool;
  OK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
  VkDescriptorSetAllocateInfo di = {
      INFO(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = pool,
      .descriptorSetCount = 1, .pSetLayouts = &layout};
  VkDescriptorSet set;
  OK(vkAllocateDescriptorSets(dev, &di, &set));
  VkWriteDescriptorSetAccelerationStructureKHR av = {
      INFO(WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR),
      .accelerationStructureCount = 1, .pAccelerationStructures = &tlas.handle};
  VkDescriptorImageInfo iv = {.imageView = target.view,
                              .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorBufferInfo bv = {.buffer = in.handle, .range = sizeof(inputs)};
  VkWriteDescriptorSet writes[] = {
      {INFO(WRITE_DESCRIPTOR_SET), .pNext = &av, .dstSet = set, .dstBinding = 0,
       .descriptorCount = 1, .descriptorType = bindings[0].descriptorType},
      {INFO(WRITE_DESCRIPTOR_SET), .dstSet = set, .dstBinding = 2,
       .descriptorCount = 1, .descriptorType = bindings[1].descriptorType,
       .pImageInfo = &iv},
      {INFO(WRITE_DESCRIPTOR_SET), .dstSet = set, .dstBinding = 3,
       .descriptorCount = 1, .descriptorType = bindings[2].descriptorType,
       .pBufferInfo = &bv}};
  vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);
  VkCommandPoolCreateInfo cp = {
      INFO(COMMAND_POOL_CREATE_INFO),
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
  VkCommandPool cmd_pool;
  OK(vkCreateCommandPool(dev, &cp, NULL, &cmd_pool));
  VkCommandBufferAllocateInfo ca = {
      INFO(COMMAND_BUFFER_ALLOCATE_INFO), .commandPool = cmd_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
  VkCommandBuffer cmd;
  OK(vkAllocateCommandBuffers(dev, &ca, &cmd));
  VkFenceCreateInfo fc = {INFO(FENCE_CREATE_INFO)};
  VkFence fence;
  OK(vkCreateFence(dev, &fc, NULL, &fence));
  VkCommandBufferBeginInfo begin = {INFO(COMMAND_BUFFER_BEGIN_INFO)};
  OK(vkBeginCommandBuffer(cmd, &begin));
  VkAccelerationStructureBuildRangeInfoKHR one = {.primitiveCount = 1},
                                           three = {.primitiveCount = 3};
  const VkAccelerationStructureBuildRangeInfoKHR *range = &one;
  cmd_build(cmd, 1, &blas.build, &range);
  barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
          VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  range = &three;
  cmd_build(cmd, 1, &tlas.build, &range);
  barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
          VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
          VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  VkImageMemoryBarrier transition = {
      INFO(IMAGE_MEMORY_BARRIER),
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = target.handle,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0, NULL,
                       0, NULL, 1, &transition);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1,
                          &set, 0, NULL);
  trace(cmd, region, region + 1, region + 2, region + 3, WIDTH, HEIGHT, 1);
  barrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
          VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {WIDTH, HEIGHT, 1}};
  vkCmdCopyImageToBuffer(cmd, target.handle, VK_IMAGE_LAYOUT_GENERAL,
                         staging.handle, 1, &copy);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
  OK(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit = {INFO(SUBMIT_INFO), .commandBufferCount = 1,
                         .pCommandBuffers = &cmd};
  OK(vkQueueSubmit(queue, 1, &submit, fence));
  OK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
  void *data;
  OK(vkMapMemory(dev, staging.memory, 0, PLANE_BYTES, 0, &data));
  FILE *out = fopen("result.bin", "wb");
  CHECK(out && fwrite(data, 1, PLANE_BYTES, out) == PLANE_BYTES &&
        fclose(out) == 0);
  vkUnmapMemory(dev, staging.memory);
  vkDestroyFence(dev, fence, NULL);
  vkDestroyCommandPool(dev, cmd_pool, NULL);
  vkDestroyDescriptorPool(dev, pool, NULL);
  vkDestroyPipeline(dev, pipeline, NULL);
  vkDestroyPipelineLayout(dev, pl, NULL);
  vkDestroyDescriptorSetLayout(dev, layout, NULL);
  vkDestroyImageView(dev, target.view, NULL);
  vkDestroyImage(dev, target.handle, NULL);
  vkFreeMemory(dev, target.memory, NULL);
  destroy_as(dev, tlas.handle, NULL);
  destroy_as(dev, blas.handle, NULL);
  drop_buffer(blas.store);
  drop_buffer(tlas.store);
  drop_buffer(blas.scratch);
  drop_buffer(tlas.scratch);
  drop_buffer(vb);
  drop_buffer(ib);
  drop_buffer(in);
  drop_buffer(staging);
  drop_buffer(sbt);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(instance, NULL);
  return 0;
}
