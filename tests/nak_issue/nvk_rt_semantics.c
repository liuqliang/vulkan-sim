// One warp. All lanes hit the same triangle unless masked, culled or ignored.
enum { WIDTH = 21, HEIGHT = 1, PLANE_BYTES = WIDTH * HEIGHT * 16 };
#include "nvk_probe.h"
#include "nvk_sample_views.h"
int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "flags";
  const bool first = !strcmp(mode, "callfirst") || !strcmp(mode, "empty");
  const bool proc = !strncmp(mode, "proc", 4);
  const bool record = !strncmp(mode, "record", 6) || proc;
  const bool swap = !strcmp(mode, "record-swap") || !strcmp(mode, "proc-swap");
  const bool short_hit = !strcmp(mode, "record-short");
  const bool image_size = !strcmp(mode, "image-size");
  const bool lengths = !strcmp(mode, "ssbo-length") || !strcmp(mode, "ssbo-packed");
  const bool array = !strcmp(mode, "ssbo-array");
  const bool cube = !strcmp(mode, "texture-cube");
  const bool textures = cube || !strcmp(mode, "texture-array") || !strcmp(mode, "texture-offset");
  const bool atomic = !strncmp(mode, "ssbo-atomic", 11);
  const bool readback = image_size || lengths || array || atomic;
  // The final descriptor consumes the remainder of a 1031-byte buffer.
  const VkDeviceSize ranges[] = {313, 115, 16, VK_WHOLE_SIZE};
  const uint32_t dynamic[] = {256, 512, 256, 0};
  const unsigned passes = lengths ? 4 : 1;
  const unsigned images = image_size ? 2 : 1;
  const bool callable = first || !strcmp(mode, "calllast") || record;
  const unsigned nstage = 4 + callable + 2*proc, ngroup = 3 + callable + proc;
  // The short hit must still be caught after an omitted stage in SBT1.
  const unsigned entry[] = {first, 1 + first, 2 + first + short_hit,
                            3 + first + short_hit, first ? 0 : 4 + short_hit, 5, 6};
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
  VkPhysicalDeviceDescriptorIndexingFeatures indexing = {
      INFO(PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES)};
  VkPhysicalDeviceFeatures2 features = {INFO(PHYSICAL_DEVICE_FEATURES_2),
                                        .pNext = &indexing};
  if (array || (textures && !cube)) {
    vkGetPhysicalDeviceFeatures2(pd, &features);
    if (array)
      CHECK(features.features.shaderStorageBufferArrayDynamicIndexing &&
            indexing.shaderStorageBufferArrayNonUniformIndexing);
    if (textures)
      CHECK(features.features.shaderSampledImageArrayDynamicIndexing &&
            indexing.shaderSampledImageArrayNonUniformIndexing);
    features.features = (VkPhysicalDeviceFeatures){
        .shaderStorageBufferArrayDynamicIndexing = array,
        .shaderSampledImageArrayDynamicIndexing = textures};
    indexing = (VkPhysicalDeviceDescriptorIndexingFeatures){
        INFO(PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES),
        .shaderStorageBufferArrayNonUniformIndexing = array,
        .shaderSampledImageArrayNonUniformIndexing = textures};
    bda.pNext = &indexing;
    dc.pEnabledFeatures = &features.features;
  }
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
  if (proc) {
    const VkAabbPositionsKHR box = {-1, -1, -1, 1, 1, 1};
    upload(vb, &box, sizeof(box));
    blas.geometry = (VkAccelerationStructureGeometryKHR){
        INFO(ACCELERATION_STRUCTURE_GEOMETRY_KHR),
        .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
        .geometry.aabbs = {
            INFO(ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR),
            .data.deviceAddress = vb.address, .stride = sizeof(box)}};
  }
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
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, images, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       NULL},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, array ? 2u : 1u, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       NULL},
      {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       NULL}};
  struct sample_views samples = {0};
  if (textures) {
    make_samples(&samples, cube);
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[3].descriptorCount = samples.count;
  }
  const unsigned nbindings = lengths || textures ? 4 : 3;
  VkDescriptorSetLayoutCreateInfo li = {INFO(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
                                        .bindingCount = nbindings,
                                        .pBindings = bindings};
  VkDescriptorSetLayout layout;
  OK(vkCreateDescriptorSetLayout(dev, &li, NULL, &layout));
  VkPipelineLayoutCreateInfo pi = {INFO(PIPELINE_LAYOUT_CREATE_INFO),
                                   .setLayoutCount = 1, .pSetLayouts = &layout};
  VkPipelineLayout pl;
  OK(vkCreatePipelineLayout(dev, &pi, NULL, &pl));
  const char *files[] = {"ray.spv", "miss.spv", "hit.spv", "any.spv",
                         "call.spv", "intersect.spv", "child.spv"};
  VkShaderStageFlagBits types[] = {
      VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR,
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
      VK_SHADER_STAGE_CALLABLE_BIT_KHR, VK_SHADER_STAGE_INTERSECTION_BIT_KHR,
      VK_SHADER_STAGE_CALLABLE_BIT_KHR};
  VkPipelineShaderStageCreateInfo stages[7];
  VkRayTracingShaderGroupCreateInfoKHR groups[5];
  for (unsigned i = 0; i < nstage; i++)
    stages[entry[i]] = (VkPipelineShaderStageCreateInfo){
        INFO(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = types[i],
        .module = module(files[i]), .pName = "main"};
  if (short_hit) stages[2] = stages[1];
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
  if (proc) {
    groups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
    groups[2].intersectionShader = entry[5];
    groups[4].generalShader = entry[6];
  }
  VkRayTracingPipelineCreateInfoKHR ci = {
      INFO(RAY_TRACING_PIPELINE_CREATE_INFO_KHR),
      .layout = pl,
      .stageCount = nstage + short_hit,
      .pStages = stages,
      .groupCount = ngroup,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1};
  VkPipeline pipeline;
  OK(create_pipelines(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &ci, NULL,
                      &pipeline));
  for (unsigned i = 0; i < nstage; i++)
    vkDestroyShaderModule(dev, stages[entry[i]].module, NULL);
  const unsigned stride = 64;
  CHECK(stride % props.shaderGroupBaseAlignment == 0 &&
        stride % props.shaderGroupHandleAlignment == 0 &&
        stride >= props.shaderGroupHandleSize &&
        stride <= props.maxShaderGroupStride);
  struct buffer sbt =
      buffer(stride * (proc ? 7 : 6), VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  CHECK(sbt.address % props.shaderGroupBaseAlignment == 0);
  unsigned char records[7 * 64] = {0};
  VkStridedDeviceAddressRegionKHR region[4] = {0};
  for (unsigned i = 0; i < ngroup; i++) {
    OK(get_handles(dev, pipeline, i, 1, props.shaderGroupHandleSize,
                   records + i * stride));
    if (i < 4) region[i] = (VkStridedDeviceAddressRegionKHR){sbt.address + i * stride,
                                                  stride, stride};
  }
  if (!strcmp(mode, "empty"))
    memset(records + 3 * stride, 0, props.shaderGroupHandleSize);
  if (record) {
    // Record 1 deliberately has the same opaque group handle.
    CHECK(props.shaderGroupHandleSize == 32);
    if (proc) memcpy(records + 6 * stride, records + 4 * stride, stride);
    memcpy(records + 4 * stride, records + 3 * stride, stride);
    memcpy(records + 5 * stride, records + 3 * stride, stride);
    memcpy(records + 3 * stride, records + 2 * stride, stride);
    region[2].size = short_hit ? stride + 32 : 2 * stride;
    region[3].deviceAddress += stride;
    region[3].size = (proc ? 3 : 2) * stride;
    if (!strcmp(mode, "proc-short")) region[2].size = stride + 48;
    if (!strcmp(mode, "proc-invalid"))
      memcpy(records + 6 * stride, records + 2 * stride, 32);
    for (unsigned i = 0; i < (proc ? 7u : 6u); ++i) {
      const unsigned j = swap && i >= 2 && i < 6 ? (i ^ 1) : i;
      float value = 10 * (j + 1);
      memset(records + i * stride + 32, swap ? 0x55 : 0xaa, stride - 32);
      memcpy(records + i * stride + 32 + 12, &value, 4);
      if (proc) {
        float marker = value + 100;
        memcpy(records + i * stride + 32 + 28, &marker, 4);
      }
    }
  }
  upload(sbt, records, sbt.size);
  struct image target = output_image();
  struct image secondary = {0};
  if (image_size) secondary = output_image_level(59, 23, 1);
  // flags, instance mask. Lanes 3 and 12 see two non-opaque candidates.
  const uint32_t inputs[WIDTH][2] = {
      {0, 1},  {1, 1},   {2, 2},  {4, 5},  {8, 1}, {16, 1}, {32, 1},
      {64, 1}, {128, 1}, {0, 0},  {0, 8},  {0, 1}, {0, 5},  {0, 2},
      {64, 2}, {128, 2}, {16, 4}, {32, 4}, {8, 2}, {8, 0},  {8, 5}};
  enum { GUARD = 256, SLOT = 1024 };
  const unsigned pad = readback ? GUARD : 0;
  struct buffer records_buf = {0};
  if (lengths) records_buf = buffer(1031, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  struct buffer in = buffer((array || atomic) ? 2 * SLOT : textures ? SLOT : lengths ? passes * SLOT : sizeof(inputs) + 2 * pad,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                (readback ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0));
  unsigned char initial[4 * SLOT];
  memset(initial, 0xa5, sizeof(initial));
  for (unsigned p = 0; p < passes; ++p)
    memcpy(initial + pad + p * SLOT, inputs, sizeof(inputs));
  if (array) {
    for (unsigned i = 0; i < WIDTH; ++i) {
      uint32_t marker[] = {1000 + i, 2000 + i};
      memcpy(initial + pad + SLOT + i * 8, marker, sizeof(marker));
    }
  }
  if (atomic)
    memset(initial + pad + sizeof(inputs), 0, 1536 - sizeof(inputs));
  if (textures) {
    // All six major axes project to (0.75, 0.25) on their own face.
    const float directions[][3] = {{2,1,-1}, {-2,1,1}, {1,2,-1},
                                    {1,-2,1}, {1,1,2}, {-1,1,-2}};
    const float lod[] = {-2, 0, 0.5, 1, 4};
    for (unsigned i = 0; i < WIDTH; ++i) {
      float coord[4] = {0.5f, 0.5f, (int)((i / 2) % 4) - 1, lod[i % 5]};
      if (cube) {
        memcpy(coord, directions[i % 6], 12);
        coord[3] = (i / 6) % 2;
      }
      memcpy(initial + 176 + i * 16, coord, 16);
    }
  }
  if (array || atomic) {
    FILE *f = fopen("initial.bin", "wb");
    CHECK(f && fwrite(initial, 1, in.size, f) == in.size && !fclose(f));
  }
  upload(in, initial, in.size);
  struct buffer rb = {0};
  if (readback) rb = buffer(in.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  struct buffer staging = buffer(PLANE_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  VkDescriptorPoolSize sizes[] = {{bindings[0].descriptorType, passes},
                                  {bindings[1].descriptorType, images * passes},
                                  {bindings[2].descriptorType, passes * bindings[2].descriptorCount},
                                  {bindings[3].descriptorType, passes * bindings[3].descriptorCount}};
  VkDescriptorPoolCreateInfo dpi = {INFO(DESCRIPTOR_POOL_CREATE_INFO),
                                    .maxSets = passes, .poolSizeCount = nbindings,
                                    .pPoolSizes = sizes};
  VkDescriptorPool pool;
  OK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
  VkDescriptorSetAllocateInfo di = {
      INFO(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = pool,
      .descriptorSetCount = 1, .pSetLayouts = &layout};
  VkDescriptorSet sets[4];
  VkWriteDescriptorSetAccelerationStructureKHR av = {
      INFO(WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR),
      .accelerationStructureCount = 1, .pAccelerationStructures = &tlas.handle};
  VkDescriptorImageInfo iv[] = {
      {.imageView = target.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
      {.imageView = secondary.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL}};
  VkDescriptorBufferInfo bv[] = {
      {.buffer = in.handle, .offset = pad, .range = array ? 352 : atomic ? 1536 : textures ? SLOT : sizeof(inputs)},
      {.buffer = in.handle, .offset = pad + SLOT, .range = 408}};
  VkDescriptorBufferInfo rv = {.buffer = records_buf.handle, .offset = GUARD};
  VkWriteDescriptorSet writes[] = {
      {INFO(WRITE_DESCRIPTOR_SET), .pNext = &av, .dstBinding = 0,
       .descriptorCount = 1, .descriptorType = bindings[0].descriptorType},
      {INFO(WRITE_DESCRIPTOR_SET), .dstBinding = 2,
       .descriptorCount = images, .descriptorType = bindings[1].descriptorType,
       .pImageInfo = iv},
      {INFO(WRITE_DESCRIPTOR_SET), .dstBinding = 3,
       .descriptorCount = bindings[2].descriptorCount, .descriptorType = bindings[2].descriptorType,
       .pBufferInfo = bv},
      {INFO(WRITE_DESCRIPTOR_SET), .dstBinding = 4,
       .descriptorCount = bindings[3].descriptorCount, .descriptorType = bindings[3].descriptorType,
       .pImageInfo = samples.descriptors, .pBufferInfo = &rv}};
  for (unsigned p = 0; p < passes; ++p) {
    OK(vkAllocateDescriptorSets(dev, &di, &sets[p]));
    for (unsigned i = 0; i < nbindings; ++i) writes[i].dstSet = sets[p];
    bv[0].offset = pad + p * SLOT;
    rv.range = ranges[p];
    vkUpdateDescriptorSets(dev, nbindings, writes, 0, NULL);
  }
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
  if (textures) copy_samples(cmd, &samples);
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
  if (image_size) {
    transition.image = secondary.handle;
    transition.subresourceRange.baseMipLevel = 1;
    transition.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0,
                         0, NULL, 0, NULL, 1, &transition);
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
  for (unsigned p = 0; p < passes; ++p) {
    if (p)
      barrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
              VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
              VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1,
                            &sets[p], lengths ? 1 : 0, lengths ? &dynamic[p] : NULL);
    trace(cmd, region, region + 1, region + 2, region + 3, WIDTH, HEIGHT, 1);
  }
  barrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
          VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);
  if (readback) {
    VkBufferCopy bytes = {.size = in.size};
    vkCmdCopyBuffer(cmd, in.handle, rb.handle, 1, &bytes);
  }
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
  if (readback) {
    OK(vkMapMemory(dev, rb.memory, 0, rb.size, 0, &data));
    out = fopen("queries.bin", "wb");
    CHECK(out && fwrite(data, 1, rb.size, out) == rb.size && !fclose(out));
    vkUnmapMemory(dev, rb.memory);
    drop_buffer(rb);
  }
  vkDestroyFence(dev, fence, NULL);
  vkDestroyCommandPool(dev, cmd_pool, NULL);
  vkDestroyDescriptorPool(dev, pool, NULL);
  vkDestroyPipeline(dev, pipeline, NULL);
  vkDestroyPipelineLayout(dev, pl, NULL);
  vkDestroyDescriptorSetLayout(dev, layout, NULL);
  vkDestroyImageView(dev, target.view, NULL);
  vkDestroyImage(dev, target.handle, NULL);
  vkFreeMemory(dev, target.memory, NULL);
  if (image_size) {
    vkDestroyImageView(dev, secondary.view, NULL);
    vkDestroyImage(dev, secondary.handle, NULL);
    vkFreeMemory(dev, secondary.memory, NULL);
  }
  destroy_as(dev, tlas.handle, NULL);
  destroy_as(dev, blas.handle, NULL);
  drop_buffer(blas.store);
  drop_buffer(tlas.store);
  drop_buffer(blas.scratch);
  drop_buffer(tlas.scratch);
  drop_buffer(vb);
  drop_buffer(ib);
  drop_buffer(in);
  if (lengths) drop_buffer(records_buf);
  if (textures) drop_samples(&samples);
  drop_buffer(staging);
  drop_buffer(sbt);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(instance, NULL);
  return 0;
}
