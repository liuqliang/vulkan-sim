// Two live RT pipelines, one resettable command buffer and one fence.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr);             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define OK(expr) CHECK((expr) == VK_SUCCESS)
#define INFO(name) .sType = VK_STRUCTURE_TYPE_##name
enum { WIDTH = 33, HEIGHT = 17, SLOTS = 3, PLANE_BYTES = WIDTH * HEIGHT * 16 };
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
struct program {
  VkPipeline handle;
  uint32_t stack;
  struct buffer sbt;
  VkStridedDeviceAddressRegionKHR regions[3];
};
static VkDevice dev;
static VkPhysicalDeviceMemoryProperties memory_props;
static PFN_vkCreateAccelerationStructureKHR create_as;
static PFN_vkDestroyAccelerationStructureKHR destroy_as;
static PFN_vkGetAccelerationStructureBuildSizesKHR as_sizes;
static PFN_vkGetAccelerationStructureDeviceAddressKHR as_address;
static PFN_vkCmdBuildAccelerationStructuresKHR cmd_build;
static PFN_vkCreateRayTracingPipelinesKHR create_pipelines;
static PFN_vkGetRayTracingShaderGroupHandlesKHR get_handles;
static PFN_vkCmdTraceRaysKHR trace;
static PFN_vkGetRayTracingShaderGroupStackSizeKHR query_stack;
static PFN_vkCmdSetRayTracingPipelineStackSizeKHR set_stack;

static VkDeviceMemory allocate(VkMemoryRequirements req,
                               VkBool32 needs_address) {
  const VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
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
  b.memory = allocate(req, usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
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
static struct image output_image(void) {
  struct image img;
  VkImageCreateInfo ci = {INFO(IMAGE_CREATE_INFO),
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                          .extent = {WIDTH, HEIGHT, 1},
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
  OK(vkCreateImage(dev, &ci, NULL, &img.handle));
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(dev, img.handle, &req);
  img.memory = allocate(req, VK_FALSE);
  OK(vkBindImageMemory(dev, img.handle, img.memory, 0));
  VkImageViewCreateInfo vi = {
      INFO(IMAGE_VIEW_CREATE_INFO), .image = img.handle,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ci.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  OK(vkCreateImageView(dev, &vi, NULL, &img.view));
  return img;
}

#include "nvk_case_data.h"

static void prepare_as(struct acceleration *a,
                       VkAccelerationStructureTypeKHR type) {
  uint32_t count = 1;
  a->build = (VkAccelerationStructureBuildGeometryInfoKHR){
      INFO(ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR), .type = type,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1, .pGeometries = &a->geometry};
  if (test_is("update") || test_is("update-copy") || test_is("bad-update"))
    a->build.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
  if (test_is("compact") || test_is("short-copy"))
    a->build.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
  VkAccelerationStructureBuildSizesInfoKHR sizes = {
      INFO(ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR)};
  as_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &a->build,
           &count, &sizes);
  a->store = buffer(sizes.accelerationStructureSize,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  VkDeviceSize scratch = sizes.buildScratchSize > sizes.updateScratchSize
                             ? sizes.buildScratchSize : sizes.updateScratchSize;
  a->scratch = buffer(scratch,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  VkAccelerationStructureCreateInfoKHR ci = {
      INFO(ACCELERATION_STRUCTURE_CREATE_INFO_KHR), .buffer = a->store.handle,
      .size = sizes.accelerationStructureSize, .type = type};
  OK(create_as(dev, &ci, NULL, &a->handle));
  a->build.dstAccelerationStructure = a->handle;
  a->build.scratchData.deviceAddress = a->scratch.address;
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

#include "nvk_as_cases.h"
#include "nvk_resource_cases.h"

static struct program
program(const char *raygen, VkPipelineLayout layout,
        const VkPhysicalDeviceRayTracingPipelinePropertiesKHR *props) {
  const char *files[] = {raygen, "miss.spv", "hit.spv"};
  VkShaderStageFlagBits types[] = {VK_SHADER_STAGE_RAYGEN_BIT_KHR,
                                   VK_SHADER_STAGE_MISS_BIT_KHR,
                                   VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR};
  uint32_t constants[2] = {999, !strcmp(raygen,"a.spv") ? 2 : 3};
  VkSpecializationMapEntry spec_map = {7, 4, 4};
  VkSpecializationInfo spec = {1, &spec_map, sizeof(constants), constants};
  VkPipelineShaderStageCreateInfo stages[3];
  VkRayTracingShaderGroupCreateInfoKHR groups[3];
  for (unsigned i = 0; i < 3; ++i) {
    stages[i] = (VkPipelineShaderStageCreateInfo){
        INFO(PIPELINE_SHADER_STAGE_CREATE_INFO), .stage = types[i],
        .module = module(files[i]), .pName = "main",
        .pSpecializationInfo = !i && resource_case() ? &spec : NULL};
    groups[i] = (VkRayTracingShaderGroupCreateInfoKHR){
        INFO(RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR),
        .type = i == 2
                    ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR
                    : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
        .generalShader = i == 2 ? VK_SHADER_UNUSED_KHR : i,
        .closestHitShader = i == 2 ? i : VK_SHADER_UNUSED_KHR,
        .anyHitShader = VK_SHADER_UNUSED_KHR,
        .intersectionShader = VK_SHADER_UNUSED_KHR};
  }
  const int dynamic = (test_is("inherit") || test_is("reset") ||
                       ((test_is("invalidate") || test_is("switch")) &&
                        !strcmp(raygen, "a.spv")));
  VkDynamicState state = VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
  VkPipelineDynamicStateCreateInfo dyn = {
      INFO(PIPELINE_DYNAMIC_STATE_CREATE_INFO), .dynamicStateCount = 1,
      .pDynamicStates = &state};
  if (test_is("reorder")) {
    VkRayTracingShaderGroupCreateInfoKHR temp = groups[0];
    groups[0] = groups[2];
    groups[2] = temp;
  }
  VkRayTracingPipelineCreateInfoKHR ci = {
      INFO(RAY_TRACING_PIPELINE_CREATE_INFO_KHR),
      .layout = layout,
      .pDynamicState = dynamic ? &dyn : NULL,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1};
  struct program p;
  if (test_is("retry-create") && !strcmp(raygen, "a.spv")) {
    // A general group cannot name a closest-hit stage. Fail before publishing
    // any stage, then create the corrected pipeline in this same process.
    groups[0].generalShader = 2;
    p.handle = (VkPipeline)(uintptr_t)1;
    CHECK(create_pipelines(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &ci, NULL,
                           &p.handle) == VK_ERROR_FEATURE_NOT_PRESENT);
    CHECK(p.handle == VK_NULL_HANDLE);
    groups[0].generalShader = 0;
    puts("PIPELINE_RETRY unpublished=1");
  }
  OK(create_pipelines(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &ci, NULL,
                      &p.handle));
  p.stack = query_stack(dev, p.handle, test_is("reorder") ? 2 : 0,
                        VK_SHADER_GROUP_SHADER_GENERAL_KHR);
  CHECK(p.stack &&
        !query_stack(dev, p.handle, 1, VK_SHADER_GROUP_SHADER_GENERAL_KHR) &&
        !query_stack(dev, p.handle, test_is("reorder") ? 0 : 2,
                     VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR));
  uint32_t size = props->shaderGroupHandleSize;
  uint32_t alignment = props->shaderGroupBaseAlignment;
  uint32_t stride = (size + alignment - 1) & ~(alignment - 1);
  const unsigned records_count = padded_case() ? 6 : 3;
  p.sbt = buffer(stride * records_count,
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                     VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR);
  CHECK(p.sbt.address % alignment == 0);
  uint8_t *records = calloc(records_count, stride);
  CHECK(records);
  for (unsigned i = 0; i < 3; ++i) {
    const unsigned group = test_is("reorder") ? 2 - i : i;
    OK(get_handles(dev, p.handle, group, 1, size, records + i * stride));
    p.regions[i] = (VkStridedDeviceAddressRegionKHR){p.sbt.address + i * stride,
                                                     stride, stride};
    vkDestroyShaderModule(dev, stages[i].module, NULL);
  }
  if (padded_case()) {
    // Hit record 0 is empty. At +32 put a miss handle to catch stride=32.
    // The raygen shader selects record 1 at +64. Keep it mapped even in
    // the negative case where it is just past the hit region.
    memcpy(records + 4 * stride, records + 2 * stride, size);
    memcpy(records + 3 * stride, records + stride, size);
    memset(records + 2 * stride, 0, size);
    p.regions[2].stride = 2 * stride;
    p.regions[2].size = (test_is("sbt-oob") ? 2 : 4) * stride;
  }
  if (test_is("zero-hit") || test_is("zero-both") || test_is("fake-null"))
    memset(records + 2 * stride, 0, size);
  if (test_is("zero-miss") || test_is("zero-both"))
    memset(records + stride, 0, size);
  if (test_is("zero-raygen"))
    memset(records, 0, size);
  if (test_is("fake-null"))
    memset(records + 2 * stride, 0xff, 3 * sizeof(uint32_t));
  upload(p.sbt, records, records_count * stride);
  free(records);
  return p;
}

static void check_plane(struct buffer b, unsigned batch, unsigned slot,
                        unsigned w, unsigned h, unsigned stamp) {
  unsigned char *raw;
  OK(vkMapMemory(dev, b.memory, 0, PLANE_BYTES, 0, (void **)&raw));
  for (unsigned y = 0; y < h; ++y) {
    for (unsigned x = 0; x < w; ++x) {
      int use_b = slot == 1 || (lifetime_case() && batch);
      float expected[] = {x + (use_b ? 64.0f : 0.0f), (float)y,
                          (x & 1) || test_is("as16-swap") ? -1.0f : 1.0f,
                          (float)stamp};
      if (test_is("zero-both") ||
          test_is((x & 1) ? "zero-miss" : "zero-hit"))
        expected[2] = 0.0f;  // Payload unchanged when there is no shader.
      if (resource_case()) {
        // Nearest repeat selects 16. Linear clamp averages 8 and 32.
        expected[0] += use_b ? 20.0f : 16.0f;
        expected[3] += 1000 * (3 - slot) + 100 * (slot + 1) + (slot + 10) * (use_b ? 3 : 2);
      }
      if (memcmp(raw + (y * w + x) * 16, expected, 16)) {
        float seen[4];
        memcpy(seen, raw + (y * w + x) * 16, sizeof(seen));
        fprintf(stderr, "RGBA mismatch batch=%u slot=%u x=%u y=%u "
                "got=(%g,%g,%g,%g) expected=(%g,%g,%g,%g)\n", batch, slot, x, y,
                seen[0],seen[1],seen[2],seen[3],
                expected[0],expected[1],expected[2],expected[3]);
        exit(1);
      }
    }
  }
  for (size_t i = 16 * w * h; i < PLANE_BYTES; ++i)
    CHECK(raw[i] == 0xcc);
  char path[64];
  snprintf(path, sizeof(path), "batch-%u-slot-%u.rgba32f", batch, slot);
  FILE *f = fopen(path, "wb");
  CHECK(f && fwrite(raw, 16, w * h, f) == w * h && fclose(f) == 0);
  vkUnmapMemory(dev, b.memory);
}

int main(void) {
  scenario = getenv("NVK_TEST_CASE");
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
  VkPhysicalDeviceDriverProperties driver = {
      INFO(PHYSICAL_DEVICE_DRIVER_PROPERTIES)};
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR props = {
      INFO(PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR),
      .pNext = &driver};
  VkPhysicalDeviceProperties2 properties = {INFO(PHYSICAL_DEVICE_PROPERTIES_2),
                                            .pNext = &props};
  vkGetPhysicalDeviceProperties2(pd, &properties);
  CHECK(driver.driverID == VK_DRIVER_ID_MESA_NVK &&
        strstr(properties.properties.deviceName, "Vulkan-Sim"));
  const char *profile = getenv("SIM_PROFILE");
  printf("MULTI_DEVICE driver=NVK profile=%s\n", profile ? profile : "unset");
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
#define LOAD(dst, proc)                                                        \
  do {                                                                         \
    dst = (PFN_##proc)vkGetDeviceProcAddr(dev, #proc);                         \
    CHECK(dst);                                                                \
  } while (0)
  LOAD(create_as, vkCreateAccelerationStructureKHR);
  LOAD(destroy_as, vkDestroyAccelerationStructureKHR);
  LOAD(as_sizes, vkGetAccelerationStructureBuildSizesKHR);
  LOAD(as_address, vkGetAccelerationStructureDeviceAddressKHR);
  LOAD(cmd_build, vkCmdBuildAccelerationStructuresKHR);
  LOAD(get_handles, vkGetRayTracingShaderGroupHandlesKHR);
  LOAD(create_pipelines, vkCreateRayTracingPipelinesKHR);
  LOAD(trace, vkCmdTraceRaysKHR);
  LOAD(set_stack, vkCmdSetRayTracingPipelineStackSizeKHR);
  LOAD(query_stack, vkGetRayTracingShaderGroupStackSizeKHR);
  if (many_as())
    check_layout_limits(pd);

  struct acceleration blas = {0}, tlas = {0};
  VkBufferUsageFlags geom_usage =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  struct triangle_input geometry = triangle(&blas, geom_usage);
  prepare_as(&blas, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
  if (dynamic_as_case())
    run_as_case(queue, &blas, &geometry, (struct buffer){0}, NULL);
  struct acceleration extra = {0};
  if (test_is("bad-batch")) {
    extra.geometry = blas.geometry;
    prepare_as(&extra, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
  }
  if (test_is("unbuilt"))
    discard_unbuilt(&blas);
  VkAccelerationStructureDeviceAddressInfoKHR addr = {
      INFO(ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR),
      .accelerationStructure = blas.handle};
  VkAccelerationStructureInstanceKHR inst = {
      .transform.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}},
      .mask = 255,
      .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
      .accelerationStructureReference = as_address(dev, &addr)};
  struct buffer ib = buffer(sizeof(inst), geom_usage);
  upload(ib, &inst, sizeof(inst));
  tlas.geometry = (VkAccelerationStructureGeometryKHR){
      INFO(ACCELERATION_STRUCTURE_GEOMETRY_KHR),
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
          INFO(ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR),
          .data.deviceAddress = ib.address}};
  prepare_as(&tlas, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);

  if (dynamic_as_case())
    run_as_case(queue, &tlas, &geometry, ib, &inst);
  if (test_is("unbuilt"))
    discard_unbuilt(&tlas);
  struct acceleration far = {0};
  struct buffer far_inst = {0};
  if (many_as()) {
    inst.transform.matrix[0][3] = 100.0f;
    far_inst = buffer(sizeof(inst), geom_usage);
    upload(far_inst, &inst, sizeof(inst));
    far.geometry = tlas.geometry;
    far.geometry.geometry.instances.data.deviceAddress = far_inst.address;
    prepare_as(&far, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
  }

  VkDescriptorSetLayoutBinding bindings[18] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       NULL},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
       NULL}};
  for (unsigned i = 3; i < 18; i++) {
    bindings[i] = bindings[0];
    bindings[i].binding = i + 1;
  }
  VkDescriptorSetLayoutCreateInfo li = {INFO(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
                                        .bindingCount = many_as() ? 18 : 3,
                                        .pBindings = bindings};
  VkDescriptorSetLayout layout;
  OK(vkCreateDescriptorSetLayout(dev, &li, NULL, &layout));
  VkPipelineLayoutCreateInfo pi = {INFO(PIPELINE_LAYOUT_CREATE_INFO),
                                   .setLayoutCount = 1, .pSetLayouts = &layout};
  struct extra_resources aux = {0};
  VkDescriptorSetLayout pair[] = {layout, VK_NULL_HANDLE};
  VkPushConstantRange range = {VK_SHADER_STAGE_RAYGEN_BIT_KHR, 16, 4};
  if (resource_case()) {
    create_extra(&aux);
    pair[1] = aux.layout;
    pi.setLayoutCount = 2;
    pi.pSetLayouts = pair;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &range;
  }
  VkPipelineLayout pl;
  OK(vkCreatePipelineLayout(dev, &pi, NULL, &pl));
  struct program programs[2];
  programs[0] = program("a.spv", pl, &props);
  programs[1] = program("b.spv", pl, &props);
  CHECK(programs[0].handle != programs[1].handle &&
        programs[0].sbt.address != programs[1].sbt.address);
  struct image images[] = {output_image(), output_image()};
  CHECK(images[0].handle != images[1].handle);
  for (unsigned i = 0; i < 2; ++i)
    printf("MULTI_PROGRAM label=%c group=0 sbt=%llx image=%p\n", 'A' + i,
           (unsigned long long)programs[i].regions[0].deviceAddress,
           (void *)images[i].handle);
  VkDescriptorPoolSize sizes[] = {
      {bindings[0].descriptorType, (many_as() ? 16 : 1) * SLOTS},
      {bindings[1].descriptorType, SLOTS},
      {bindings[2].descriptorType, SLOTS}};
  VkDescriptorPoolCreateInfo dpi = {INFO(DESCRIPTOR_POOL_CREATE_INFO),
                                    .maxSets = SLOTS, .poolSizeCount = 3,
                                    .pPoolSizes = sizes};
  VkDescriptorPool pool;
  OK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
  VkDescriptorSetLayout layouts[] = {layout, layout, layout};
  VkDescriptorSetAllocateInfo di = {
      INFO(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = pool,
      .descriptorSetCount = SLOTS, .pSetLayouts = layouts};
  VkDescriptorSet sets[SLOTS];
  OK(vkAllocateDescriptorSets(dev, &di, sets));
  struct buffer staging[SLOTS], inputs[SLOTS];
  for (unsigned i = 0; i < SLOTS; ++i) {
    inputs[i] = buffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    staging[i] = buffer(PLANE_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    printf("MULTI_SLOT index=%u staging=%p\n", i, (void *)staging[i].handle);
    VkWriteDescriptorSetAccelerationStructureKHR av = {
        INFO(WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR),
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &tlas.handle};
    VkDescriptorImageInfo iv = {.imageView = images[i == 1].view,
                                .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo bv = {.buffer = inputs[i].handle, .range = 4};
    VkWriteDescriptorSet writes[] = {
        {INFO(WRITE_DESCRIPTOR_SET), .pNext = &av, .dstSet = sets[i],
         .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = bindings[0].descriptorType},
        {INFO(WRITE_DESCRIPTOR_SET), .dstSet = sets[i], .dstBinding = 2,
         .descriptorCount = 1, .descriptorType = bindings[1].descriptorType,
         .pImageInfo = &iv},
        {INFO(WRITE_DESCRIPTOR_SET), .dstSet = sets[i], .dstBinding = 3,
         .descriptorCount = 1, .descriptorType = bindings[2].descriptorType,
         .pBufferInfo = &bv}};
    if (many_as())
      av.pAccelerationStructures =
          test_is("as16-swap") ? &tlas.handle : &far.handle;
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);
    if (many_as()) {
      for (unsigned j = 3; j < 18; j++) {
        writes[0].dstBinding = bindings[j].binding;
        av.pAccelerationStructures =
            ((j == 17) != test_is("as16-swap")) ? &tlas.handle : &far.handle;
        vkUpdateDescriptorSets(dev, 1, writes, 0, NULL);
      }
    }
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
  // Grow both RT table dimensions, then shrink the active extent in-place.
  const VkExtent2D extents[] = {{4, 4}, {WIDTH, HEIGHT}, {4, 4}};
  unsigned batches = !scenario || lifetime_case() ? 3
                     : test_is("reset") || test_is("rebuild") ||
                             test_is("bad-rebuild") || test_is("bad-batch")
                         ? 2
                         : 1;
  struct program retired = {0};
  for (unsigned batch = 0; batch < batches; ++batch) {
    const unsigned w = scenario ? 4 : extents[batch].width;
    const unsigned h = scenario ? 4 : extents[batch].height;
    if (batch) {
      OK(vkResetCommandBuffer(cmd, 0));
      OK(vkResetFences(dev, 1, &fence));
    }
    if (lifetime_case() && batch == 1) {
      retired = programs[0];
      vkDestroyPipeline(dev, retired.handle, NULL);
      programs[0] = (struct program){0};
    }
    if (lifetime_case() && batch == 2)
      programs[0] = program("b.spv", pl, &props);
    VkCommandBufferBeginInfo begin = {INFO(COMMAND_BUFFER_BEGIN_INFO)};
    OK(vkBeginCommandBuffer(cmd, &begin));
    if (resource_case()) upload_extra(cmd, &aux);
    if (!batch || test_is("rebuild") || test_is("bad-rebuild") ||
        test_is("bad-batch")) {
      if (!dynamic_as_case()) {
        VkAccelerationStructureBuildRangeInfoKHR one = {.primitiveCount = 1};
        if (batch && test_is("bad-rebuild"))
          geometry.range.primitiveOffset = 4096;
        const VkAccelerationStructureBuildRangeInfoKHR *range = &geometry.range;
        if (batch && test_is("bad-batch")) {
          // The second BLAS has an invalid range. The first must not be
          // rebuilt.
          VkAccelerationStructureBuildGeometryInfoKHR infos[] = {blas.build,
                                                                 extra.build};
          VkAccelerationStructureBuildRangeInfoKHR invalid = geometry.range;
          invalid.primitiveOffset = 4096;
          const VkAccelerationStructureBuildRangeInfoKHR *ranges[] = {range,
                                                                      &invalid};
          cmd_build(cmd, 2, infos, ranges);
        } else {
          cmd_build(cmd, 1, &blas.build, &range);
        }
        range = &one;
        barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        cmd_build(cmd, 1, &tlas.build, &range);
        if (many_as())
          cmd_build(cmd, 1, &far.build, &range);
        barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
      }
      for (unsigned i = 0; !batch && i < 2; ++i) {
        VkImageMemoryBarrier transition = {
            INFO(IMAGE_MEMORY_BARRIER),
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = images[i].handle,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0,
                             NULL, 0, NULL, 1, &transition);
      }
    }
    for (unsigned i = 0; i < SLOTS; ++i) {
      const unsigned which = i == 1;
      const struct program *p =
          &programs[lifetime_case() && batch == 1 ? 1 : which];
      const uint32_t stamp = 1 + batch * SLOTS + i;
      upload(inputs[i], &stamp, 4);
      void *dst;
      OK(vkMapMemory(dev, staging[i].memory, 0, PLANE_BYTES, 0, &dst));
      memset(dst, 0xcc, PLANE_BYTES);
      vkUnmapMemory(dev, staging[i].memory);
      if (!i && (test_is("inherit") || (test_is("reset") && !batch) ||
                 test_is("invalidate")))
        set_stack(cmd, 4096);
      if (!i && test_is("invalidate"))
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                          programs[1].handle);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, p->handle);
      if (test_is("switch") && !which) {
        set_stack(cmd, 1);
        set_stack(cmd, p->stack + i);
      }
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl,
                              0, 1, &sets[i], 0, NULL);
      if (resource_case()) {
        uint32_t offsets[] = {256 * (3-i), test_is("bad-offset") ? 1024 : 256 * (i + 1)};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl,
                                1, 1, &aux.set[which], 2, offsets);
        uint32_t delta = 10 + i;
        vkCmdPushConstants(cmd, pl, range.stageFlags, 16, 4, &delta);
      }
      VkStridedDeviceAddressRegionKHR empty = {0};
      VkStridedDeviceAddressRegionKHR raygen = p->regions[0];
      if (test_is("stale") && batch == 2 && !i)
        raygen = retired.regions[0];
      if (test_is("wrong-kind"))
        raygen = p->regions[1];
      if (test_is("bad-raygen"))
        raygen.size += 32;
      const struct program *miss = test_is("foreign-miss") ? &programs[1] : p;
      const struct program *hit = test_is("foreign-hit") ? &programs[1] : p;
      trace(cmd, &raygen, &miss->regions[1], &hit->regions[2], &empty, w, h, 1);
      barrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
              VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_ACCESS_TRANSFER_READ_BIT);
      VkBufferImageCopy copy = {
          .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
          .imageExtent = {w, h, 1}};
      vkCmdCopyImageToBuffer(cmd, images[which].handle, VK_IMAGE_LAYOUT_GENERAL,
                             staging[i].handle, 1, &copy);
      barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR |
                  VK_PIPELINE_STAGE_HOST_BIT,
              VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    }
    OK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit = {INFO(SUBMIT_INFO), .commandBufferCount = 1,
                           .pCommandBuffers = &cmd};
    CHECK(vkGetFenceStatus(dev, fence) == VK_NOT_READY);
    VkResult result = vkQueueSubmit(queue, 1, &submit, fence);
    if (test_is("zero-raygen") || test_is("bad-offset") || test_is("invalidate") || test_is("wrong-kind") ||
        test_is("bad-raygen") || test_is("bad-vertex") || test_is("bad-max") ||
        test_is("bad-index") || test_is("bad-transform") ||
        (batch && (test_is("reset") || test_is("bad-rebuild") ||
                   test_is("bad-batch"))) ||
        (batch == 2 && test_is("stale"))) {
      CHECK(result == VK_ERROR_DEVICE_LOST);
      CHECK(vkGetFenceStatus(dev, fence) != VK_SUCCESS);
      printf("CONTRACT_REJECTED case=%s batch=%u result=%d\n", scenario, batch,
             result);
      break;
    }
    OK(result);
    printf("MULTI_SUBMIT batch=%u cmd=%p fence=%p\n", batch, (void *)cmd,
           (void *)fence);
    OK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    OK(vkGetFenceStatus(dev, fence));
    printf("MULTI_WAIT batch=%u fence=%p\n", batch, (void *)fence);
    for (unsigned i = 0; i < SLOTS; ++i)
      check_plane(staging[i], batch, i, w, h, 1 + batch * SLOTS + i);
    printf(
        "MULTI_BATCH batch=%u extent=%ux%u cmd=%p fence=%p traces=3 planes=3\n",
        batch, w, h, (void *)cmd, (void *)fence);
  }
  if (retired.sbt.handle)
    drop_buffer(retired.sbt);
  vkDestroyFence(dev, fence, NULL);
  vkDestroyCommandPool(dev, cmd_pool, NULL);
  vkDestroyDescriptorPool(dev, pool, NULL);
  for (unsigned i = 0; i < SLOTS; ++i) {
    drop_buffer(inputs[i]);
    drop_buffer(staging[i]);
  }
  for (unsigned i = 0; i < 2; ++i) {
    vkDestroyImageView(dev, images[i].view, NULL);
    vkDestroyImage(dev, images[i].handle, NULL);
    vkFreeMemory(dev, images[i].memory, NULL);
    drop_buffer(programs[i].sbt);
    vkDestroyPipeline(dev, programs[i].handle, NULL);
  }
  vkDestroyPipelineLayout(dev, pl, NULL);
  if (resource_case()) destroy_extra(&aux);
  vkDestroyDescriptorSetLayout(dev, layout, NULL);
  if (many_as()) {
    destroy_as(dev, far.handle, NULL);
    drop_buffer(far.scratch);
    drop_buffer(far.store);
    drop_buffer(far_inst);
  }
  if (test_is("rebuild"))
    destroy_as(dev, blas.handle, NULL);
  if (extra.handle) {
    destroy_as(dev, extra.handle, NULL);
    drop_buffer(extra.scratch);
    drop_buffer(extra.store);
  }
  destroy_as(dev, tlas.handle, NULL);
  if (!test_is("rebuild"))
    destroy_as(dev, blas.handle, NULL);
  drop_buffer(tlas.scratch);
  drop_buffer(tlas.store);
  drop_buffer(blas.scratch);
  drop_buffer(blas.store);
  drop_buffer(ib);
  if (geometry.index.handle)
    drop_buffer(geometry.index);
  if (geometry.transform.handle)
    drop_buffer(geometry.transform);
  drop_buffer(geometry.vertex);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(instance, NULL);
  return 0;
}
