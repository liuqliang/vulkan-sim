// Probe the Vulkan loader and the simulator ICD, including failed commands.
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(x)                                             \
  do {                                                       \
    if (!(x)) {                                              \
      fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); \
      exit(1);                                               \
    }                                                        \
  } while (0)
#define OK(x) CHECK((x) == VK_SUCCESS)
#define INFO(x) .sType = VK_STRUCTURE_TYPE_##x

static void formats(VkPhysicalDevice pd, VkDevice dev) {
  const VkFormat tested[] = {
      VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_B8G8R8A8_UNORM,      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R8G8B8A8_SRGB,       VK_FORMAT_R32_UINT,
      VK_FORMAT_D32_SFLOAT};
  for (unsigned j = 0; j < sizeof(tested) / sizeof(*tested); ++j) {
    VkFormatProperties3 three = {INFO(FORMAT_PROPERTIES_3)};
    VkFormatProperties2 two = {INFO(FORMAT_PROPERTIES_2), .pNext = &three};
    VkFormatProperties f;
    vkGetPhysicalDeviceFormatProperties(pd, tested[j], &f);
    vkGetPhysicalDeviceFormatProperties2(pd, tested[j], &two);
    CHECK(!memcmp(&f, &two.formatProperties, sizeof(f)));
    CHECK(!f.linearTilingFeatures &&
          f.optimalTilingFeatures == three.optimalTilingFeatures);
    CHECK(!!(f.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) ==
          (j < 3));
    if (tested[j] == VK_FORMAT_R16G16B16A16_SFLOAT)
      CHECK(f.bufferFeatures &
            VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR);
    for (unsigned k = 0; k < 5; k++) {
      VkPhysicalDeviceImageFormatInfo2 info = {
          INFO(PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2), .format = tested[j],
          .type = k == 2 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
          .tiling = k == 3 ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
          .usage = k == 1 ? VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                   : k == 4 ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                            : VK_IMAGE_USAGE_SAMPLED_BIT};
      VkImageCreateInfo ci = {INFO(IMAGE_CREATE_INFO),
                              .format = info.format,
                              .imageType = info.type,
                              .extent = {4, 4, 1},
                              .samples = VK_SAMPLE_COUNT_1_BIT,
                              .mipLevels = 1,
                              .arrayLayers = 1,
                              .tiling = info.tiling,
                              .usage = info.usage};
      VkImageFormatProperties props;
      VkImageFormatProperties2 props2 = {INFO(IMAGE_FORMAT_PROPERTIES_2)};
      VkResult want =
          j < 3 && k < 2 ? VK_SUCCESS : VK_ERROR_FORMAT_NOT_SUPPORTED;
      CHECK(vkGetPhysicalDeviceImageFormatProperties(pd, info.format, info.type,
                                                     info.tiling, info.usage, 0,
                                                     &props) == want);
      CHECK(vkGetPhysicalDeviceImageFormatProperties2(pd, &info, &props2) ==
            want);
      CHECK(props.sampleCounts == props2.imageFormatProperties.sampleCounts);
      CHECK(props.sampleCounts == (want ? 0 : VK_SAMPLE_COUNT_1_BIT));
      VkImage image = VK_NULL_HANDLE;
      CHECK(vkCreateImage(dev, &ci, NULL, &image) == want);
      if (want) {
        CHECK(!image);
        continue;
      }
      CHECK(image && props.maxExtent.depth == 1 &&
            props.maxResourceSize >= 256);
      vkDestroyImage(dev, image, NULL);
      ci.samples = VK_SAMPLE_COUNT_4_BIT;
      CHECK(vkCreateImage(dev, &ci, NULL, &image) ==
                VK_ERROR_FORMAT_NOT_SUPPORTED &&
            !image);
    }
  }
  VkSamplerCreateInfo sampler = {INFO(SAMPLER_CREATE_INFO), .maxAnisotropy = 2};
  VkSampler s;
  OK(vkCreateSampler(dev, &sampler, NULL, &s));
  vkDestroySampler(dev, s, NULL);
  sampler.anisotropyEnable = true;
  CHECK(vkCreateSampler(dev, &sampler, NULL, &s) ==
            VK_ERROR_FEATURE_NOT_PRESENT &&
        !s);
  sampler.anisotropyEnable = false;
  sampler.mipLodBias = 1;
  CHECK(vkCreateSampler(dev, &sampler, NULL, &s) ==
            VK_ERROR_FEATURE_NOT_PRESENT &&
        !s);
}

static void compute(VkDevice dev, const char *path) {
  FILE *file = fopen(path, "rb");
  CHECK(file && !fseek(file, 0, SEEK_END));
  long len = ftell(file);
  CHECK(len > 0 && !(len % 4));
  rewind(file);
  uint32_t *data = malloc(len);
  CHECK(data && fread(data, 1, len, file) == (size_t)len);
  fclose(file);
  VkShaderModuleCreateInfo mi = {INFO(SHADER_MODULE_CREATE_INFO),
                                 .codeSize = len, .pCode = data};
  VkShaderModule module;
  OK(vkCreateShaderModule(dev, &mi, NULL, &module));
  free(data);
  VkPipelineLayoutCreateInfo li = {INFO(PIPELINE_LAYOUT_CREATE_INFO)};
  VkPipelineLayout layout;
  OK(vkCreatePipelineLayout(dev, &li, NULL, &layout));
  VkComputePipelineCreateInfo ci = {
      INFO(COMPUTE_PIPELINE_CREATE_INFO), .layout = layout,
      .stage = {INFO(PIPELINE_SHADER_STAGE_CREATE_INFO),
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module,
                .pName = "main"}};
  VkComputePipelineCreateInfo batch[2] = {ci, ci};
  VkPipeline pipelines[2] = {(VkPipeline)(uintptr_t)1,
                             (VkPipeline)(uintptr_t)2};
  CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 2, batch, NULL,
                                 pipelines) == VK_ERROR_FEATURE_NOT_PRESENT &&
        !pipelines[0] && !pipelines[1]);
  vkDestroyPipelineLayout(dev, layout, NULL);
  vkDestroyShaderModule(dev, module, NULL);
  VkCommandPool pool;
  VkCommandBuffer cmd;
  VkCommandPoolCreateInfo pc = {
      INFO(COMMAND_POOL_CREATE_INFO),
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
  OK(vkCreateCommandPool(dev, &pc, NULL, &pool));
  VkCommandBufferAllocateInfo ai = {INFO(COMMAND_BUFFER_ALLOCATE_INFO),
                                    .commandPool = pool,
                                    .commandBufferCount = 1};
  OK(vkAllocateCommandBuffers(dev, &ai, &cmd));
  VkCommandBufferBeginInfo bi = {INFO(COMMAND_BUFFER_BEGIN_INFO)};
  OK(vkBeginCommandBuffer(cmd, &bi));
  vkCmdDispatch(cmd, 1, 1, 1);
  CHECK(vkEndCommandBuffer(cmd) == VK_ERROR_FEATURE_NOT_PRESENT);
  OK(vkResetCommandBuffer(cmd, 0));
  OK(vkBeginCommandBuffer(cmd, &bi));
  OK(vkEndCommandBuffer(cmd));
  vkDestroyCommandPool(dev, pool, NULL);
}

int main(int argc, char **argv) {
  CHECK(argc == 2);
  VkApplicationInfo app = {INFO(APPLICATION_INFO),
                           .apiVersion = VK_API_VERSION_1_2};
  VkInstanceCreateInfo ic = {INFO(INSTANCE_CREATE_INFO),
                             .pApplicationInfo = &app};
  VkInstance instance;
  OK(vkCreateInstance(&ic, NULL, &instance));
  uint32_t count = 1;
  VkPhysicalDevice pd;
  OK(vkEnumeratePhysicalDevices(instance, &count, &pd));
  CHECK(count == 1);
  VkPhysicalDeviceProperties prop;
  vkGetPhysicalDeviceProperties(pd, &prop);
  CHECK(strstr(prop.deviceName, "NVK Vulkan-Sim"));
  VkPhysicalDeviceFeatures features;
  vkGetPhysicalDeviceFeatures(pd, &features);
  CHECK(!features.geometryShader && !features.fillModeNonSolid &&
        !features.samplerAnisotropy);
  VkQueueFamilyProperties queue;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, &queue);
  CHECK(count == 1 && queue.queueCount == 1 &&
        queue.queueFlags == (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT));
  VkExtensionProperties exts[64];
  count = 64;
  OK(vkEnumerateDeviceExtensionProperties(pd, NULL, &count, exts));
  const char *absent[] = {"VK_KHR_swapchain", "VK_KHR_shader_clock",
                          "VK_EXT_descriptor_indexing",
                          "VK_KHR_copy_commands2"};
  for (unsigned i = 0; i < count; i++)
    for (unsigned k = 0; k < sizeof(absent) / sizeof(*absent); k++)
      CHECK(strcmp(exts[i].extensionName, absent[k]));
  float priority = 1;
  VkDeviceQueueCreateInfo qc = {INFO(DEVICE_QUEUE_CREATE_INFO), .queueCount = 1,
                                .pQueuePriorities = &priority};
  VkDeviceCreateInfo dc = {INFO(DEVICE_CREATE_INFO), .queueCreateInfoCount = 1,
                           .pQueueCreateInfos = &qc};
  VkDevice dev;
  OK(vkCreateDevice(pd, &dc, NULL, &dev));
  formats(pd, dev);
  compute(dev, argv[1]);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(instance, NULL);
  puts(
      "PASS NVK simulator capabilities, 35 format queries, samplers and "
      "compute rejection");
}
