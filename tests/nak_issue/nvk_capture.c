/* Compile exactly one compute pipeline. The DRM shim supplies the requested GPU
 * class to the Vulkan ICD; this probe does not submit any commands. */
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define VK_TRY(call) do { VkResult rc = (call); if (rc != VK_SUCCESS) { \
   fprintf(stderr, "%s returned %d\n", #call, rc); return 1; } } while (0)

int main(int argc, char **argv)
{
   if (argc != 3 && argc != 4) return 1;
   FILE *f = fopen(argv[1], "rb");
   if (!f || fseek(f, 0, SEEK_END)) return 1;
   long bytes = ftell(f);
   if (bytes <= 0 || bytes % 4 || fseek(f, 0, SEEK_SET)) return 1;
   uint32_t *words = malloc(bytes);
   if (!words || fread(words, 1, bytes, f) != (size_t)bytes || fclose(f)) return 1;

   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
   VkInstance instance;
   VK_TRY(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   VkPhysicalDevice pd;
   VK_TRY(vkEnumeratePhysicalDevices(instance, &count, &pd));
   VkPhysicalDeviceDriverProperties drv = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
   VkPhysicalDeviceProperties2 props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drv };
   vkGetPhysicalDeviceProperties2(pd, &props);
   if (count != 1 || drv.driverID != VK_DRIVER_ID_MESA_NVK ||
       props.properties.deviceID != strtoul(argv[2], NULL, 16)) return 1;
   fprintf(stderr, "%s %s PCI %04x:%04x\n", drv.driverName, drv.driverInfo,
           props.properties.vendorID, props.properties.deviceID);
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, NULL);
   VkQueueFamilyProperties *queues = calloc(count, sizeof(*queues));
   if (!queues) return 1;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, queues);
   uint32_t family = 0;
   while (family < count && !(queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;
   free(queues);
   if (family == count) return 1;
   float priority = 1.0f;
   VkDeviceQueueCreateInfo q = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority };
   VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, .bufferDeviceAddress = VK_TRUE };
   VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &bda, .queueCreateInfoCount = 1, .pQueueCreateInfos = &q };
   VkDevice device;
   VK_TRY(vkCreateDevice(pd, &dci, NULL, &device));

   VkPushConstantRange push = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 20 };
   VkPipelineLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &push };
   VkPipelineLayout layout;
   VK_TRY(vkCreatePipelineLayout(device, &lci, NULL, &layout));
   VkShaderModuleCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .pCode = words, .codeSize = bytes };
   VkShaderModule module;
   VK_TRY(vkCreateShaderModule(device, &sci, NULL, &module));
   free(words);
   VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" }, .layout = layout };
   if (argc == 4 && setenv("VSIM_NVK_EXPORT", argv[3], 1)) return 1;
   fputs("BEGIN_PIPELINE\n", stderr);
   VkPipeline pipeline;
   VK_TRY(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, NULL, &pipeline));
   fputs("END_PIPELINE\n", stderr);
   vkDestroyPipeline(device, pipeline, NULL);
   vkDestroyShaderModule(device, module, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   return 0;
}
