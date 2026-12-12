// Exercise actual loader dispatch, submit-time reads, alias offsets and fence
// reset.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "transfer failed at line %u: %s\n", __LINE__, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define OK(x) REQUIRE((x) == VK_SUCCESS)
int main(void) {
  VkInstance inst;
  VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                           .apiVersion = VK_API_VERSION_1_2};
  VkInstanceCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                             .pApplicationInfo = &app};
  OK(vkCreateInstance(&ic, NULL, &inst));
  uint32_t n = 1;
  VkPhysicalDevice pd;
  OK(vkEnumeratePhysicalDevices(inst, &n, &pd));
  REQUIRE(n == 1);
  VkPhysicalDeviceDriverProperties driver = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &driver};
  vkGetPhysicalDeviceProperties2(pd, &props);
  REQUIRE(driver.driverID == VK_DRIVER_ID_MESA_NVK &&
          strstr(props.properties.deviceName, "Vulkan-Sim"));
  float priority = 1;
  VkDeviceQueueCreateInfo qc = {.sType =
                                    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                .queueCount = 1,
                                .pQueuePriorities = &priority};
  VkDeviceCreateInfo dc = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                           .queueCreateInfoCount = 1,
                           .pQueueCreateInfos = &qc};
  VkDevice dev;
  OK(vkCreateDevice(pd, &dc, NULL, &dev));
  VkQueue q;
  vkGetDeviceQueue(dev, 0, 0, &q);
  VkBufferCreateInfo bc = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = 128,
                           .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT};
  VkBuffer src, dst;
  OK(vkCreateBuffer(dev, &bc, NULL, &src));
  OK(vkCreateBuffer(dev, &bc, NULL, &dst));
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev, src, &req);
  VkDeviceSize step =
      (req.size + req.alignment - 1) / req.alignment * req.alignment;
  VkMemoryAllocateInfo ma = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .allocationSize = step * 3};
  VkDeviceMemory mem;
  OK(vkAllocateMemory(dev, &ma, NULL, &mem));
  OK(vkBindBufferMemory(dev, src, mem, step));
  OK(vkBindBufferMemory(dev, dst, mem, step * 2));
  VkCommandPool pool;
  VkCommandPoolCreateInfo pc = {.sType =
                                    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  OK(vkCreateCommandPool(dev, &pc, NULL, &pool));
  VkCommandBufferAllocateInfo ca = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .commandBufferCount = 1};
  VkCommandBuffer cmd;
  OK(vkAllocateCommandBuffers(dev, &ca, &cmd));
  VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  OK(vkBeginCommandBuffer(cmd, &begin));
  VkBufferCopy region = {.srcOffset = 12, .dstOffset = 28, .size = 64};
  vkCmdCopyBuffer(cmd, src, dst, 1, &region);
  OK(vkEndCommandBuffer(cmd));
  VkFenceCreateInfo fc = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence f;
  OK(vkCreateFence(dev, &fc, NULL, &f));
  VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                     .commandBufferCount = 1,
                     .pCommandBuffers = &cmd};
  for (unsigned pass = 0; pass < 2; pass++) {
    void *p;
    OK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &p));
    unsigned char *data = p;
    memset(data, 0xcc, ma.allocationSize);
    for (unsigned j = 0; j < 64; j++)
      data[step + 12 + j] = (j * 7 + pass) & 255;
    vkUnmapMemory(dev, mem);
    REQUIRE(vkGetFenceStatus(dev, f) == VK_NOT_READY);
    REQUIRE(vkWaitForFences(dev, 1, &f, VK_TRUE, 0) == VK_TIMEOUT);
    OK(vkQueueSubmit(q, 1, &si, f));
    OK(vkWaitForFences(dev, 1, &f, VK_TRUE, UINT64_MAX));
    OK(vkMapMemory(dev, mem, step * 2, 128, 0, &p));
    data = p;
    for (unsigned j = 0; j < 128; j++)
      REQUIRE(data[j] ==
              (j >= 28 && j < 92 ? ((j - 28) * 7 + pass) & 255 : 0xcc));
    vkUnmapMemory(dev, mem);
    OK(vkResetFences(dev, 1, &f));
  }
  vkDestroyFence(dev, f, NULL);
  vkDestroyCommandPool(dev, pool, NULL);
  vkDestroyBuffer(dev, src, NULL);
  vkDestroyBuffer(dev, dst, NULL);
  vkFreeMemory(dev, mem, NULL);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
  puts("NVK_SIM_TRANSFER two submissions, guarded 64-byte offset copies and "
       "fence readbacks passed");
  return 0;
}
