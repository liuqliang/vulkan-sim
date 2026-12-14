/* Compare a fresh Vulkan compute pipeline, or time native Vulkan dispatches.
 * Input is compute_scale.comp. Every native invocation owns its mapped buffer. */
#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VK(call) do { VkResult err = (call); if (err != VK_SUCCESS) { \
    fprintf(stderr, "%s: %d\n", #call, err); exit(1); } } while (0)
static void need(int condition, const char *reason) {
    if (!condition) { fprintf(stderr, "%s\n", reason); exit(1); }
}
static uint64_t now_ns(void) {
    struct timespec t;
    need(clock_gettime(CLOCK_MONOTONIC_RAW, &t) == 0, "monotonic clock");
    return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}
enum { words = 65536, workgroup = 64 };
static uint32_t expected(uint32_t x) {
    for (int i = 0; i < 128; ++i) {
        x = x * 1664525u + 1013904223u;
        x ^= x >> 13;
    }
    return x;
}
int main(int argc, char **argv) {
    need(argc == 4, "usage: bench_nvk_vulkan shader.spv nvk|nvidia probe|compile|dispatch");
    const int probe = !strcmp(argv[3],"probe");
    const int nvk = !strcmp(argv[2], "nvk"), dispatch = !strcmp(argv[3], "dispatch");
    need((nvk || !strcmp(argv[2],"nvidia")) && (dispatch || probe || !strcmp(argv[3],"compile")), "unknown mode");
    need(!dispatch || !getenv("NOUVEAU_CHIPSET"), "physical dispatch requires a native kernel driver");
    FILE *f = fopen(argv[1], "rb");
    need(f && !fseek(f, 0, SEEK_END), "open SPIR-V");
    long size = ftell(f);
    need(size > 0 && size % 4 == 0 && !fseek(f, 0, SEEK_SET), "SPIR-V size");
    uint32_t *spirv = malloc(size);
    need(spirv && fread(spirv, 1, size, f) == (size_t)size && spirv[0] == 0x07230203, "read SPIR-V");
    fclose(f);
    VkApplicationInfo app = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo inst = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo=&app};
    VkInstance instance;
    VK(vkCreateInstance(&inst, NULL, &instance));
    uint32_t count = 0;
    VK(vkEnumeratePhysicalDevices(instance, &count, NULL));
    printf("device_count %u\n", count);
    need(count == 1, "expected one physical device under selected ICD");
    VkPhysicalDevice pd;
    VK(vkEnumeratePhysicalDevices(instance, &count, &pd));
    VkPhysicalDeviceIDProperties identity = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceDriverProperties driver = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, .pNext=&identity};
    VkPhysicalDeviceProperties2 props = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext=&driver};
    vkGetPhysicalDeviceProperties2(pd, &props);
    need(props.properties.vendorID == 0x10de && props.properties.deviceID == 0x2f06 &&
         driver.driverID == (nvk ? VK_DRIVER_ID_MESA_NVK : VK_DRIVER_ID_NVIDIA_PROPRIETARY), "expected RTX 5060 GB206 driver");
    printf("driver %s %s\ndevice %s\nuuid ", driver.driverName, driver.driverInfo, props.properties.deviceName);
    for (unsigned i=0; i<VK_UUID_SIZE; ++i) printf("%02x", identity.deviceUUID[i]);
    printf("\n");
    if (probe) { free(spirv); vkDestroyInstance(instance,NULL); return 0; }
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, NULL);
    VkQueueFamilyProperties *queues = calloc(count, sizeof(*queues));
    need(queues != NULL, "allocate queue properties");
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, queues);
    unsigned family = 0;
    while (family < count && !(queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;
    need(family < count && (!dispatch || queues[family].timestampValidBits), "compute queue or timestamps unavailable");
    unsigned valid_bits = queues[family].timestampValidBits;
    free(queues);
    float priority = 1.f;
    VkDeviceQueueCreateInfo q = {.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex=family,
        .queueCount=1, .pQueuePriorities=&priority};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        .bufferDeviceAddress=VK_TRUE};
    VkPhysicalDeviceFeatures features = {.shaderInt64=VK_TRUE};
    VkDeviceCreateInfo di = {.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext=&bda, .pEnabledFeatures=&features,
        .queueCreateInfoCount=1, .pQueueCreateInfos=&q};
    VkDevice dev;
    VK(vkCreateDevice(pd, &di, NULL, &dev));
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    uint32_t *mapped = NULL;
    VkDeviceAddress addr = 0;
    if (dispatch) {
        VkBufferCreateInfo bi = {.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size=words*8,
            .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
        VK(vkCreateBuffer(dev, &bi, NULL, &buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        uint32_t type = UINT32_MAX;
        VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (unsigned i = 0; i < mp.memoryTypeCount; ++i) {
            unsigned flags = mp.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u<<i)) && (flags & required)==required &&
                (type==UINT32_MAX || (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) type=i;
        }
        need(type != UINT32_MAX, "no host-visible coherent buffer memory");
        VkMemoryAllocateFlagsInfo af = {.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
        VkMemoryAllocateInfo ai = {.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext=&af,
            .allocationSize=req.size, .memoryTypeIndex=type};
        VK(vkAllocateMemory(dev, &ai, NULL, &memory));
        VK(vkBindBufferMemory(dev, buf, memory, 0));
        VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&mapped));
        VkBufferDeviceAddressInfo address_info = {.sType=VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer=buf};
        addr = vkGetBufferDeviceAddress(dev, &address_info);
        need(addr && !(addr & 3), "device address");
        for (unsigned i=0; i<words; ++i) mapped[i] = i * 2654435761u + 17u;
        printf("memory_flags %u\n", mp.memoryTypes[type].propertyFlags);
    }
    VkPushConstantRange push = {.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, .size=32};
    VkPipelineLayoutCreateInfo li = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount=1, .pPushConstantRanges=&push};
    VkPipelineLayout layout;
    VK(vkCreatePipelineLayout(dev, &li, NULL, &layout));
    VkShaderModuleCreateInfo mi = {.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize=size, .pCode=spirv};
    VkShaderModule module;
    VK(vkCreateShaderModule(dev, &mi, NULL, &module));
    free(spirv);
    VkPipelineCreationFeedback feedback = {0};
    VkPipelineCreationFeedbackCreateInfo fi = {.sType=VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
        .pPipelineCreationFeedback=&feedback};
    VkComputePipelineCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .pNext=&fi,
        .layout=layout, .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage=VK_SHADER_STAGE_COMPUTE_BIT, .module=module, .pName="main"}};
    VkPipeline pipeline;
    uint64_t start = now_ns();
    VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipeline));
    uint64_t duration = now_ns() - start;
    printf("compile_ns %" PRIu64 " %u %" PRIu64 "\n", duration, feedback.flags, feedback.duration);
    if (dispatch) {
        printf("timestamp_period_ns %.9g\ntimestamp_valid_bits %u\n", props.properties.limits.timestampPeriod, valid_bits);
        VkQueryPoolCreateInfo qi = {.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType=VK_QUERY_TYPE_TIMESTAMP, .queryCount=2};
        VkQueryPool queries;
        VK(vkCreateQueryPool(dev, &qi, NULL, &queries));
        VkCommandPoolCreateInfo pi = {.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex=family};
        VkCommandPool pool;
        VK(vkCreateCommandPool(dev, &pi, NULL, &pool));
        VkCommandBufferAllocateInfo ca = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1};
        VkCommandBuffer cb;
        VK(vkAllocateCommandBuffers(dev, &ca, &cb));
        VkCommandBufferBeginInfo begin = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cb, &begin));
        vkCmdResetQueryPool(cb, queries, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(addr), &addr);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
        vkCmdDispatch(cb, words/workgroup, 1, 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
        VkMemoryBarrier output = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,&output,0,NULL,0,NULL);
        VK(vkEndCommandBuffer(cb));
        VkQueue queue;
        vkGetDeviceQueue(dev, family, 0, &queue);
        VkSubmitInfo submit = {.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb};
        uint32_t *gold = malloc(words*sizeof(*gold));
        need(gold != NULL, "allocate reference");
        for (unsigned i=0; i<words; ++i) gold[i]=expected(mapped[i]);
        for (int sample=-10; sample<51; ++sample) {
            for (unsigned i=0; i<words; ++i) mapped[words+i]=~gold[i];
            VK(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE));
            VK(vkQueueWaitIdle(queue));
            uint64_t t[2];
            VK(vkGetQueryPoolResults(dev,queries,0,2,sizeof(t),t,sizeof(t[0]),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
            const uint64_t mask = valid_bits==64 ? UINT64_MAX : (1ull<<valid_bits)-1;
            need(!memcmp(mapped+words,gold,words*sizeof(*gold)), "GPU output mismatch");
            if(sample>=0) printf("dispatch_ns %d %.0f\n", sample,
                (double)((t[1]-t[0]) & mask) * props.properties.limits.timestampPeriod);
        }
        printf("verified_words %u\n", words);
        free(gold);
        vkDestroyQueryPool(dev,queries,NULL);
        vkDestroyCommandPool(dev,pool,NULL);
        vkUnmapMemory(dev,memory);
        vkDestroyBuffer(dev,buf,NULL);
        vkFreeMemory(dev,memory,NULL);
    }
    vkDestroyPipeline(dev,pipeline,NULL);
    vkDestroyShaderModule(dev,module,NULL);
    vkDestroyPipelineLayout(dev,layout,NULL);
    vkDestroyDevice(dev,NULL);
    vkDestroyInstance(instance,NULL);
    return 0;
}
