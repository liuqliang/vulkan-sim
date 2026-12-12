/* Functional readback for the two RGBA32F bindings of a single-frame RayTracer dispatch. */
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t width, height;
static size_t plane_size;
static VkPhysicalDevice physical;
static VkDevice device;
static struct { VkImage image; VkImageView view; } storage[2];
static unsigned storage_count;
static VkImage binding[2];
static VkBuffer buffer;
static VkDeviceMemory memory;
static VkCommandBuffer traced;
static int saved;
static PFN_vkCmdTraceRaysKHR trace_rays;

static void check(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "RT_IMAGE_READBACK error %s\n", message);
        abort();
    }
}

static uint32_t dimension(const char *name)
{
    const char *value = getenv(name);
    if (!value) return 8;
    char *end;
    errno = 0;
    unsigned long n = strtoul(value, &end, 10);
    check(*value >= '1' && *value <= '9' && !*end && !errno && n <= UINT32_MAX,
          "invalid readback dimension");
    return (uint32_t)n;
}

#define NEXT(name) ((PFN_##name)dlsym(RTLD_NEXT, #name))

VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice gpu, const VkDeviceCreateInfo *ci,
    const VkAllocationCallbacks *alloc, VkDevice *out)
{
    VkResult result = NEXT(vkCreateDevice)(gpu, ci, alloc, out);
    if (result == VK_SUCCESS) {
        check(!device, "expected one device");
        width = dimension("RT_READBACK_WIDTH");
        height = dimension("RT_READBACK_HEIGHT");
        check((uint64_t)width * height <= SIZE_MAX / 32, "two readback planes exceed size_t");
        plane_size = (size_t)width * height * 16;
        physical = gpu;
        device = *out;
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(VkDevice dev, const VkImageCreateInfo *ci,
    const VkAllocationCallbacks *alloc, VkImage *out)
{
    int track = ci->imageType == VK_IMAGE_TYPE_2D && ci->format == VK_FORMAT_R32G32B32A32_SFLOAT &&
                ci->extent.width == width && ci->extent.height == height && ci->extent.depth == 1 &&
                (ci->usage & VK_IMAGE_USAGE_STORAGE_BIT);
    VkImageCreateInfo info = *ci;
    if (track)
        info.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkResult result = NEXT(vkCreateImage)(dev, &info, alloc, out);
    if (track && result == VK_SUCCESS) {
        check(storage_count < 2, "unexpected additional storage image");
        storage[storage_count++].image = *out;
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(VkDevice dev, const VkImageViewCreateInfo *ci,
    const VkAllocationCallbacks *alloc, VkImageView *out)
{
    VkResult result = NEXT(vkCreateImageView)(dev, ci, alloc, out);
    if (result == VK_SUCCESS) {
        for (unsigned i = 0; i < storage_count; ++i) {
            if (ci->image != storage[i].image) continue;
            check(!storage[i].view && ci->format == VK_FORMAT_R32G32B32A32_SFLOAT &&
                  ci->subresourceRange.baseMipLevel == 0 && ci->subresourceRange.baseArrayLayer == 0,
                  "unexpected storage view");
            storage[i].view = *out;
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(VkDevice dev, uint32_t count,
    const VkWriteDescriptorSet *writes, uint32_t copy_count, const VkCopyDescriptorSet *copies)
{
    check(!copy_count, "descriptor copies unsupported by readback probe");
    for (unsigned i = 0; i < count; ++i) {
        const VkWriteDescriptorSet *w = &writes[i];
        if (w->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
            (w->dstBinding != 1 && w->dstBinding != 2)) continue;
        check(w->descriptorCount == 1 && !w->dstArrayElement &&
              w->pImageInfo->imageLayout == VK_IMAGE_LAYOUT_GENERAL, "unexpected storage binding");
        VkImage img = VK_NULL_HANDLE;
        for (unsigned j = 0; j < storage_count; ++j)
            if (storage[j].view == w->pImageInfo->imageView) img = storage[j].image;
        VkImage *slot = &binding[w->dstBinding - 1];
        check(img && (!*slot || *slot == img), "ambiguous storage image across descriptor sets");
        *slot = img;
    }
    if (getenv("RT_READBACK_SWAP_BINDINGS")) {
        VkWriteDescriptorSet *swapped = count ? malloc(count * sizeof(*swapped)) : NULL;
        check(!count || swapped, "copy storage writes");
        for (unsigned i=0; i<count; ++i) {
            swapped[i] = writes[i];
            if (writes[i].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                (writes[i].dstBinding == 1 || writes[i].dstBinding == 2))
                swapped[i].dstBinding = 3 - writes[i].dstBinding;
        }
        NEXT(vkUpdateDescriptorSets)(dev, count, swapped, copy_count, copies);
        free(swapped);
    } else {
        NEXT(vkUpdateDescriptorSets)(dev, count, writes, copy_count, copies);
    }
}

static void create_readback(void)
{
    VkBufferCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 2 * plane_size, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    check(vkCreateBuffer(device, &ci, NULL, &buffer) == VK_SUCCESS, "create buffer");
    VkMemoryRequirements req;
    VkPhysicalDeviceMemoryProperties props;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i;
    for (i = 0; i < props.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags) break;
    check(i < props.memoryTypeCount, "host-coherent memory type");
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    check(vkAllocateMemory(device, &ai, NULL, &memory) == VK_SUCCESS, "allocate buffer");
    check(vkBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS, "bind buffer");
}

static VKAPI_ATTR void VKAPI_CALL trace(VkCommandBuffer cb,
    const VkStridedDeviceAddressRegionKHR *raygen, const VkStridedDeviceAddressRegionKHR *miss,
    const VkStridedDeviceAddressRegionKHR *hit, const VkStridedDeviceAddressRegionKHR *call,
    uint32_t w, uint32_t h, uint32_t d)
{
    check(!traced && w == width && h == height && d == 1, "expected one dispatch matching the readback extent");
    check(binding[0] && binding[1] && binding[0] != binding[1], "two distinct storage bindings required");
    traced = cb;
    create_readback();
    trace_rays(cb, raygen, miss, hit, call, w, h, d);
    VkMemoryBarrier before = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &before, 0, NULL, 0, NULL);
    for (unsigned i = 0; i < 2; ++i) {
        VkBufferImageCopy region = {.bufferOffset = i * plane_size,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {w, h, d}};
        vkCmdCopyImageToBuffer(cb, binding[i], VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &region);
    }
    VkMemoryBarrier after = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &after, 0, NULL, 0, NULL);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice dev, const char *name)
{
    PFN_vkVoidFunction fn = NEXT(vkGetDeviceProcAddr)(dev, name);
    if (fn && !strcmp(name, "vkCmdTraceRaysKHR")) {
        trace_rays = (PFN_vkCmdTraceRaysKHR)fn;
        return (PFN_vkVoidFunction)trace;
    }
    return fn;
}

static void save_planes(void)
{
    void *data;
    check(vkMapMemory(device, memory, 0, 2 * plane_size, 0, &data) == VK_SUCCESS, "map buffer");
    const char *dir = getenv("RT_READBACK_DIR");
    check(dir != NULL, "set RT_READBACK_DIR");
    for (unsigned i = 0; i < 2; ++i) {
        char path[1024];
        int len = snprintf(path, sizeof(path), "%s/binding-%u.rgba32f", dir, i + 1);
        check(len > 0 && len < (int)sizeof(path), "readback path");
        FILE *f = fopen(path, "wb");
        check(f && fwrite((const char *)data + i * plane_size, 1, plane_size, f) == plane_size &&
              fclose(f) == 0, "save image");
        fprintf(stderr, "RT_IMAGE_READBACK binding=%u format=RGBA32F width=%u height=%u bytes=%zu\n",
                i + 1, width, height, plane_size);
    }
    vkUnmapMemory(device, memory);
    saved = 1;
}

VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue q, uint32_t count,
    const VkSubmitInfo *submits, VkFence fence)
{
    VkResult result = NEXT(vkQueueSubmit)(q, count, submits, fence);
    if (result != VK_SUCCESS || !traced || saved) return result;
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned j = 0; j < submits[i].commandBufferCount; ++j) {
            if (submits[i].pCommandBuffers[j] != traced) continue;
            VkResult completed = fence ? vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) :
                                         vkQueueWaitIdle(q);
            check(completed == VK_SUCCESS, "wait for traced command buffer");
            fprintf(stderr, "RT_IMAGE_READBACK completion=%s\n", fence ? "fence" : "queue-idle");
            save_planes();
            return result;
        }
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice dev, const VkAllocationCallbacks *alloc)
{
    if (dev == device) {
        check(saved, "traced command buffer was not read back");
        vkDestroyBuffer(dev, buffer, NULL);
        vkFreeMemory(dev, memory, NULL);
    }
    NEXT(vkDestroyDevice)(dev, alloc);
}
