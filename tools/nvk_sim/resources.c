#include <stdlib.h>
#include <string.h>

#include "sim.h"
#include "util/u_math.h"
#include "vk_buffer.h"
#include "vk_sampler.h"
#include "vk_util.h"

void *sim_map(struct sim_device *dev, uint64_t address, uint64_t size) {
  if (!address) return NULL;
  void *host = NULL;
  simple_mtx_lock(&dev->memory_lock);
  list_for_each_entry(struct sim_memory, m, &dev->allocations, link) {
    if (address < m->address) continue;
    uint64_t off = address - m->address;
    if (off < m->vk.size && size <= m->vk.size - off) {
      host = m->host + off;
      break;
    }
  }
  simple_mtx_unlock(&dev->memory_lock);
  return host;
}
static VkResult allocate(VkDevice h, const VkMemoryAllocateInfo *info,
                         const VkAllocationCallbacks *a, VkDeviceMemory *out) {
  struct sim_device *dev = sim_device(h);
  if (info->memoryTypeIndex != 0 || !info->allocationSize ||
      info->allocationSize > SIZE_MAX)
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  struct sim_memory *m =
      vk_device_memory_create(&dev->nvk.vk, info, a, sizeof(*m));
  if (!m) return VK_ERROR_OUT_OF_HOST_MEMORY;
  if (posix_memalign((void **)&m->host, 256, m->vk.size)) {
    vk_device_memory_destroy(&dev->nvk.vk, a, &m->vk);
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  memset(m->host, 0, m->vk.size);
  pthread_mutex_lock(&sim_runtime_lock);
  m->address = (uintptr_t)gpgpusim_allocBuffer(m->host, m->vk.size);
  pthread_mutex_unlock(&sim_runtime_lock);
  simple_mtx_lock(&dev->memory_lock);
  list_addtail(&m->link, &dev->allocations);
  simple_mtx_unlock(&dev->memory_lock);
  *out = vk_device_memory_to_handle(&m->vk);
  return VK_SUCCESS;
}
static void release(VkDevice h, VkDeviceMemory handle,
                    const VkAllocationCallbacks *a) {
  if (!handle) return;
  struct sim_device *dev = sim_device(h);
  struct sim_memory *m =
      (struct sim_memory *)vk_device_memory_from_handle(handle);
  simple_mtx_lock(&dev->memory_lock);
  list_del(&m->link);
  simple_mtx_unlock(&dev->memory_lock);
  pthread_mutex_lock(&sim_runtime_lock);
  vsim_release_memory(m->address);
  pthread_mutex_unlock(&sim_runtime_lock);
  free(m->host);
  vk_device_memory_destroy(&dev->nvk.vk, a, &m->vk);
}
static VkResult map(VkDevice h, const VkMemoryMapInfo *i, void **out) {
  struct sim_memory *m =
      (struct sim_memory *)vk_device_memory_from_handle(i->memory);
  if (i->offset >= m->vk.size ||
      (i->size != VK_WHOLE_SIZE && i->size > m->vk.size - i->offset))
    return VK_ERROR_MEMORY_MAP_FAILED;
  *out = m->host + i->offset;
  return VK_SUCCESS;
}
static VkResult unmap(VkDevice h, const VkMemoryUnmapInfo *i) {
  return VK_SUCCESS;
}
static VkResult coherent(VkDevice h, uint32_t count,
                         const VkMappedMemoryRange *ranges) {
  return VK_SUCCESS;
}
static VkResult bind_buffers(VkDevice h, uint32_t count,
                             const VkBindBufferMemoryInfo *infos) {
  for (unsigned i = 0; i < count; ++i) {
    struct nvk_buffer *b = nvk_buffer_from_handle(infos[i].buffer);
    struct sim_memory *m =
        (struct sim_memory *)vk_device_memory_from_handle(infos[i].memory);
    if (infos[i].memoryOffset > m->vk.size ||
        b->vk.size > m->vk.size - infos[i].memoryOffset)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    b->vk.device_address = m->address + infos[i].memoryOffset;
  }
  return VK_SUCCESS;
}
// Keep legacy and *2 queries, image allocation and the descriptor ABI on the
// same list. AS vertex formats are independent of image support.
static unsigned texel_size(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return 16;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_UNORM:
      return 4;
    default:
      return 0;
  }
}
static void format_properties(VkPhysicalDevice h, VkFormat format,
                              VkFormatProperties2 *out) {
  const VkFormatProperties features = {
      .optimalTilingFeatures = texel_size(format)
          ? VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT : 0,
      .bufferFeatures = sim_vertex_width(format)
          ? VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR : 0,
  };
  out->formatProperties = features;
  vk_foreach_struct(ext, out->pNext) {
    if (ext->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
      VkFormatProperties3 *f = (VkFormatProperties3 *)ext;
      f->optimalTilingFeatures = features.optimalTilingFeatures;
      f->linearTilingFeatures = 0;
      f->bufferFeatures = features.bufferFeatures;
    }
  }
}
static bool image_supported(VkFormat format, VkImageType type,
                            VkImageTiling tiling, VkImageUsageFlags usage,
                            VkImageCreateFlags flags) {
  const VkImageUsageFlags supported =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  return texel_size(format) && type == VK_IMAGE_TYPE_2D &&
         tiling == VK_IMAGE_TILING_OPTIMAL && usage && !(usage & ~supported) &&
         !(flags & ~VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
}
static VkResult image_properties(VkPhysicalDevice h,
                                 const VkPhysicalDeviceImageFormatInfo2 *i,
                                 VkImageFormatProperties2 *out) {
  out->imageFormatProperties = (VkImageFormatProperties){0};
  if (!image_supported(i->format, i->type, i->tiling, i->usage, i->flags))
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
  const struct vk_properties *props = &nvk_physical_device_from_handle(h)->vk.properties;
  const uint32_t dim = (i->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ?
                       props->maxImageDimensionCube : props->maxImageDimension2D;
  out->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = {dim, dim, 1},
      .maxMipLevels = util_logbase2(dim) + 1,
      .maxArrayLayers = props->maxImageArrayLayers,
      .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxResourceSize = props->maxMemoryAllocationSize,
  };
  return VK_SUCCESS;
}
void sim_format_dispatch(struct vk_physical_device_dispatch_table *d) {
  d->GetPhysicalDeviceFormatProperties2 = format_properties;
  d->GetPhysicalDeviceImageFormatProperties2 = image_properties;
}
static VkResult create_image(VkDevice h, const VkImageCreateInfo *i,
                             const VkAllocationCallbacks *a, VkImage *out) {
  *out = VK_NULL_HANDLE;
  const struct vk_properties *props = &sim_device(h)->nvk.vk.physical->properties;
  const uint32_t dim = MAX2(i->extent.width, i->extent.height);
  if (!image_supported(i->format, i->imageType, i->tiling, i->usage, i->flags) ||
      !i->extent.width || !i->extent.height || dim > props->maxImageDimension2D ||
      ((i->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       (i->extent.width != i->extent.height || i->arrayLayers < 6 ||
        dim > props->maxImageDimensionCube)) ||
      i->extent.depth != 1 || i->samples != VK_SAMPLE_COUNT_1_BIT ||
      !i->mipLevels || i->mipLevels > util_logbase2(dim) + 1 ||
      !i->arrayLayers || i->arrayLayers > props->maxImageArrayLayers) {
    fprintf(stderr, "NVK_SIM_UNSUPPORTED api=vkCreateImage format=%d type=%d "
                    "tiling=%d usage=0x%x samples=%u extent=%ux%ux%u\n",
            i->format, i->imageType, i->tiling, i->usage, i->samples,
            i->extent.width, i->extent.height, i->extent.depth);
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
  }
  const unsigned texel = texel_size(i->format);
  struct sim_image *img =
      vk_image_create(&sim_device(h)->nvk.vk, i, a, sizeof(*img));
  if (!img) return VK_ERROR_OUT_OF_HOST_MEMORY;
  img->texel_size = texel;
  uint64_t total = 0;
  for (uint32_t level = 0; level < i->mipLevels; ++level) {
    struct sim_level *l = &img->levels[level];
    l->width = MAX2(1u, i->extent.width >> level);
    l->height = MAX2(1u, i->extent.height >> level);
    l->pitch = align64((uint64_t)l->width * texel, 64);
    l->offset = total;
    if (l->height > (UINT64_MAX - total) / l->pitch) goto overflow;
    total += l->pitch * l->height;
  }
  img->layer_stride = total;
  if (total > props->maxMemoryAllocationSize / i->arrayLayers) {
  overflow:
    vk_image_destroy(&sim_device(h)->nvk.vk, a, &img->nvk.vk);
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  img->size = total * i->arrayLayers;
  *out = nvk_image_to_handle(&img->nvk);
  return VK_SUCCESS;
}
static void destroy_image(VkDevice h, VkImage handle,
                          const VkAllocationCallbacks *a) {
  if (handle)
    vk_image_destroy(&sim_device(h)->nvk.vk, a, &sim_image(handle)->nvk.vk);
}
static void image_req(VkDevice h, const VkImageMemoryRequirementsInfo2 *i,
                      VkMemoryRequirements2 *out) {
  out->memoryRequirements =
      (VkMemoryRequirements){sim_image(i->image)->size, 256, 1};
}
static VkResult bind_images(VkDevice h, uint32_t count,
                            const VkBindImageMemoryInfo *infos) {
  for (unsigned i = 0; i < count; ++i) {
    struct sim_image *img = sim_image(infos[i].image);
    struct sim_memory *m =
        (struct sim_memory *)vk_device_memory_from_handle(infos[i].memory);
    if (infos[i].memoryOffset > m->vk.size ||
        img->size > m->vk.size - infos[i].memoryOffset)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    img->address = m->address + infos[i].memoryOffset;
    img->host = m->host + infos[i].memoryOffset;
  }
  return VK_SUCCESS;
}
static VkResult create_view(VkDevice h, const VkImageViewCreateInfo *i,
                            const VkAllocationCallbacks *a, VkImageView *out) {
  *out = VK_NULL_HANDLE;
  const struct vk_image *img = &sim_image(i->image)->nvk.vk;
  const VkImageSubresourceRange *range = &i->subresourceRange;
  const bool cube = i->viewType == VK_IMAGE_VIEW_TYPE_CUBE;
  if ((i->viewType != VK_IMAGE_VIEW_TYPE_2D &&
       i->viewType != VK_IMAGE_VIEW_TYPE_2D_ARRAY && !cube) ||
      (cube && !(img->create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)) ||
      i->format != img->format || !range->levelCount || !range->layerCount ||
      range->baseMipLevel >= img->mip_levels ||
      range->baseArrayLayer >= img->array_layers ||
      (range->levelCount != VK_REMAINING_MIP_LEVELS &&
       range->levelCount > img->mip_levels - range->baseMipLevel) ||
      (range->layerCount != VK_REMAINING_ARRAY_LAYERS &&
       range->layerCount > img->array_layers - range->baseArrayLayer))
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
  struct vk_image_view *v =
      vk_image_view_create(&sim_device(h)->nvk.vk, false, i, a, sizeof(*v));
  if (!v) return VK_ERROR_OUT_OF_HOST_MEMORY;
  if ((cube && v->layer_count != 6) ||
      (v->view_type == VK_IMAGE_VIEW_TYPE_2D && v->layer_count != 1) ||
      ((v->level_count > 1 || v->view_type != VK_IMAGE_VIEW_TYPE_2D) &&
       !(img->usage & VK_IMAGE_USAGE_SAMPLED_BIT))) {
    vk_image_view_destroy(&sim_device(h)->nvk.vk, a, v);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  *out = vk_image_view_to_handle(v);
  return VK_SUCCESS;
}
static void destroy_view(VkDevice h, VkImageView v,
                         const VkAllocationCallbacks *a) {
  if (v)
    vk_image_view_destroy(&sim_device(h)->nvk.vk, a,
                          vk_image_view_from_handle(v));
}
static VkResult create_sampler(VkDevice h, const VkSamplerCreateInfo *i,
                               const VkAllocationCallbacks *a, VkSampler *out) {
  *out = VK_NULL_HANDLE;
  if (i->flags || i->anisotropyEnable || i->mipLodBias != 0 ||
      i->unnormalizedCoordinates || i->compareEnable ||
      i->mipmapMode > VK_SAMPLER_MIPMAP_MODE_LINEAR || i->minLod > i->maxLod ||
      i->addressModeU > VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
      i->addressModeV > VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
      i->addressModeW > VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
      i->magFilter > VK_FILTER_LINEAR || i->minFilter > VK_FILTER_LINEAR) {
    fprintf(stderr, "NVK_SIM_UNSUPPORTED api=vkCreateSampler "
                    "reason=requires_normalized_noncomparison_filtering\n");
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  struct sim_sampler *s =
      vk_sampler_create(&sim_device(h)->nvk.vk, i, a, sizeof(*s));
  if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
  vk_sampler_state_init(&s->state, i);
  *out = vk_sampler_to_handle(&s->vk);
  return VK_SUCCESS;
}
static void destroy_sampler(VkDevice h, VkSampler s,
                            const VkAllocationCallbacks *a) {
  if (s)
    vk_sampler_destroy(&sim_device(h)->nvk.vk, a, vk_sampler_from_handle(s));
}
static uint8_t *buffer_ptr(struct sim_device *dev, VkBuffer handle,
                           uint64_t offset, uint64_t size) {
  struct vk_buffer *b = vk_buffer_from_handle(handle);
  if (offset > b->size || size > b->size - offset) return NULL;
  return sim_map(dev, b->device_address + offset, size);
}
static const struct sim_level *region(const struct sim_image *img,
                                      VkImageSubresourceLayers s, VkOffset3D o,
                                      VkExtent3D e) {
  if (!img->host || o.z || o.x < 0 || o.y < 0 || e.depth != 1 ||
      s.mipLevel >= img->nvk.vk.mip_levels || s.layerCount != 1 ||
      s.baseArrayLayer >= img->nvk.vk.array_layers)
    return NULL;
  const struct sim_level *l = &img->levels[s.mipLevel];
  return (uint64_t)o.x + e.width <= l->width &&
                 (uint64_t)o.y + e.height <= l->height
             ? l
             : NULL;
}
static VkResult buffer_image(struct sim_device *dev, VkBuffer buffer,
                             VkImage handle, uint32_t count,
                             const VkBufferImageCopy2 *regions, bool upload) {
  const struct sim_image *img = sim_image(handle);
  for (uint32_t i = 0; i < count; ++i) {
    const VkBufferImageCopy2 *r = &regions[i];
    const struct sim_level *l =
        region(img, r->imageSubresource, r->imageOffset, r->imageExtent);
    if (!l) return VK_ERROR_DEVICE_LOST;
    uint64_t base =
        l->offset + r->imageSubresource.baseArrayLayer * img->layer_stride;
    uint64_t width = (uint64_t)r->imageExtent.width * img->texel_size;
    uint64_t stride = (uint64_t)(r->bufferRowLength ? r->bufferRowLength
                                                    : r->imageExtent.width) *
                      img->texel_size;
    for (uint32_t row = 0; row < r->imageExtent.height; ++row) {
      uint8_t *p =
          buffer_ptr(dev, buffer, r->bufferOffset + row * stride, width);
      if (!p) return VK_ERROR_DEVICE_LOST;
      uint8_t *q = img->host + base + (r->imageOffset.y + row) * l->pitch +
                   (uint64_t)r->imageOffset.x * img->texel_size;
      if (upload)
        memcpy(q, p, width);
      else
        memcpy(p, q, width);
    }
  }
  return VK_SUCCESS;
}
VkResult sim_execute_copy(struct sim_device *dev,
                          const struct vk_cmd_queue_entry *cmd) {
  switch (cmd->type) {
    case VK_CMD_COPY_BUFFER2: {
      const VkCopyBufferInfo2 *c = cmd->u.copy_buffer2.copy_buffer_info;
      for (unsigned i = 0; i < c->regionCount; ++i) {
        const VkBufferCopy2 *r = &c->pRegions[i];
        uint8_t *src = buffer_ptr(dev, c->srcBuffer, r->srcOffset, r->size);
        uint8_t *dst = buffer_ptr(dev, c->dstBuffer, r->dstOffset, r->size);
        if (!src || !dst) return VK_ERROR_DEVICE_LOST;
        memmove(dst, src, r->size);
      }
      return VK_SUCCESS;
    }
    case VK_CMD_COPY_BUFFER_TO_IMAGE2: {
      const VkCopyBufferToImageInfo2 *c =
          cmd->u.copy_buffer_to_image2.copy_buffer_to_image_info;
      return buffer_image(dev, c->srcBuffer, c->dstImage, c->regionCount,
                          c->pRegions, true);
    }
    case VK_CMD_COPY_IMAGE_TO_BUFFER2: {
      const VkCopyImageToBufferInfo2 *c =
          cmd->u.copy_image_to_buffer2.copy_image_to_buffer_info;
      return buffer_image(dev, c->dstBuffer, c->srcImage, c->regionCount,
                          c->pRegions, false);
    }
    case VK_CMD_COPY_IMAGE2: {
      const VkCopyImageInfo2 *c = cmd->u.copy_image2.copy_image_info;
      struct sim_image *src = sim_image(c->srcImage),
                       *dst = sim_image(c->dstImage);
      for (unsigned i = 0; i < c->regionCount; i++) {
        const VkImageCopy2 *r = &c->pRegions[i];
        const struct sim_level *sl =
            region(src, r->srcSubresource, r->srcOffset, r->extent);
        const struct sim_level *dl =
            region(dst, r->dstSubresource, r->dstOffset, r->extent);
        if (!sl || !dl || src->texel_size != dst->texel_size)
          return VK_ERROR_DEVICE_LOST;
        for (unsigned y = 0; y < r->extent.height; ++y)
          memmove(dst->host + dl->offset +
                      r->dstSubresource.baseArrayLayer * dst->layer_stride +
                      (r->dstOffset.y + y) * dl->pitch +
                      (uint64_t)r->dstOffset.x * dst->texel_size,
                  src->host + sl->offset +
                      r->srcSubresource.baseArrayLayer * src->layer_stride +
                      (r->srcOffset.y + y) * sl->pitch +
                      (uint64_t)r->srcOffset.x * src->texel_size,
                  (uint64_t)r->extent.width * src->texel_size);
      }
      return VK_SUCCESS;
    }
    default:
      return VK_ERROR_FEATURE_NOT_PRESENT;
  }
}
void sim_resource_dispatch(struct vk_device_dispatch_table *d) {
  d->AllocateMemory = allocate;
  d->FreeMemory = release;
  d->MapMemory2 = map;
  d->UnmapMemory2 = unmap;
  d->FlushMappedMemoryRanges = coherent;
  d->InvalidateMappedMemoryRanges = coherent;
  d->CreateBuffer = nvk_CreateBuffer;
  d->DestroyBuffer = nvk_DestroyBuffer;
  d->GetDeviceBufferMemoryRequirements = nvk_GetDeviceBufferMemoryRequirements;
  d->BindBufferMemory2 = bind_buffers;
  d->CreateImage = create_image;
  d->DestroyImage = destroy_image;
  d->GetImageMemoryRequirements2 = image_req;
  d->BindImageMemory2 = bind_images;
  d->CreateImageView = create_view;
  d->DestroyImageView = destroy_view;
  d->CreateSampler = create_sampler;
  d->DestroySampler = destroy_sampler;
}
