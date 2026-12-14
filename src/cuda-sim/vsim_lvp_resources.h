// Adapter for the historical Lavapipe object layout. Include after
// lvp_private.h.
#ifndef VSIM_LVP_RESOURCES_H
#define VSIM_LVP_RESOURCES_H
#include "vsim_driver.h"
static uint32_t vsim_lvp_count(const void *data, uint32_t binding) {
  const struct lvp_descriptor_set *set =
      (const struct lvp_descriptor_set *)data;
  if (!set || binding >= set->layout->binding_count)
    return 0;
  return set->layout->binding[binding].valid
             ? set->layout->binding[binding].array_size
             : 0;
}
static bool vsim_lvp_read(const void *data, uint32_t binding, uint32_t index,
                          struct vsim_resource *r) {
  const struct lvp_descriptor_set *set =
      (const struct lvp_descriptor_set *)data;
  const struct lvp_descriptor *d =
      &set->descriptors[set->layout->binding[binding].descriptor_index + index];
  switch (d->type) {
  case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
  case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
    bool storage = d->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (!storage && !d->info.sampler_view)
      return true;
    const struct lvp_image *image =
        storage ? (const struct lvp_image *)d->info.image_view.image
                : d->info.sampler_view->image;
    if (!image)
      return true;
    unsigned level = storage ? d->info.image_view.u.tex.level : 0;
    unsigned layer = storage ? d->info.image_view.u.tex.first_layer : 0;
    unsigned format =
        storage ? d->info.image_view.format : d->info.sampler_view->format;
    if (!image->bo || !image->pmem_gpgpusim || image->vk.samples != 1 ||
        image->vk.image_type != VK_IMAGE_TYPE_2D ||
        (storage && layer != d->info.image_view.u.tex.last_layer))
      return false;
    switch (format) {
    case PIPE_FORMAT_R32G32B32A32_FLOAT:
      r->format = 0;
      break;
    case PIPE_FORMAT_R8G8B8A8_UNORM:
      r->format = 1;
      break;
    case PIPE_FORMAT_B8G8R8A8_UNORM:
      r->format = 2;
      break;
    default:
      return false;
    }
    r->type = storage ? VSIM_STORAGE : VSIM_SAMPLED;
    r->base = (uintptr_t)image->pmem_gpgpusim;
    r->size = image->size;
    r->width = MAX2(1u, image->vk.extent.width >> level);
    r->height = MAX2(1u, image->vk.extent.height >> level);
    struct pipe_screen *screen = image->bo->screen;
    return screen->resource_get_param(screen, NULL, image->bo, 0, layer, level,
                                      PIPE_RESOURCE_PARAM_STRIDE, 0,
                                      &r->row_stride) &&
           screen->resource_get_param(screen, NULL, image->bo, 0, layer, level,
                                      PIPE_RESOURCE_PARAM_OFFSET, 0,
                                      &r->offset);
  }
  case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    r->base = (uintptr_t)d->info.ubo.pmem + d->info.ubo.buffer_offset;
    r->size = d->info.ubo.buffer_size;
    r->type = VSIM_BUFFER;
    return true;
  case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    r->base = (uintptr_t)d->info.ssbo.pmem + d->info.ssbo.buffer_offset;
    r->size = d->info.ssbo.buffer_size;
    r->type = VSIM_BUFFER;
    return true;
  case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
    r->as_host =
        (void *)((uintptr_t)d->info.ubo.pmem + d->info.ubo.buffer_offset);
    r->type = VSIM_AS;
    return true;
  default:
    return (unsigned)d->type == 0;
  }
}
static inline struct vsim_resources
vsim_lvp_resources(const struct lvp_descriptor_set *set) {
  if (!set || set->layout->binding_count > 32)
    abort();
  struct vsim_resources resources = {set, vsim_lvp_count, vsim_lvp_read};
  return resources;
}
#endif
