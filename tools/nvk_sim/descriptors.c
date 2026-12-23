#include "nvk_descriptor_set_layout.h"
#include "sim.h"
#include "vk_descriptor_set_layout.h"
#include "vk_sampler.h"

struct sim_pool {
  struct vk_object_base base;
  struct list_head sets;
  uint32_t count, capacity;
};
struct sim_set {
  struct vk_object_base base;
  struct list_head link;
  struct nvk_descriptor_set_layout *layout;
  struct sim_pool *pool;
  unsigned offsets[32];
  struct vsim_resource records[];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(sim_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(sim_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static VkResult layout_create(VkDevice h,
                              const VkDescriptorSetLayoutCreateInfo *i,
                              const VkAllocationCallbacks *a,
                              VkDescriptorSetLayout *out) {
  // NVK calculates binding offsets and array sizes. For the RTcore wire format
  // an AS occupies an address slot in the descriptor layout.
  VkDescriptorSetLayoutCreateInfo info = *i;
  VkDescriptorSetLayoutBinding bindings[32];
  unsigned as_count = 0;
  const VkDescriptorSetLayoutBindingFlagsCreateInfo *flags =
      vk_find_struct_const(i->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
  if (i->bindingCount > ARRAY_SIZE(bindings) ||
      (flags && flags->bindingCount && flags->bindingCount != i->bindingCount))
    return VK_ERROR_FEATURE_NOT_PRESENT;
  for (unsigned n = 0; n < i->bindingCount; n++) {
    bindings[n] = i->pBindings[n];
    if (bindings[n].binding >= 32 || bindings[n].descriptorCount > 256 ||
        bindings[n].pImmutableSamplers)
      return VK_ERROR_FEATURE_NOT_PRESENT;
    switch (bindings[n].descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        if (bindings[n].descriptorCount != 1)
          return VK_ERROR_FEATURE_NOT_PRESENT;
        break;
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
        if (bindings[n].descriptorCount != 1 ||
            ++as_count > SIM_MAX_AS_DESCRIPTORS ||
            (flags && flags->bindingCount && flags->pBindingFlags[n]) ||
            (i->flags &
             VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))
          return VK_ERROR_FEATURE_NOT_PRESENT;
        bindings[n].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        break;
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        if (flags && flags->bindingCount && flags->pBindingFlags[n])
          return VK_ERROR_FEATURE_NOT_PRESENT;
        break;
      default:
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
  }
  info.pBindings = bindings;
  VkResult r = nvk_CreateDescriptorSetLayout(h, &info, a, out);
  if (r == VK_SUCCESS) {
    struct nvk_descriptor_set_layout *layout =
        nvk_descriptor_set_layout_from_handle(*out);
    for (unsigned n = 0; n < i->bindingCount; n++)
      layout->binding[bindings[n].binding].type =
          i->pBindings[n].descriptorType;
  }
  return r;
}
static VkResult pool_create(VkDevice h, const VkDescriptorPoolCreateInfo *i,
                            const VkAllocationCallbacks *a,
                            VkDescriptorPool *out) {
  struct vk_device *dev = &sim_device(h)->nvk.vk;
  struct sim_pool *p =
      vk_object_zalloc(dev, a, sizeof(*p), VK_OBJECT_TYPE_DESCRIPTOR_POOL);
  if (!p) return VK_ERROR_OUT_OF_HOST_MEMORY;
  list_inithead(&p->sets);
  p->capacity = i->maxSets;
  *out = sim_pool_to_handle(p);
  return VK_SUCCESS;
}
static void set_free(struct sim_set *s) {
  struct vk_device *dev = s->base.device;
  --s->pool->count;
  list_del(&s->link);
  vk_descriptor_set_layout_unref(dev, &s->layout->vk);
  vk_object_free(dev, NULL, s);
}
static VkResult pool_reset(VkDevice h, VkDescriptorPool handle,
                           VkDescriptorPoolResetFlags flags) {
  struct sim_pool *p = sim_pool_from_handle(handle);
  list_for_each_entry_safe(struct sim_set, s, &p->sets, link) set_free(s);
  return VK_SUCCESS;
}
static void pool_destroy(VkDevice h, VkDescriptorPool handle,
                         const VkAllocationCallbacks *a) {
  if (!handle) return;
  pool_reset(h, handle, 0);
  vk_object_free(&sim_device(h)->nvk.vk, a, sim_pool_from_handle(handle));
}
static VkResult sets_allocate(VkDevice h, const VkDescriptorSetAllocateInfo *i,
                              VkDescriptorSet *out) {
  struct sim_pool *p = sim_pool_from_handle(i->descriptorPool);
  if (i->descriptorSetCount > p->capacity - p->count)
    return VK_ERROR_OUT_OF_POOL_MEMORY;
  for (unsigned n = 0; n < i->descriptorSetCount; n++) {
    struct nvk_descriptor_set_layout *l =
        nvk_descriptor_set_layout_from_handle(i->pSetLayouts[n]);
    unsigned total = 0;
    for (unsigned b = 0; b < l->binding_count; b++)
      total += l->binding[b].array_size;
    struct sim_set *s =
        vk_object_zalloc(&sim_device(h)->nvk.vk, NULL,
                         sizeof(*s) + total * sizeof(s->records[0]),
                         VK_OBJECT_TYPE_DESCRIPTOR_SET);
    if (!s) {
      while (n) set_free(sim_set_from_handle(out[--n]));
      memset(out, 0, i->descriptorSetCount * sizeof(*out));
      return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    s->pool = p;
    s->layout = l;
    vk_descriptor_set_layout_ref(&l->vk);
    list_addtail(&s->link, &p->sets);
    ++p->count;
    for (unsigned b = 1; b < l->binding_count; b++)
      s->offsets[b] = s->offsets[b - 1] + l->binding[b - 1].array_size;
    out[n] = sim_set_to_handle(s);
  }
  return VK_SUCCESS;
}
static VkResult sets_free(VkDevice h, VkDescriptorPool pool, uint32_t count,
                          const VkDescriptorSet *sets) {
  for (unsigned i = 0; i < count; i++)
    if (sets[i]) set_free(sim_set_from_handle(sets[i]));
  return VK_SUCCESS;
}
static struct vsim_resource *entry(struct sim_set *s, unsigned binding,
                                   unsigned index) {
  if (binding >= s->layout->binding_count ||
      index >= s->layout->binding[binding].array_size)
    return NULL;
  return &s->records[s->offsets[binding] + index];
}
static void update(VkDevice h, uint32_t count,
                   const VkWriteDescriptorSet *writes, uint32_t copies,
                   const VkCopyDescriptorSet *copy) {
  for (unsigned i = 0; i < count; i++) {
    const VkWriteDescriptorSet *w = &writes[i];
    struct sim_set *s = sim_set_from_handle(w->dstSet);
    for (unsigned j = 0; j < w->descriptorCount; j++) {
      struct vsim_resource *r = entry(s, w->dstBinding, w->dstArrayElement + j);
      if (!r) abort();
      *r = (struct vsim_resource){0};
      switch (w->descriptorType) {
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
          const VkDescriptorBufferInfo *v = &w->pBufferInfo[j];
          struct vk_buffer *b = vk_buffer_from_handle(v->buffer);
          r->base = vk_buffer_address(b, v->offset);
          r->size = vk_buffer_range(b, v->offset, v->range);
          r->type = VSIM_BUFFER;
          // Only the bound snapshot consumes this remaining byte count.
          r->offset = b->size - v->offset - r->size;
          break;
        }
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
          struct vk_image_view *v =
              vk_image_view_from_handle(w->pImageInfo[j].imageView);
          struct sim_image *img = (struct sim_image *)v->image;
          if (w->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
              (v->view_type != VK_IMAGE_VIEW_TYPE_2D || v->level_count != 1)) {
            fprintf(stderr, "NVK_SIM_UNSUPPORTED requires_single_level_storage_2d\n");
            r->type = VSIM_UNBOUND;
            continue;
          }
          switch (v->format) {
            case VK_FORMAT_R32G32B32A32_SFLOAT:
              r->format = 0;
              break;
            case VK_FORMAT_R8G8B8A8_UNORM:
              r->format = 1;
              break;
            case VK_FORMAT_B8G8R8A8_UNORM:
              r->format = 2;
              break;
            default:
              abort();
          }
          r->base = img->address;
          r->size = img->size;
          const struct sim_level *l = &img->levels[v->base_mip_level];
          r->offset = v->base_array_layer * img->layer_stride + l->offset;
          r->row_stride = l->pitch;
          r->width = l->width;
          r->height = l->height;
          if (w->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
            const struct sim_sampler *object =
                (const struct sim_sampler *)vk_sampler_from_handle(
                    w->pImageInfo[j].sampler);
            const struct vk_sampler_state *sampler = &object->state;
            const VkComponentMapping map = v->swizzle;
            r->sampled = (struct vsim_sampled_info){
                .layer_stride = img->layer_stride, .layers = v->layer_count,
                .levels = v->level_count,
                .flags = (v->view_type == VK_IMAGE_VIEW_TYPE_CUBE ? VSIM_VIEW_CUBE :
                          v->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ? VSIM_VIEW_ARRAY : 0) |
                         (sampler->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR ?
                          VSIM_MIP_LINEAR : 0),
                .min_lod = sampler->min_lod, .max_lod = sampler->max_lod};
            r->format |= sampler->mag_filter << 8 | sampler->min_filter << 9 |
                         sampler->address_mode_u << 10 |
                         sampler->address_mode_v << 12 | map.r << 16 |
                         map.g << 19 | map.b << 22 | map.a << 25;
          }
          r->type = w->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                        ? VSIM_STORAGE
                        : VSIM_SAMPLED;
          break;
        }
        case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
          const VkWriteDescriptorSetAccelerationStructureKHR *a =
              vk_find_struct_const(
                  w->pNext, WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
          if (!a || j >= a->accelerationStructureCount) abort();
          r->as_host = sim_as_host(a->pAccelerationStructures[j]);
          r->type = VSIM_AS;
          break;
        }
        default:
          abort();
      }
    }
  }
  for (unsigned i = 0; i < copies; i++) {
    const VkCopyDescriptorSet *c = &copy[i];
    for (unsigned j = 0; j < c->descriptorCount; ++j) {
      struct vsim_resource *src = entry(sim_set_from_handle(c->srcSet),
                                        c->srcBinding, c->srcArrayElement + j);
      struct vsim_resource *dst = entry(sim_set_from_handle(c->dstSet),
                                        c->dstBinding, c->dstArrayElement + j);
      if (!src || !dst) abort();
      *dst = *src;
    }
  }
}
VkResult sim_bind_sets(struct sim_rt_state *state,
                       const struct vk_cmd_bind_descriptor_sets *info) {
  if (info->pipeline_bind_point != VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR ||
      info->first_set >= VSIM_SET_COUNT ||
      info->descriptor_set_count > VSIM_SET_COUNT - info->first_set)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  unsigned next = 0;
  for (unsigned i = 0; i < info->descriptor_set_count; ++i) {
    unsigned slot = info->first_set + i;
    VkDescriptorSet h = info->descriptor_sets[i];
    if (!h) return VK_ERROR_FEATURE_NOT_PRESENT;
    state->sets[slot].set = h;
    const struct sim_set *set = sim_set_from_handle(h);
    for (unsigned b = 0; b < set->layout->binding_count; ++b) {
      VkDescriptorType type = set->layout->binding[b].type;
      state->sets[slot].dynamic[b] = 0;
      if (type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
          type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
        continue;
      if (next >= info->dynamic_offset_count) return VK_ERROR_DEVICE_LOST;
      uint32_t offset = info->dynamic_offsets[next++];
      const struct vk_properties *props =
          &set->base.device->physical->properties;
      uint64_t alignment = type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                               ? props->minUniformBufferOffsetAlignment
                               : props->minStorageBufferOffsetAlignment;
      if ((alignment && offset % alignment) ||
          offset > set->records[set->offsets[b]].offset)
        return VK_ERROR_DEVICE_LOST;
      state->sets[slot].dynamic[b] = offset;
    }
  }
  if (next != info->dynamic_offset_count) return VK_ERROR_DEVICE_LOST;
  unsigned as_count = 0;
  for (unsigned i = 0; i < VSIM_SET_COUNT; ++i) {
    const struct sim_set *set = sim_set_from_handle(state->sets[i].set);
    if (!set) continue;
    for (unsigned b = 0; b < set->layout->binding_count; ++b) {
      if (set->layout->binding[b].type ==
              VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR &&
          ++as_count > SIM_MAX_AS_DESCRIPTORS)
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
  }
  return VK_SUCCESS;
}

static uint32_t resource_count(const void *data, uint32_t slot) {
  const struct sim_rt_state *state = data;
  if (slot == VSIM_RAYGEN_SLOT) return state->raygen_record.size != 0;
  if (slot >= VSIM_PUSH_BASE)
    return slot < VSIM_PUSH_BASE + VSIM_RT_STAGES &&
           state->pushed[slot - VSIM_PUSH_BASE];
  unsigned b = slot % VSIM_BINDINGS;
  const struct sim_set *s =
      sim_set_from_handle(state->sets[slot / VSIM_BINDINGS].set);
  return s && b < s->layout->binding_count ? s->layout->binding[b].array_size
                                           : 0;
}
static bool resource_read(const void *data, uint32_t slot, uint32_t i,
                          struct vsim_resource *r) {
  const struct sim_rt_state *state = data;
  if (i >= resource_count(data, slot)) return false;
  if (slot == VSIM_RAYGEN_SLOT) {
    *r = (struct vsim_resource){.type = VSIM_BUFFER,
                                .base = state->raygen_record.device,
                                .size = state->raygen_record.size};
    return true;
  }
  if (slot >= VSIM_PUSH_BASE) {
    *r = (struct vsim_resource){.type = VSIM_PUSH,
                                .size = VSIM_PUSH_SIZE,
                                .as_host = state->push[slot - VSIM_PUSH_BASE]};
    return true;
  }
  unsigned set = slot / VSIM_BINDINGS, b = slot % VSIM_BINDINGS;
  const struct sim_set *s = sim_set_from_handle(state->sets[set].set);
  *r = s->records[s->offsets[b] + i];
  if (r->type == VSIM_BUFFER) {
    r->base += state->sets[set].dynamic[b];
    r->offset = 0;
  }
  return true;
}
struct vsim_resources sim_resources(const struct sim_rt_state *state) {
  return (struct vsim_resources){state, resource_count, resource_read};
}
void sim_descriptor_dispatch(struct vk_device_dispatch_table *d) {
  d->CreateDescriptorSetLayout = layout_create;
  d->CreateDescriptorPool = pool_create;
  d->DestroyDescriptorPool = pool_destroy;
  d->ResetDescriptorPool = pool_reset;
  d->AllocateDescriptorSets = sets_allocate;
  d->FreeDescriptorSets = sets_free;
  d->UpdateDescriptorSets = update;
}
