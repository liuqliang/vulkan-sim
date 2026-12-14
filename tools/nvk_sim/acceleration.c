#include "sim.h"
#include "vsim_bvh_build.h"
#include "vk_query_pool.h"
#include "vk_util.h"
#include <string.h>

extern void gpgpusim_allocTLAS(void *, void *, uint64_t, void *);
extern void gpgpusim_allocBLAS(void *, void *, uint64_t, void *);
extern void gpgpusim_releaseTLAS(void *, void *, void *);
extern void gpgpusim_releaseBLAS(void *, void *, void *);
struct geometry_shape {
  VkGeometryTypeKHR type;
  VkGeometryFlagsKHR flags;
  uint32_t count, max_vertex;
  VkFormat format;
  VkIndexType indices;
  bool transform;
  size_t topology_size;
  uint8_t *topology;
};
struct image_info {
  VkBuildAccelerationStructureFlagsKHR flags;
  uint32_t geometry_count;
  struct geometry_shape *shapes;
  struct vsim_bvh_report packed;
};

static void finish_image(struct image_info *info) {
  for (uint32_t i = 0; i < info->geometry_count; ++i)
    free(info->shapes[i].topology);
  free(info->shapes);
  free(info->packed.refs);
  *info = (struct image_info){0};
}

struct sim_as {
  struct vk_object_base base;
  struct list_head link;
  uint64_t identity;
  struct image_info info;
  VkAccelerationStructureTypeKHR type;
  uint64_t address, size;
  void *host;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(sim_as, base, VkAccelerationStructureKHR,
                               VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR)
void *sim_as_host(VkAccelerationStructureKHR h) {
  return sim_as_from_handle(h)->host;
}

static void sizes(VkDevice h, VkAccelerationStructureBuildTypeKHR type,
                  const VkAccelerationStructureBuildGeometryInfoKHR *i,
                  const uint32_t *counts,
                  VkAccelerationStructureBuildSizesInfoKHR *out) {
  vsim_bvh_sizes(i, counts, out);
}
static VkResult as_create(VkDevice h,
                          const VkAccelerationStructureCreateInfoKHR *i,
                          const VkAllocationCallbacks *a,
                          VkAccelerationStructureKHR *out) {
  struct sim_device *dev = sim_device(h);
  struct vk_buffer *b = vk_buffer_from_handle(i->buffer);
  if (i->offset > b->size || i->size > b->size - i->offset)
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  uint64_t address = vk_buffer_address(b, i->offset);
  void *host = sim_map(dev, address, i->size);
  if (!host)
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  struct sim_as *as = vk_object_zalloc(
      &dev->nvk.vk, a, sizeof(*as), VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
  if (!as)
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  as->host = host;
  as->address = address;
  as->size = i->size;
  as->type = i->type;
  if (as->type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
      as->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) {
    vk_object_free(&dev->nvk.vk, a, as);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  pthread_mutex_lock(&sim_runtime_lock);
  as->identity = ++dev->next_as_id;
  list_addtail(&as->link, &dev->as_objects);
  if (as->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
    gpgpusim_allocTLAS(as, host, i->size, (void *)(uintptr_t)address);
  else
    gpgpusim_allocBLAS(as, host, i->size, (void *)(uintptr_t)address);
  pthread_mutex_unlock(&sim_runtime_lock);
  *out = sim_as_to_handle(as);
  return VK_SUCCESS;
}
static void as_destroy(VkDevice h, VkAccelerationStructureKHR handle,
                       const VkAllocationCallbacks *a) {
  if (!handle)
    return;
  struct sim_as *as = sim_as_from_handle(handle);
  pthread_mutex_lock(&sim_runtime_lock);
  if (as->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
    gpgpusim_releaseTLAS(as, as->host, (void *)(uintptr_t)as->address);
  else
    gpgpusim_releaseBLAS(as, as->host, (void *)(uintptr_t)as->address);
  list_del(&as->link);
  pthread_mutex_unlock(&sim_runtime_lock);
  finish_image(&as->info);
  vk_object_free(&sim_device(h)->nvk.vk, a, as);
}
static uint64_t
as_address(VkDevice h, const VkAccelerationStructureDeviceAddressInfoKHR *i) {
  return sim_as_from_handle(i->accelerationStructure)->address;
}
static void *map_bda(void *dev, uint64_t address) {
  return address ? sim_map(dev, address, 1) : NULL;
}
// Check the entire read span against the allocation containing the original
// BDA. Mapping only base + offset could silently select an adjacent buffer.
unsigned sim_vertex_width(VkFormat format) {
  switch (format) {
  case VK_FORMAT_R32G32B32_SFLOAT:
    return 12;
  case VK_FORMAT_R32G32_SFLOAT:
  case VK_FORMAT_R16G16B16A16_SFLOAT:
  case VK_FORMAT_R16G16B16A16_SNORM:
    return 8;
  case VK_FORMAT_R16G16_SFLOAT:
  case VK_FORMAT_R16G16_SNORM:
    return 4;
  default:
    return 0;
  }
}

static bool
triangle_input(struct sim_device *dev,
               const VkAccelerationStructureGeometryTrianglesDataKHR *t,
               const VkAccelerationStructureBuildRangeInfoKHR *range) {
  if (!range->primitiveCount)
    return true;
  const unsigned width = sim_vertex_width(t->vertexFormat);
  if (!width) return false;
  if (t->transformData.deviceAddress &&
      !sim_map(dev, t->transformData.deviceAddress,
               (uint64_t)range->transformOffset + sizeof(VkTransformMatrixKHR)))
    return false;

  const uint64_t count = 3ull * range->primitiveCount;
  if (count > UINT32_MAX)
    return false;
  uint64_t last = count - 1, offset = range->primitiveOffset;
  if (t->indexType != VK_INDEX_TYPE_NONE_KHR) {
    const unsigned bytes = t->indexType == VK_INDEX_TYPE_UINT32      ? 4
                           : t->indexType == VK_INDEX_TYPE_UINT16    ? 2
                           : t->indexType == VK_INDEX_TYPE_UINT8_EXT ? 1
                                                                     : 0;
    if (!bytes || offset % bytes)
      return false;
    const uint8_t *indices =
        sim_map(dev, t->indexData.deviceAddress, offset + bytes * count);
    if (!indices)
      return false;
    last = 0;
    for (uint64_t i = 0; i < count; i++) {
      uint32_t index = 0;
      memcpy(&index, indices + offset + i * bytes, bytes);
      if (index > last)
        last = index;
    }
    offset = 0;
  }
  last += range->firstVertex;
  if (last > t->maxVertex ||
      (last && t->vertexStride > (UINT64_MAX - offset - width) / last))
    return false;
  return sim_map(dev, t->vertexData.deviceAddress,
                 offset + last * t->vertexStride + width) != NULL;
}

// Commands execute synchronously under the runtime lock. Never retain Vulkan
// build pointers or depend on the source buffers for a later AS copy.
static struct sim_as *find_blas(struct sim_device *dev, uint64_t address) {
  list_for_each_entry(struct sim_as, as, &dev->as_objects, link) {
    if (as->address == address &&
        as->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
        as->info.packed.bytes)
      return as;
  }
  return NULL;
}

static bool compatible(const struct geometry_shape *a,
                       const struct geometry_shape *b) {
  return a->type == b->type && a->flags == b->flags && a->count == b->count &&
         a->max_vertex == b->max_vertex && a->format == b->format &&
         a->indices == b->indices && a->transform == b->transform &&
         a->topology_size == b->topology_size &&
         (!a->topology_size ||
          !memcmp(a->topology, b->topology, a->topology_size));
}

static VkResult
describe_geometry(struct sim_device *dev,
                  const VkAccelerationStructureGeometryKHR *geo,
                  const VkAccelerationStructureBuildRangeInfoKHR *range,
                  struct geometry_shape *shape, bool updatable) {
  shape->type = geo->geometryType;
  shape->flags = geo->flags;
  shape->count = range->primitiveCount;
  const uint64_t count = range->primitiveCount, offset = range->primitiveOffset;
  switch (geo->geometryType) {
  case VK_GEOMETRY_TYPE_TRIANGLES_KHR: {
    const VkAccelerationStructureGeometryTrianglesDataKHR *t =
        &geo->geometry.triangles;
    if (!triangle_input(dev, t, range)) {
      fprintf(stderr, "NVK_SIM_INVALID_TRIANGLE_INPUT first=%u max=%u\n",
              range->firstVertex, t->maxVertex);
      return VK_ERROR_DEVICE_LOST;
    }
    shape->max_vertex = t->maxVertex;
    shape->format = t->vertexFormat;
    shape->indices = t->indexType;
    shape->transform = t->transformData.deviceAddress != 0;
    if (updatable && count && t->indexType != VK_INDEX_TYPE_NONE_KHR) {
      const unsigned width = t->indexType == VK_INDEX_TYPE_UINT32   ? 4
                             : t->indexType == VK_INDEX_TYPE_UINT16 ? 2
                                                                    : 1;
      shape->topology_size = 3 * count * width;
      shape->topology = malloc(shape->topology_size);
      if (!shape->topology)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
      const uint8_t *indices = sim_map(dev, t->indexData.deviceAddress,
                                       offset + shape->topology_size);
      memcpy(shape->topology, indices + offset, shape->topology_size);
    }
    break;
  }
  case VK_GEOMETRY_TYPE_AABBS_KHR: {
    const VkAccelerationStructureGeometryAabbsDataKHR *a = &geo->geometry.aabbs;
    if (count &&
        (a->stride > UINT32_MAX || a->stride < sizeof(VkAabbPositionsKHR) ||
         !sim_map(dev, a->data.deviceAddress,
                  offset + (count - 1) * a->stride +
                      sizeof(VkAabbPositionsKHR))))
      return VK_ERROR_DEVICE_LOST;
    break;
  }
  case VK_GEOMETRY_TYPE_INSTANCES_KHR: {
    const VkAccelerationStructureGeometryInstancesDataKHR *i =
        &geo->geometry.instances;
    const uint64_t width =
        i->arrayOfPointers ? 8 : sizeof(VkAccelerationStructureInstanceKHR);
    const uint8_t *data =
        sim_map(dev, i->data.deviceAddress, offset + count * width);
    if (!data && count)
      return VK_ERROR_DEVICE_LOST;
    if (updatable && count) {
      shape->topology_size = count;
      shape->topology = malloc(count);
      if (!shape->topology)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    for (uint32_t j = 0; j < count; ++j) {
      const void *instance = data + offset + j * width;
      if (i->arrayOfPointers) {
        uint64_t pointer;
        memcpy(&pointer, instance, sizeof(pointer));
        instance =
            sim_map(dev, pointer, sizeof(VkAccelerationStructureInstanceKHR));
        if (!instance)
          return VK_ERROR_DEVICE_LOST;
      }
      VkAccelerationStructureInstanceKHR item;
      memcpy(&item, instance, sizeof(item));
      uint64_t ref = item.accelerationStructureReference;
      if (ref && !find_blas(dev, ref))
        return VK_ERROR_DEVICE_LOST;
      if (updatable)
        shape->topology[j] = ref != 0;
    }
    break;
  }
  default:
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  return VK_SUCCESS;
}

static VkResult
prepare_build(struct sim_device *dev,
              const VkAccelerationStructureBuildGeometryInfoKHR *g,
              const VkAccelerationStructureBuildRangeInfoKHR *ranges,
              struct image_info *image) {
  struct sim_as *dst = sim_as_from_handle(g->dstAccelerationStructure);
  const bool update =
      g->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
  const bool updatable =
      g->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
  if (!dst || dst->type != g->type || !g->geometryCount ||
      (!update && g->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR))
    return VK_ERROR_FEATURE_NOT_PRESENT;
  struct sim_as *src =
      update ? sim_as_from_handle(g->srcAccelerationStructure) : NULL;
  if (update && (!src || src->type != dst->type || !src->info.packed.bytes ||
                 !updatable || src->info.flags != g->flags ||
                 src->info.geometry_count != g->geometryCount))
    return VK_ERROR_FEATURE_NOT_PRESENT;
  image->flags = g->flags;
  image->shapes = calloc(g->geometryCount, sizeof(*image->shapes));
  if (!image->shapes)
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  image->geometry_count = g->geometryCount;
  uint32_t *counts = calloc(g->geometryCount, sizeof(*counts));
  if (!counts)
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  uint64_t total = 0;
  VkResult result = VK_SUCCESS;
  for (unsigned j = 0; j < g->geometryCount; ++j) {
    const VkAccelerationStructureGeometryKHR *geo =
        g->pGeometries ? &g->pGeometries[j] : g->ppGeometries[j];
    counts[j] = ranges[j].primitiveCount;
    total += counts[j];
    if (total > UINT32_MAX ||
        (geo->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) !=
            (dst->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)) {
      result = VK_ERROR_FEATURE_NOT_PRESENT;
      break;
    }
    result =
        describe_geometry(dev, geo, &ranges[j], &image->shapes[j], updatable);
    if (result != VK_SUCCESS)
      break;
    if (update && !compatible(&src->info.shapes[j], &image->shapes[j])) {
      result = VK_ERROR_FEATURE_NOT_PRESENT;
      break;
    }
  }
  VkAccelerationStructureBuildSizesInfoKHR needed = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  if (result == VK_SUCCESS)
    vsim_bvh_sizes(g, counts, &needed);
  free(counts);
  if (result != VK_SUCCESS)
    return result;
  if (dst->size < needed.accelerationStructureSize ||
      !sim_map(dev, g->scratchData.deviceAddress,
               update ? needed.updateScratchSize : needed.buildScratchSize))
    return VK_ERROR_DEVICE_LOST;
  if (total && dst->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
    image->packed.refs = calloc(total, sizeof(*image->packed.refs));
    if (!image->packed.refs)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
    image->packed.ref_capacity = total;
  }
  return VK_SUCCESS;
}

static VkResult
build(struct sim_device *dev,
      const struct vk_cmd_build_acceleration_structures_khr *c) {
  struct image_info *images = calloc(c->info_count, sizeof(*images));
  if (!images)
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  VkResult r = VK_SUCCESS;
  for (unsigned i = 0; i < c->info_count; i++) {
    r = prepare_build(dev, &c->infos[i], c->pp_build_range_infos[i],
                      &images[i]);
    if (r != VK_SUCCESS)
      goto done;
  }
  // UPDATE regenerates the packed BVH from the new inputs, after validating
  // topology against the source. No refit or build timing is inferred.
  for (unsigned i = 0; i < c->info_count; i++) {
    const VkAccelerationStructureBuildGeometryInfoKHR *g = &c->infos[i];
    struct sim_as *dst = sim_as_from_handle(g->dstAccelerationStructure);
    struct vsim_bvh_target target = {&images[i].packed, dst,    dst->host, dev,
                                     map_bda,           map_bda};
    r = vsim_bvh_build(&target, g, c->pp_build_range_infos[i]);
    if (r != VK_SUCCESS)
      goto done;
    for (unsigned j = 0; j < images[i].packed.ref_count; j++) {
      struct vsim_instance_ref *ref = &images[i].packed.refs[j];
      ref->object_id = find_blas(dev, ref->address)->identity;
    }
    finish_image(&dst->info);
    dst->info = images[i];
    images[i] = (struct image_info){0};
    fprintf(stderr,
            "NVK_SIM_AS mode=%s id=%llu packed=%llu allocated=%llu refs=%u\n",
            g->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                ? "update"
                : "build",
            (unsigned long long)dst->identity,
            (unsigned long long)dst->info.packed.bytes,
            (unsigned long long)dst->size, dst->info.packed.ref_count);
  }
done:
  for (unsigned i = 0; i < c->info_count; i++)
    finish_image(&images[i]);
  free(images);
  return r;
}

static VkResult copy_image(struct sim_device *dev,
                           const VkCopyAccelerationStructureInfoKHR *i) {
  struct sim_as *src = sim_as_from_handle(i->src),
                *dst = sim_as_from_handle(i->dst);
  bool compact = i->mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
  if (!src || !dst || src == dst || src->type != dst->type ||
      !src->info.packed.bytes ||
      (!compact && i->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR) ||
      (compact && !(src->info.flags &
                    VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)))
    return VK_ERROR_FEATURE_NOT_PRESENT;
  const struct image_info *in = &src->info;
  uint64_t bytes = in->packed.bytes;
  if (dst->size < bytes || (dst->address < src->address + src->size &&
                            src->address < dst->address + dst->size))
    return VK_ERROR_DEVICE_LOST;
  for (unsigned n = 0; n < in->packed.ref_count; ++n) {
    const struct vsim_instance_ref *ref = &in->packed.refs[n];
    struct sim_as *blas = find_blas(dev, ref->address);
    if (!blas || blas->identity != ref->object_id || bytes < 128 ||
        ref->offset > bytes - 128)
      return VK_ERROR_DEVICE_LOST;
  }
  struct image_info out = {.flags = in->flags};
  out.shapes = calloc(in->geometry_count, sizeof(*out.shapes));
  if (!out.shapes)
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  out.geometry_count = in->geometry_count;
  for (unsigned j = 0; j < out.geometry_count; ++j) {
    struct geometry_shape *shape = &out.shapes[j];
    *shape = in->shapes[j];
    if (shape->topology_size) {
      shape->topology = malloc(shape->topology_size);
      if (!shape->topology)
        goto oom;
      memcpy(shape->topology, in->shapes[j].topology, shape->topology_size);
    }
  }
  out.packed.bytes = bytes;
  out.packed.ref_capacity = out.packed.ref_count = in->packed.ref_count;
  if (out.packed.ref_count) {
    const size_t size = out.packed.ref_count * sizeof(*out.packed.refs);
    out.packed.refs = malloc(size);
    if (!out.packed.refs)
      goto oom;
    memcpy(out.packed.refs, in->packed.refs, size);
  }
  memcpy(dst->host, src->host, bytes);
  uint64_t root;
  memcpy(&root, dst->host, sizeof(root));
  if (dst->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
    gpgpusim_beginTLASInstanceReferences(dst);
    for (unsigned n = 0; n < out.packed.ref_count; ++n) {
      const struct vsim_instance_ref *ref = &out.packed.refs[n];
      struct sim_as *blas = find_blas(dev, ref->address);
      uint8_t *leaf = (uint8_t *)dst->host + ref->offset;
      // BVHAddress (DW16..17) is relative to the instance leaf, not the AS.
      uint64_t relative = (uintptr_t)blas->host - (uintptr_t)leaf;
      memcpy(leaf + 64, &relative, sizeof(relative));
      gpgpusim_publishTLASInstanceReference(dst, leaf, blas->host);
    }
    gpgpusim_endTLASInstanceReferences(dst);
    gpgpusim_publishTLASRootDescriptor(dst, root, 0);
    gpgpusim_addTreelets(dst->host);
  } else {
    gpgpusim_publishBLASRootDescriptor(dst, root, 0);
  }
  finish_image(&dst->info);
  dst->info = out;
  fprintf(stderr,
          "NVK_SIM_AS mode=%s src=%llu id=%llu packed=%llu allocated=%llu "
          "refs=%u\n",
          compact ? "compact" : "clone", (unsigned long long)src->identity,
          (unsigned long long)dst->identity, (unsigned long long)bytes,
          (unsigned long long)dst->size, out.packed.ref_count);
  return VK_SUCCESS;
oom:
  finish_image(&out);
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

struct sim_query_pool {
  struct vk_query_pool vk;
  pthread_mutex_t mutex;
  pthread_cond_t ready;
  uint64_t values[]; // zero means unavailable. Packed AS headers are non-empty.
};
VK_DEFINE_NONDISP_HANDLE_CASTS(sim_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

static VkResult pool_create(VkDevice h, const VkQueryPoolCreateInfo *ci,
                            const VkAllocationCallbacks *a, VkQueryPool *out) {
  if (!ci->queryCount ||
      ci->queryType != VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  struct sim_query_pool *pool =
      vk_query_pool_create(&sim_device(h)->nvk.vk, ci, a,
                           sizeof(*pool) + ci->queryCount * sizeof(uint64_t));
  if (!pool)
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  pthread_mutex_init(&pool->mutex, NULL);
  pthread_cond_init(&pool->ready, NULL);
  memset(pool->values, 0, ci->queryCount * sizeof(uint64_t));
  *out = sim_query_pool_to_handle(pool);
  return VK_SUCCESS;
}
static void pool_destroy(VkDevice h, VkQueryPool handle,
                         const VkAllocationCallbacks *a) {
  if (!handle)
    return;
  struct sim_query_pool *pool = sim_query_pool_from_handle(handle);
  pthread_cond_destroy(&pool->ready);
  pthread_mutex_destroy(&pool->mutex);
  vk_query_pool_destroy(&sim_device(h)->nvk.vk, a, &pool->vk);
}
static bool range_ok(struct sim_query_pool *pool, uint32_t first,
                     uint32_t count) {
  return pool && first <= pool->vk.query_count &&
         count <= pool->vk.query_count - first;
}
static void pool_reset(VkDevice h, VkQueryPool handle, uint32_t first,
                       uint32_t count) {
  struct sim_query_pool *pool = sim_query_pool_from_handle(handle);
  if (!range_ok(pool, first, count))
    return;
  pthread_mutex_lock(&pool->mutex);
  memset(&pool->values[first], 0, count * sizeof(uint64_t));
  pthread_mutex_unlock(&pool->mutex);
}
static VkResult results(VkDevice h, VkQueryPool handle, uint32_t first,
                        uint32_t count, size_t size, void *data,
                        VkDeviceSize stride, VkQueryResultFlags flags) {
  struct sim_query_pool *pool = sim_query_pool_from_handle(handle);
  size_t width = flags & VK_QUERY_RESULT_64_BIT ? 8 : 4;
  bool availability = flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
  size_t row = width * (1 + availability);
  if (!range_ok(pool, first, count) || !data || !count || size < row ||
      (count > 1 && (stride < row || stride > (size - row) / (count - 1))))
    return VK_ERROR_DEVICE_LOST;
  VkResult result = VK_SUCCESS;
  pthread_mutex_lock(&pool->mutex);
  for (uint32_t j = 0; j < count; ++j) {
    while ((flags & VK_QUERY_RESULT_WAIT_BIT) && !pool->values[first + j])
      pthread_cond_wait(&pool->ready, &pool->mutex);
    uint64_t value = pool->values[first + j], available = value != 0;
    uint8_t *out = (uint8_t *)data + j * stride;
    if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
      memcpy(out, &value, width);
    else
      result = VK_NOT_READY;
    if (availability)
      memcpy(out + width, &available, width);
  }
  pthread_mutex_unlock(&pool->mutex);
  return result;
}
static VkResult write_sizes(
    const struct vk_cmd_write_acceleration_structures_properties_khr *c) {
  struct sim_query_pool *pool = sim_query_pool_from_handle(c->query_pool);
  if (!range_ok(pool, c->first_query, c->acceleration_structure_count) ||
      pool->vk.query_type != c->query_type)
    return VK_ERROR_FEATURE_NOT_PRESENT;
  for (unsigned j = 0; j < c->acceleration_structure_count; ++j) {
    struct sim_as *as = sim_as_from_handle(c->acceleration_structures[j]);
    if (!as || !as->info.packed.bytes ||
        !(as->info.flags &
          VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR))
      return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  pthread_mutex_lock(&pool->mutex);
  for (unsigned j = 0; j < c->acceleration_structure_count; ++j)
    pool->values[c->first_query + j] =
        sim_as_from_handle(c->acceleration_structures[j])->info.packed.bytes;
  pthread_cond_broadcast(&pool->ready);
  pthread_mutex_unlock(&pool->mutex);
  return VK_SUCCESS;
}
VkResult sim_execute_as(struct sim_device *dev,
                        const struct vk_cmd_queue_entry *cmd) {
  switch (cmd->type) {
  case VK_CMD_RESET_QUERY_POOL: {
    const struct vk_cmd_reset_query_pool *c = &cmd->u.reset_query_pool;
    if (!range_ok(sim_query_pool_from_handle(c->query_pool), c->first_query,
                  c->query_count))
      return VK_ERROR_DEVICE_LOST;
    pool_reset(VK_NULL_HANDLE, c->query_pool, c->first_query, c->query_count);
    return VK_SUCCESS;
  }
  case VK_CMD_COPY_QUERY_POOL_RESULTS: {
    const struct vk_cmd_copy_query_pool_results *c =
        &cmd->u.copy_query_pool_results;
    struct vk_buffer *b = vk_buffer_from_handle(c->dst_buffer);
    if (c->dst_offset >= b->size)
      return VK_ERROR_DEVICE_LOST;
    size_t size = b->size - c->dst_offset;
    void *dst = sim_map(dev, vk_buffer_address(b, c->dst_offset), size);
    // Single synchronous queue: a WAIT cannot be satisfied by a later command.
    VkResult r =
        results(VK_NULL_HANDLE, c->query_pool, c->first_query, c->query_count,
                size, dst, c->stride, c->flags & ~VK_QUERY_RESULT_WAIT_BIT);
    if (r == VK_NOT_READY)
      return (c->flags & VK_QUERY_RESULT_WAIT_BIT) ? VK_ERROR_DEVICE_LOST
                                                   : VK_SUCCESS;
    return r;
  }
  default:
    break;
  }
  pthread_mutex_lock(&sim_runtime_lock);
  VkResult result;
  switch (cmd->type) {
  case VK_CMD_COPY_ACCELERATION_STRUCTURE_KHR:
    result = copy_image(dev, cmd->u.copy_acceleration_structure_khr.info);
    break;
  case VK_CMD_WRITE_ACCELERATION_STRUCTURES_PROPERTIES_KHR:
    result = write_sizes(&cmd->u.write_acceleration_structures_properties_khr);
    break;
  case VK_CMD_BUILD_ACCELERATION_STRUCTURES_KHR:
    result = build(dev, &cmd->u.build_acceleration_structures_khr);
    break;
  default:
    result = VK_ERROR_FEATURE_NOT_PRESENT;
  }
  pthread_mutex_unlock(&sim_runtime_lock);
  return result;
}

void sim_as_dispatch(struct vk_device_dispatch_table *d) {
  d->CreateQueryPool = pool_create;
  d->DestroyQueryPool = pool_destroy;
  d->GetQueryPoolResults = results;
  d->ResetQueryPool = pool_reset;
  d->GetAccelerationStructureBuildSizesKHR = sizes;
  d->CreateAccelerationStructureKHR = as_create;
  d->DestroyAccelerationStructureKHR = as_destroy;
  d->GetAccelerationStructureDeviceAddressKHR = as_address;
}
