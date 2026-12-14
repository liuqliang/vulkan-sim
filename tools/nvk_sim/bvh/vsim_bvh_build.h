#ifndef VSIM_BVH_BUILD_H
#define VSIM_BVH_BUILD_H
#include <vulkan/vulkan_core.h>
// Per-instance relocation data lives outside the device-visible image.
struct vsim_instance_ref {
   uint64_t offset, address, object_id;
};
struct vsim_bvh_report {
   uint64_t bytes;
   uint32_t ref_count, ref_capacity;
   struct vsim_instance_ref *refs;
};
struct vsim_bvh_target {
   struct vsim_bvh_report *report;
   void *key, *host, *context;
   void *(*map_address)(void *context, uint64_t address);
   void *(*map_as)(void *context, uint64_t reference);
};
void vsim_bvh_sizes(const VkAccelerationStructureBuildGeometryInfoKHR *info,
                    const uint32_t *counts, VkAccelerationStructureBuildSizesInfoKHR *out);
VkResult vsim_bvh_build(const struct vsim_bvh_target *target,
                        const VkAccelerationStructureBuildGeometryInfoKHR *info,
                        const VkAccelerationStructureBuildRangeInfoKHR *ranges);
void gpgpusim_beginTLASInstanceReferences(void *);
void gpgpusim_publishTLASInstanceReference(void *, void *, const void *);
void gpgpusim_endTLASInstanceReferences(void *);
void gpgpusim_publishBLASRootDescriptor(void *, uint64_t, uint32_t);
void gpgpusim_publishTLASRootDescriptor(void *, uint64_t, uint32_t);
void gpgpusim_addTreelets(VkAccelerationStructureKHR);
void gpgpusim_pass_child_addr(void *);
void gpgpusim_setGeometries(const VkAccelerationStructureGeometryKHR *, uint32_t);
#endif
