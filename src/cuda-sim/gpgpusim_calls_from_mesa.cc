// Copyright (c) 2022, Mohammadreza Saed, Yuan Hsi Chou, Lufei Liu, Tor M. Aamodt,
// The University of British Columbia
// All rights reserved.

// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:

// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.

// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#ifndef GPGPUSIM_CALLS_FROM_MESA_CC
#define GPGPUSIM_CALLS_FROM_MESA_CC

#include "vulkan_ray_tracing.h"
// #include "vulkan/anv_private.h"

extern "C" bool gpgpusim_wait_pending_mixed_workload()
{
    return VulkanRayTracing::waitPendingMixedWorkload();
}

extern "C" void gpgpusim_setGeometries(VkAccelerationStructureGeometryKHR* pGeometries, uint32_t geometryCount)
{
    VulkanRayTracing::setGeometries(pGeometries, geometryCount);
}

extern "C" void gpgpusim_addTreelets(VkAccelerationStructureKHR accelerationStructure)
{
    VulkanRayTracing::setAccelerationStructure(accelerationStructure);
}

extern "C" void gpgpusim_testTraversal(struct anv_bvh_node* root)
{
    //VulkanRayTracing::
}

extern "C" uint32_t gpgpusim_registerShader(char * shaderPath, uint32_t shader_type)
{
    return VulkanRayTracing::registerShaders(shaderPath, gl_shader_stage(shader_type));
}

extern "C" void gpgpusim_vkCmdTraceRaysKHR(
                      void *raygen_sbt,
                      void *miss_sbt,
                      void *hit_sbt,
                      void *callable_sbt,
                      void *raygen_sbt_device_addr,
                      void *miss_sbt_device_addr,
                      void *hit_sbt_device_addr,
                      void *callable_sbt_device_addr,
                      uint64_t raygen_sbt_stride,
                      uint64_t raygen_sbt_size,
                      uint64_t miss_sbt_stride,
                      uint64_t miss_sbt_size,
                      uint64_t hit_sbt_stride,
                      uint64_t hit_sbt_size,
                      uint64_t callable_sbt_stride,
                      uint64_t callable_sbt_size,
                      uint32_t continuation_descriptor_version,
                      uint32_t continuation_trace_depth,
                      uint32_t continuation_callable_depth,
                      uint32_t continuation_report_depth,
                      uint32_t continuation_trace_frame_bytes,
                      uint32_t continuation_callable_frame_bytes,
                      uint32_t continuation_report_frame_bytes,
                      uint32_t continuation_stack_bytes_per_lane,
                      uint32_t continuation_ccs_depth_class,
                      bool is_indirect,
                      uint32_t launch_width,
                      uint32_t launch_height,
                      uint32_t launch_depth,
                      uint64_t launch_size_addr)
{
    VulkanRayTracing::invoke_gpgpusim();
    VulkanRayTracing::vkCmdTraceRaysKHR(
            raygen_sbt, miss_sbt, hit_sbt, callable_sbt,
            raygen_sbt_device_addr, miss_sbt_device_addr,
            hit_sbt_device_addr, callable_sbt_device_addr,
            raygen_sbt_stride, raygen_sbt_size,
            miss_sbt_stride, miss_sbt_size,
            hit_sbt_stride, hit_sbt_size,
            callable_sbt_stride, callable_sbt_size,
            continuation_descriptor_version,
            continuation_trace_depth,
            continuation_callable_depth,
            continuation_report_depth,
            continuation_trace_frame_bytes,
            continuation_callable_frame_bytes,
            continuation_report_frame_bytes,
            continuation_stack_bytes_per_lane,
            0,
            continuation_ccs_depth_class,
            0,
            is_indirect, launch_width, launch_height, launch_depth,
            launch_size_addr);
}

// Additive entry point: legacy callers above remain resident-megakernel.
extern "C" void gpgpusim_vkCmdTraceRaysKHR_with_execution_mode(
                      void *raygen_sbt,
                      void *miss_sbt,
                      void *hit_sbt,
                      void *callable_sbt,
                      void *raygen_sbt_device_addr,
                      void *miss_sbt_device_addr,
                      void *hit_sbt_device_addr,
                      void *callable_sbt_device_addr,
                      uint64_t raygen_sbt_stride,
                      uint64_t raygen_sbt_size,
                      uint64_t miss_sbt_stride,
                      uint64_t miss_sbt_size,
                      uint64_t hit_sbt_stride,
                      uint64_t hit_sbt_size,
                      uint64_t callable_sbt_stride,
                      uint64_t callable_sbt_size,
                      uint32_t continuation_descriptor_version,
                      uint32_t continuation_trace_depth,
                      uint32_t continuation_callable_depth,
                      uint32_t continuation_report_depth,
                      uint32_t continuation_trace_frame_bytes,
                      uint32_t continuation_callable_frame_bytes,
                      uint32_t continuation_report_frame_bytes,
                      uint32_t continuation_stack_bytes_per_lane,
                      uint32_t continuation_stack_bytes_per_task,
                      uint32_t continuation_ccs_depth_class,
                      uint32_t continuation_simt_record_bound,
                      bool is_indirect,
                      uint32_t launch_width,
                      uint32_t launch_height,
                      uint32_t launch_depth,
                      uint64_t launch_size_addr,
                      uint32_t execution_mode,
                      uint32_t compiled_execution_mode)
{
    VulkanRayTracing::invoke_gpgpusim();
    VulkanRayTracing::vkCmdTraceRaysKHR(
            raygen_sbt, miss_sbt, hit_sbt, callable_sbt,
            raygen_sbt_device_addr, miss_sbt_device_addr,
            hit_sbt_device_addr, callable_sbt_device_addr,
            raygen_sbt_stride, raygen_sbt_size,
            miss_sbt_stride, miss_sbt_size,
            hit_sbt_stride, hit_sbt_size,
            callable_sbt_stride, callable_sbt_size,
            continuation_descriptor_version,
            continuation_trace_depth,
            continuation_callable_depth,
            continuation_report_depth,
            continuation_trace_frame_bytes,
            continuation_callable_frame_bytes,
            continuation_report_frame_bytes,
            continuation_stack_bytes_per_lane,
            continuation_stack_bytes_per_task,
            continuation_ccs_depth_class,
            continuation_simt_record_bound,
            is_indirect, launch_width, launch_height, launch_depth,
            launch_size_addr, execution_mode, compiled_execution_mode);
}

extern "C" void gpgpusim_setDescriptor(uint32_t setID, uint32_t descID, void *address, uint32_t size, VkDescriptorType type)
{
    VulkanRayTracing::setDescriptor(setID, descID, address, size, type);
}


// CPP externs
extern void gpgpusim_addTreelets_cpp(VkAccelerationStructureKHR accelerationStructure)
{
    VulkanRayTracing::setAccelerationStructure(accelerationStructure);
}

extern "C" void gpgpusim_setDescriptorSet(struct DESCRIPTOR_SET_STRUCT *set)
{
    VulkanRayTracing::setDescriptorSet(set);
}



// CPP externs
extern uint32_t gpgpusim_registerShader_cpp(char * shaderPath, uint32_t shader_type)
{
    return VulkanRayTracing::registerShaders(shaderPath, gl_shader_stage(shader_type));
}

extern void gpgpusim_vkCmdTraceRaysKHR_cpp(
                      void *raygen_sbt,
                      void *miss_sbt,
                      void *hit_sbt,
                      void *callable_sbt,
                      void *raygen_sbt_device_addr,
                      void *miss_sbt_device_addr,
                      void *hit_sbt_device_addr,
                      void *callable_sbt_device_addr,
                      uint64_t raygen_sbt_stride,
                      uint64_t raygen_sbt_size,
                      uint64_t miss_sbt_stride,
                      uint64_t miss_sbt_size,
                      uint64_t hit_sbt_stride,
                      uint64_t hit_sbt_size,
                      uint64_t callable_sbt_stride,
                      uint64_t callable_sbt_size,
                      uint32_t continuation_descriptor_version,
                      uint32_t continuation_trace_depth,
                      uint32_t continuation_callable_depth,
                      uint32_t continuation_report_depth,
                      uint32_t continuation_trace_frame_bytes,
                      uint32_t continuation_callable_frame_bytes,
                      uint32_t continuation_report_frame_bytes,
                      uint32_t continuation_stack_bytes_per_lane,
                      uint32_t continuation_ccs_depth_class,
                      bool is_indirect,
                      uint32_t launch_width,
                      uint32_t launch_height,
                      uint32_t launch_depth,
                      uint64_t launch_size_addr)
{
    VulkanRayTracing::invoke_gpgpusim();
    VulkanRayTracing::vkCmdTraceRaysKHR(
            raygen_sbt, miss_sbt, hit_sbt, callable_sbt,
            raygen_sbt_device_addr, miss_sbt_device_addr,
            hit_sbt_device_addr, callable_sbt_device_addr,
            raygen_sbt_stride, raygen_sbt_size,
            miss_sbt_stride, miss_sbt_size,
            hit_sbt_stride, hit_sbt_size,
            callable_sbt_stride, callable_sbt_size,
            continuation_descriptor_version,
            continuation_trace_depth,
            continuation_callable_depth,
            continuation_report_depth,
            continuation_trace_frame_bytes,
            continuation_callable_frame_bytes,
            continuation_report_frame_bytes,
            continuation_stack_bytes_per_lane,
            0,
            continuation_ccs_depth_class,
            0,
            is_indirect, launch_width, launch_height, launch_depth,
            launch_size_addr);
}

extern void gpgpusim_setDescriptorSet_cpp(void *set)
{
    VulkanRayTracing::setDescriptorSet((struct DESCRIPTOR_SET_STRUCT*) set);
}

extern void gpgpusim_setDescriptorSetFromLauncher_cpp(void *address, void *deviceAddress, uint32_t setID, uint32_t descID)
{
    VulkanRayTracing::setDescriptorSetFromLauncher(address, deviceAddress, setID, descID);
}

extern void gpgpusim_setStorageImageFromLauncher_cpp(void *address, 
                                                    void *deviceAddress, 
                                                    uint32_t setID, 
                                                    uint32_t descID, 
                                                    uint32_t width,
                                                    uint32_t height,
                                                    VkFormat format,
                                                    uint32_t VkDescriptorTypeNum,
                                                    uint32_t n_planes,
                                                    uint32_t n_samples,
                                                    VkImageTiling tiling,
                                                    uint32_t isl_tiling_mode, 
                                                    uint32_t row_pitch_B)
{
    VulkanRayTracing::setStorageImageFromLauncher(address, deviceAddress, setID, descID, width, height, format, VkDescriptorTypeNum, n_planes, n_samples, tiling, isl_tiling_mode, row_pitch_B);
}

extern void gpgpusim_setTextureFromLauncher_cpp(void *address, 
                                                void *deviceAddress, 
                                                uint32_t setID, 
                                                uint32_t descID, 
                                                uint64_t size,
                                                uint32_t width,
                                                uint32_t height,
                                                VkFormat format,
                                                uint32_t VkDescriptorTypeNum,
                                                uint32_t n_planes,
                                                uint32_t n_samples,
                                                VkImageTiling tiling,
                                                uint32_t isl_tiling_mode,
                                                uint32_t row_pitch_B,
                                                uint32_t filter)
{
    VulkanRayTracing::setTextureFromLauncher(address, deviceAddress, setID, descID, size,width, height, format, VkDescriptorTypeNum, n_planes, n_samples, tiling, isl_tiling_mode, row_pitch_B, filter);
}

extern "C" void gpgpusim_pass_child_addr(void *address)
{
    VulkanRayTracing::pass_child_addr(address);
}

extern "C" void gpgpusim_allocBLAS(void* objectKey, void* rootAddr,
                                     uint64_t bufferSize, void* gpgpusimAddr)
{
    VulkanRayTracing::allocBLAS(objectKey, rootAddr, bufferSize,
                                gpgpusimAddr);
}

extern "C" void gpgpusim_releaseBLAS(void* objectKey, void* rootAddr,
                                       void* gpgpusimAddr)
{
    VulkanRayTracing::releaseBLAS(objectKey, rootAddr, gpgpusimAddr);
}

extern "C" void gpgpusim_publishBLASRootDescriptor(
    void* objectKey, uint64_t rootPayloadOffset, uint32_t rootPayloadKind)
{
    VulkanRayTracing::publishBLASRootDescriptor(
        objectKey, rootPayloadOffset, rootPayloadKind);
}

extern "C" void gpgpusim_publishTLASRootDescriptor(
    void* objectKey, uint64_t rootPayloadOffset, uint32_t rootPayloadKind)
{
    VulkanRayTracing::publishTLASRootDescriptor(
        objectKey, rootPayloadOffset, rootPayloadKind);
}

extern "C" void gpgpusim_beginTLASInstanceReferences(void* objectKey)
{
    VulkanRayTracing::beginTLASInstanceReferences(objectKey);
}

extern "C" void gpgpusim_publishTLASInstanceReference(
    void* objectKey, void* instanceLeafAddress, const void* blasRootAddress)
{
    VulkanRayTracing::publishTLASInstanceReference(
        objectKey, instanceLeafAddress, blasRootAddress);
}

extern "C" void gpgpusim_endTLASInstanceReferences(void* objectKey)
{
    VulkanRayTracing::endTLASInstanceReferences(objectKey);
}

extern "C" void gpgpusim_allocTLAS(void* objectKey, void* rootAddr,
                                    uint64_t bufferSize, void* gpgpusimAddr)
{
    VulkanRayTracing::allocTLAS(objectKey, rootAddr, bufferSize,
                                gpgpusimAddr);
}

extern "C" void gpgpusim_releaseTLAS(void* objectKey, void* rootAddr,
                                      void* gpgpusimAddr)
{
    VulkanRayTracing::releaseTLAS(objectKey, rootAddr, gpgpusimAddr);
}

extern "C" void* gpgpusim_allocBuffer(void* bufferAddr, uint64_t bufferSize)
{
    return VulkanRayTracing::allocBuffer(bufferAddr, bufferSize);
}

#endif /* GPGPUSIM_CALLS_FROM_MESA_CC */
