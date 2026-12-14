// Real Vulkan AS operations. A copy is traversed after destroying its source.
// Each dynamic geometry starts outside the frustum and is updated into view.
static int dynamic_as_case(void) {
  return test_is("update") || test_is("update-copy") || test_is("clone") ||
         test_is("compact") || test_is("bad-update") || test_is("short-copy");
}

struct as_submit {
  VkQueue queue;
  VkCommandPool pool;
  VkCommandBuffer cmd;
  VkFence fence;
};
static void as_begin(struct as_submit *s) {
  OK(vkResetCommandBuffer(s->cmd, 0));
  OK(vkResetFences(dev, 1, &s->fence));
  VkCommandBufferBeginInfo begin = {INFO(COMMAND_BUFFER_BEGIN_INFO)};
  OK(vkBeginCommandBuffer(s->cmd, &begin));
}
static void as_end(struct as_submit *s, VkResult expected) {
  OK(vkEndCommandBuffer(s->cmd));
  VkSubmitInfo submit = {INFO(SUBMIT_INFO), .commandBufferCount = 1,
                         .pCommandBuffers = &s->cmd};
  CHECK(vkQueueSubmit(s->queue, 1, &submit, s->fence) == expected);
  if (expected == VK_SUCCESS)
    OK(vkWaitForFences(dev, 1, &s->fence, VK_TRUE, UINT64_MAX));
  else
    CHECK(vkGetFenceStatus(dev, s->fence) != VK_SUCCESS);
}

static void run_as_case(VkQueue queue, struct acceleration *as,
                        struct triangle_input *geom, struct buffer ib,
                        VkAccelerationStructureInstanceKHR *inst) {
  const bool top = inst != NULL;
  struct as_submit s = {.queue = queue};
  VkCommandPoolCreateInfo pc = {
      INFO(COMMAND_POOL_CREATE_INFO),
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
  OK(vkCreateCommandPool(dev, &pc, NULL, &s.pool));
  VkCommandBufferAllocateInfo ca = {INFO(COMMAND_BUFFER_ALLOCATE_INFO),
                                    .commandPool = s.pool,
                                    .commandBufferCount = 1};
  OK(vkAllocateCommandBuffers(dev, &ca, &s.cmd));
  VkFenceCreateInfo fc = {INFO(FENCE_CREATE_INFO)};
  OK(vkCreateFence(dev, &fc, NULL, &s.fence));
  VkAccelerationStructureBuildRangeInfoKHR one = {.primitiveCount = 1};
  const VkAccelerationStructureBuildRangeInfoKHR *range =
      top ? &one : &geom->range;
  const bool update =
      test_is("update") || test_is("update-copy") || test_is("bad-update");
  const bool compact = test_is("compact") || test_is("short-copy");
  float vertices[9] = {-2, -1, 0, 2, -1, 0, 0, 2, 0};
  if (update) {
    if (top) {
      inst->transform.matrix[0][3] = 100;
      upload(ib, inst, sizeof(*inst));
    } else {
      float far[9] = {98, -1, 0, 102, -1, 0, 100, 2, 0};
      upload(geom->vertex, far, sizeof(far));
    }
  }
  as_begin(&s);
  cmd_build(s.cmd, 1, &as->build, &range);
  as_end(&s, VK_SUCCESS);
  VkDeviceSize size = as->store.size;
  if (compact) {
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR write_sizes =
        (PFN_vkCmdWriteAccelerationStructuresPropertiesKHR)vkGetDeviceProcAddr(
            dev, "vkCmdWriteAccelerationStructuresPropertiesKHR");
    CHECK(write_sizes);
    VkQueryPool pool;
    VkQueryPoolCreateInfo ci = {
        INFO(QUERY_POOL_CREATE_INFO),
        .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        .queryCount = 3};
    OK(vkCreateQueryPool(dev, &ci, NULL, &pool));
    uint64_t results[2] = {UINT64_MAX, UINT64_MAX};
    const VkQueryResultFlags flags =
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
    as_begin(&s);
    vkCmdResetQueryPool(s.cmd, pool, 0, 3);
    as_end(&s, VK_SUCCESS);
    CHECK(vkGetQueryPoolResults(dev, pool, 1, 1, sizeof(results), results, 16,
                                flags) == VK_NOT_READY);
    CHECK(results[0] == UINT64_MAX && results[1] == 0);
    struct buffer staging = buffer(32, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    uint64_t guard[4] = {1, 2, 3, 4};
    upload(staging, guard, sizeof(guard));
    as_begin(&s);
    write_sizes(s.cmd, 1, &as->handle, ci.queryType, pool, 1);
    vkCmdCopyQueryPoolResults(s.cmd, pool, 1, 1, staging.handle, 8, 16,
                              flags | VK_QUERY_RESULT_WAIT_BIT);
    as_end(&s, VK_SUCCESS);
    OK(vkGetQueryPoolResults(dev, pool, 1, 1, sizeof(results), results, 16,
                             flags | VK_QUERY_RESULT_WAIT_BIT));
    CHECK(results[1] == 1 && results[0] && results[0] < size);
    size = results[0];
    uint32_t small[2];
    OK(vkGetQueryPoolResults(dev, pool, 1, 1, sizeof(small), small, 8,
                             VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
    CHECK(small[0] == size && small[1] == 1);
    uint64_t *ptr;
    OK(vkMapMemory(dev, staging.memory, 0, VK_WHOLE_SIZE, 0, (void **)&ptr));
    CHECK(ptr[0] == 1 && ptr[1] == size && ptr[2] == 1 && ptr[3] == 4);
    vkUnmapMemory(dev, staging.memory);
    drop_buffer(staging);
    vkDestroyQueryPool(dev, pool, NULL);
    printf("AS_QUERY top=%d size=%llu\n", top, (unsigned long long)size);
  }
  const bool separate = !update || test_is("update-copy");
  struct acceleration old = *as;
  if (separate) {
    if (test_is("short-copy"))
      --size;
    as->store =
        buffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    VkAccelerationStructureCreateInfoKHR ci = {
        INFO(ACCELERATION_STRUCTURE_CREATE_INFO_KHR),
        .buffer = as->store.handle, .size = size, .type = as->build.type};
    OK(create_as(dev, &ci, NULL, &as->handle));
    as->build.dstAccelerationStructure = as->handle;
  }
  as_begin(&s);
  if (update) {
    if (top) {
      inst->transform.matrix[0][3] = 0;
      upload(ib, inst, sizeof(*inst));
    } else
      upload(geom->vertex, vertices, sizeof(vertices));
    VkAccelerationStructureBuildGeometryInfoKHR info = as->build;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    info.srcAccelerationStructure = old.handle;
    if (test_is("bad-update"))
      info.flags = 0;
    cmd_build(s.cmd, 1, &info, &range);
  } else {
    PFN_vkCmdCopyAccelerationStructureKHR copy =
        (PFN_vkCmdCopyAccelerationStructureKHR)vkGetDeviceProcAddr(
            dev, "vkCmdCopyAccelerationStructureKHR");
    CHECK(copy);
    VkCopyAccelerationStructureInfoKHR ci = {
        INFO(COPY_ACCELERATION_STRUCTURE_INFO_KHR), .src = old.handle,
        .dst = as->handle,
        .mode = compact ? VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
                        : VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR};
    copy(s.cmd, &ci);
  }
  const bool reject = test_is("bad-update") || test_is("short-copy");
  as_end(&s, test_is("bad-update")   ? VK_ERROR_FEATURE_NOT_PRESENT
             : test_is("short-copy") ? VK_ERROR_DEVICE_LOST
                                     : VK_SUCCESS);
  if (separate) {
    destroy_as(dev, old.handle, NULL);
    drop_buffer(old.store);
  }
  vkDestroyFence(dev, s.fence, NULL);
  vkDestroyCommandPool(dev, s.pool, NULL);
  if (reject) {
    destroy_as(dev, as->handle, NULL);
    drop_buffer(as->store);
    drop_buffer(as->scratch);
    drop_buffer(geom->vertex);
    vkDestroyDevice(dev, NULL);
    printf("AS_REJECTED case=%s\n", scenario);
    exit(0);
  }
  printf("AS_READY top=%d case=%s source_destroyed=%d\n", top, scenario,
         separate);
}
