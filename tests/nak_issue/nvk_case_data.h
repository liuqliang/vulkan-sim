// Additional inputs for the real Vulkan multi-pipeline fixture.
// No driver-private headers are used by these tests.
static const char *scenario;
static int test_is(const char *name) {
  return scenario && !strcmp(scenario, name);
}
static int lifetime_case(void) {
  return test_is("lifetime") || test_is("stale");
}
static int many_as(void) { return test_is("as16") || test_is("as16-swap"); }
static int padded_case(void) { return test_is("padded") || test_is("sbt-oob"); }

struct triangle_input {
  struct buffer vertex, index, transform;
  VkAccelerationStructureBuildRangeInfoKHR range;
};
static struct triangle_input triangle(struct acceleration *blas,
                                      VkBufferUsageFlags usage) {
  struct triangle_input in = {.range.primitiveCount = 1};
  const float vertices[] = {98, -1, 0, 102, -1, 0, 100, 2, 0,
                            -2, -1, 0, 2,   -1, 0, 0,   2, 0};
  const int indexed =
      test_is("index16") || test_is("index32") || test_is("bad-index");
  const int offset = indexed || test_is("range") || test_is("base") ||
                     test_is("first") || test_is("bad-vertex");
  in.vertex = buffer(offset ? sizeof(vertices) : 36, usage);
  upload(in.vertex, vertices + (offset ? 0 : 9),
         offset ? sizeof(vertices) : 36);
  blas->geometry = (VkAccelerationStructureGeometryKHR){
      INFO(ACCELERATION_STRUCTURE_GEOMETRY_KHR),
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometry.triangles = {
          INFO(ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR),
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = in.vertex.address, .vertexStride = 12,
          .maxVertex = 2, .indexType = VK_INDEX_TYPE_NONE_KHR}};
  VkAccelerationStructureGeometryTrianglesDataKHR *t =
      &blas->geometry.geometry.triangles;
  if (test_is("base"))
    t->vertexData.deviceAddress += 36;
  if (test_is("range"))
    in.range.primitiveOffset = 36;
  if (test_is("first")) {
    in.range.firstVertex = 1;
    in.range.primitiveOffset = 24;
    t->maxVertex = 3;
  }
  if (test_is("bad-vertex"))
    in.range.primitiveOffset = 4096;
  if (test_is("bad-max"))
    t->maxVertex = 1;
  if (indexed) {
    const uint16_t i16[] = {0, 0, 0, 2, 3, 4};
    const uint32_t i32[] = {0, 0, 0, 2, 3, 4};
    int small = test_is("index16");
    in.index = buffer(small ? sizeof(i16) : sizeof(i32), usage);
    if (small)
      upload(in.index, i16, sizeof(i16));
    else
      upload(in.index, i32, sizeof(i32));
    t->indexData.deviceAddress = in.index.address;
    t->indexType = small ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    t->maxVertex = 5;
    in.range.firstVertex = 1;
    in.range.primitiveOffset = test_is("bad-index") ? 4096 : small ? 6 : 12;
  }
  if (test_is("transform") || test_is("bad-transform")) {
    VkTransformMatrixKHR matrices[2] = {
        {.matrix = {{1, 0, 0, 100}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
        {.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}};
    in.transform = buffer(sizeof(matrices), usage);
    upload(in.transform, matrices, sizeof(matrices));
    t->transformData.deviceAddress = in.transform.address;
    in.range.transformOffset = test_is("transform") ? 48 : 4096;
  }
  return in;
}

static void discard_unbuilt(struct acceleration *as) {
  VkAccelerationStructureCreateInfoKHR ci = {
      INFO(ACCELERATION_STRUCTURE_CREATE_INFO_KHR), .buffer = as->store.handle,
      .size = as->store.size, .type = as->build.type};
  destroy_as(dev, as->handle, NULL);
  OK(create_as(dev, &ci, NULL, &as->handle));
  as->build.dstAccelerationStructure = as->handle;
}

static void check_layout_limits(VkPhysicalDevice pd) {
  VkPhysicalDeviceAccelerationStructurePropertiesKHR as = {
      INFO(PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR)};
  VkPhysicalDeviceProperties2 properties = {INFO(PHYSICAL_DEVICE_PROPERTIES_2),
                                            .pNext = &as};
  vkGetPhysicalDeviceProperties2(pd, &properties);
  CHECK(as.maxPerStageDescriptorAccelerationStructures == 16 &&
        as.maxDescriptorSetAccelerationStructures == 16);
  VkDescriptorSetLayoutBinding b[17];
  for (unsigned i = 0; i < 17; i++)
    b[i] = (VkDescriptorSetLayoutBinding){
        i, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
        VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL};
  VkDescriptorSetLayoutCreateInfo ci = {INFO(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
                                        .bindingCount = 17, .pBindings = b};
  VkDescriptorSetLayout unused;
  CHECK(vkCreateDescriptorSetLayout(dev, &ci, NULL, &unused) ==
        VK_ERROR_FEATURE_NOT_PRESENT);
  ci.bindingCount = 1;
  b[0].descriptorCount = 2;
  CHECK(vkCreateDescriptorSetLayout(dev, &ci, NULL, &unused) ==
        VK_ERROR_FEATURE_NOT_PRESENT);
  printf("AS_LIMITS stage=16 total=16 rejected_17=1 rejected_array=1\n");
}
