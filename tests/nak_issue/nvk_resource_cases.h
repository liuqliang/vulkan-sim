// Set 0 and set 1 both have a binding 3. The buffer in set 1 is shared
// across dispatches. Only the recorded dynamic offset selects its element.
struct extra_resources {
  VkDescriptorSetLayout layout;
  VkDescriptorPool pool;
  VkDescriptorSet set[2];
  struct image texture;
  VkSampler sampler[2];
  struct buffer dynamic, pixels;
};
static bool resource_case(void) {
  return test_is("resources") || test_is("bad-offset");
}
static void create_extra(struct extra_resources *r) {
  const VkShaderStageFlags stages = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
  VkDescriptorSetLayoutBinding b[] = {
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1, stages, NULL},
      {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, stages, NULL},
      // Layout declaration order differs from the dynamic offset order.
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, stages, NULL}};
  VkDescriptorSetLayoutCreateInfo li = {INFO(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
                                        .bindingCount = 3, .pBindings = b};
  OK(vkCreateDescriptorSetLayout(dev, &li, NULL, &r->layout));
  VkDescriptorPoolSize sizes[] = {{b[0].descriptorType, 2},
                                  {b[1].descriptorType, 2},
                                  {b[2].descriptorType, 2}};
  VkDescriptorPoolCreateInfo pool = {INFO(DESCRIPTOR_POOL_CREATE_INFO),
                                     .maxSets = 2, .poolSizeCount = 3,
                                     .pPoolSizes = sizes};
  OK(vkCreateDescriptorPool(dev, &pool, NULL, &r->pool));
  VkDescriptorSetLayout layouts[] = {r->layout, r->layout};
  VkDescriptorSetAllocateInfo ai = {
      INFO(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = r->pool,
      .descriptorSetCount = 2, .pSetLayouts = layouts};
  OK(vkAllocateDescriptorSets(dev, &ai, r->set));

  uint32_t data[193] = {[0] = 999, [64] = 100, [128] = 200, [192] = 300};
  r->dynamic = buffer(sizeof(data), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
  upload(r->dynamic, data, sizeof(data));
  const float pixels[] = {1, 2, 4, 1, 3, 4, 8, 1, 5, 6, 16, 1, 7, 8, 32, 1};
  r->pixels = buffer(sizeof(pixels), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  upload(r->pixels, pixels, sizeof(pixels));
  struct image *img = &r->texture;
  VkImageCreateInfo ci = {
      INFO(IMAGE_CREATE_INFO),
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      .extent = {4, 4, 1},
      .mipLevels = 2,
      .arrayLayers = 2,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
  OK(vkCreateImage(dev, &ci, NULL, &img->handle));
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(dev, img->handle, &req);
  img->memory = allocate(req, VK_FALSE, false);
  OK(vkBindImageMemory(dev, img->handle, img->memory, 0));
  VkImageViewCreateInfo vi = {
      INFO(IMAGE_VIEW_CREATE_INFO),
      .image = img->handle,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ci.format,
      .components = {.r = VK_COMPONENT_SWIZZLE_B},
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1, 1}};
  OK(vkCreateImageView(dev, &vi, NULL, &img->view));
  for (unsigned k = 0; k < 2; ++k) {
    VkSamplerCreateInfo si = {
        INFO(SAMPLER_CREATE_INFO),
        .magFilter = k ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .minFilter = k ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .addressModeU = k ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
                          : VK_SAMPLER_ADDRESS_MODE_REPEAT};
    OK(vkCreateSampler(dev, &si, NULL, &r->sampler[k]));
    VkDescriptorBufferInfo db = {.buffer = r->dynamic.handle, .range = 4};
    VkDescriptorImageInfo di = {r->sampler[k], img->view,
                                VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[] = {
        {INFO(WRITE_DESCRIPTOR_SET), .dstSet = r->set[k], .dstBinding = 3,
         .descriptorCount = 1, .descriptorType = b[0].descriptorType,
         .pBufferInfo = &db},
        {INFO(WRITE_DESCRIPTOR_SET), .dstSet = r->set[k], .dstBinding = 4,
         .descriptorCount = 1, .descriptorType = b[1].descriptorType,
         .pImageInfo = &di},
        {INFO(WRITE_DESCRIPTOR_SET), .dstSet = r->set[k], .dstBinding = 1,
         .descriptorCount = 1, .descriptorType = b[2].descriptorType,
         .pBufferInfo = &db}};
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);
  }
}
static void upload_extra(VkCommandBuffer cmd, const struct extra_resources *r) {
  VkImageMemoryBarrier sync = {
      INFO(IMAGE_MEMORY_BARRIER),
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = r->texture.handle,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1, 1}};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                       &sync);
  VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1},
      .imageExtent = {2, 2, 1}};
  vkCmdCopyBufferToImage(cmd, r->pixels.handle, r->texture.handle,
                         VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
  sync.oldLayout = sync.newLayout;
  sync.srcAccessMask = sync.dstAccessMask;
  sync.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0, NULL,
                       0, NULL, 1, &sync);
}
static void destroy_extra(struct extra_resources *r) {
  vkDestroyDescriptorPool(dev, r->pool, NULL);
  for (unsigned k = 0; k < 2; ++k) vkDestroySampler(dev, r->sampler[k], NULL);
  vkDestroyImageView(dev, r->texture.view, NULL);
  vkDestroyImage(dev, r->texture.handle, NULL);
  vkFreeMemory(dev, r->texture.memory, NULL);
  drop_buffer(r->dynamic);
  drop_buffer(r->pixels);
  vkDestroyDescriptorSetLayout(dev, r->layout, NULL);
}
