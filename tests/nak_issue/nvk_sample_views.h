// One 8x8 image. Layer 0, mip 0 and mip 3 are outside every sampled view.
struct sample_views {
  struct image image;
  VkDescriptorImageInfo descriptors[2];
  struct buffer pixels;
  unsigned count, layers;
};

static void make_samples(struct sample_views *s, bool cube) {
  s->count = cube ? 1 : 2;
  s->layers = cube ? 7 : 5;
  VkImageCreateInfo ci = {
      INFO(IMAGE_CREATE_INFO),
      .flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      .extent = {8, 8, 1}, .mipLevels = 4, .arrayLayers = s->layers,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
  OK(vkCreateImage(dev, &ci, NULL, &s->image.handle));
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(dev, s->image.handle, &req);
  s->image.memory = allocate(req, VK_FALSE, false);
  OK(vkBindImageMemory(dev, s->image.handle, s->image.memory, 0));
  for (unsigned k = 0; k < s->count; ++k) {
    VkImageViewCreateInfo vi = {
        INFO(IMAGE_VIEW_CREATE_INFO), .image = s->image.handle,
        .viewType = cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = ci.format,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 2, 1+2*k, cube ? 6u : 2u}};
    VkSamplerCreateInfo si = {
        INFO(SAMPLER_CREATE_INFO),
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = k ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .mipmapMode = k ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .minLod = k ? 0.25f : 0, .maxLod = k ? 0.75f : 10};
    VkDescriptorImageInfo *d = &s->descriptors[k];
    d->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    OK(vkCreateImageView(dev, &vi, NULL, &d->imageView));
    OK(vkCreateSampler(dev, &si, NULL, &d->sampler));
  }
}

static void copy_samples(VkCommandBuffer cmd, struct sample_views *s) {
  float pixels[7*20][4];
  VkBufferImageCopy copies[14];
  unsigned n = 0, count = 0;
  for (unsigned layer = 1; layer < s->layers; ++layer) {
    for (unsigned m = 1; m <= 2; ++m) {
      unsigned side = 8 >> m;
      copies[count++] = (VkBufferImageCopy){
          .bufferOffset = 16*n,
          .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, layer, 1},
          .imageExtent = {side, side, 1}};
      for (unsigned y = 0; y < side; ++y)
        for (unsigned x = 0; x < side; ++x) {
          const float marker[] = {layer, m, x, y};
          memcpy(pixels[n++], marker, sizeof(marker));
        }
    }
  }
  s->pixels = buffer(n*16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  upload(s->pixels, pixels, n*16);
  VkImageMemoryBarrier sync = {
      INFO(IMAGE_MEMORY_BARRIER), .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = s->image.handle,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 2, 1, s->layers-1}};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &sync);
  vkCmdCopyBufferToImage(cmd, s->pixels.handle, s->image.handle,
                         VK_IMAGE_LAYOUT_GENERAL, count, copies);
  sync.oldLayout = sync.newLayout;
  sync.srcAccessMask = sync.dstAccessMask;
  sync.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0, NULL, 0, NULL, 1, &sync);
}

static void drop_samples(struct sample_views *s) {
  for (unsigned i = 0; i < s->count; ++i) {
    vkDestroyImageView(dev, s->descriptors[i].imageView, NULL);
    vkDestroySampler(dev, s->descriptors[i].sampler, NULL);
  }
  drop_buffer(s->pixels);
  vkDestroyImage(dev, s->image.handle, NULL);
  vkFreeMemory(dev, s->image.memory, NULL);
}
