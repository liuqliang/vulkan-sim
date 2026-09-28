#ifndef TEXTURE_UNIFIED_L1TEX_CANDIDATE_H
#define TEXTURE_UNIFIED_L1TEX_CANDIDATE_H

#include <cstdlib>
#include <cstring>

namespace texture_unified_l1tex_candidate {

static const unsigned kL1HitCompletionDelay = 48;
static const unsigned kL1MissCompletionDelay = 38;

inline bool enabled() {
  static const bool value = []() {
    const char *setting =
        std::getenv("VULKAN_SIM_TEXTURE_UNIFIED_L1TEX_CANDIDATE");
    return setting != NULL && std::strcmp(setting, "1") == 0;
  }();
  return value;
}

}  // namespace texture_unified_l1tex_candidate

#endif  // TEXTURE_UNIFIED_L1TEX_CANDIDATE_H
