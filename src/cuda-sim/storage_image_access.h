#ifndef STORAGE_IMAGE_ACCESS_H
#define STORAGE_IMAGE_ACCESS_H
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>

// Functional image bytes/addresses are H. Layout lookup is existing Mesa M;
// audit state is O, not a new GPU descriptor cache or per-request storage.
namespace storage_image {
enum class format { rgba32f, rgba8, bgra8 };
inline unsigned bytes(format f) { return f == format::rgba32f ? 16 : 4; }
inline bool audit_enabled() {
  static const bool enabled = [] { const char *p=std::getenv("VULKAN_SIM_STORAGE_IMAGE_AUDIT"); return p && !std::strcmp(p,"1"); }();
  return enabled;
}
inline bool address(uint64_t base, uint64_t size, uint64_t level_offset,
                    uint64_t stride, uint32_t width, uint32_t height,
                    int32_t x, int32_t y, unsigned pixel_bytes, uint64_t *out) {
  if (!out || !pixel_bytes || x < 0 || y < 0 || uint32_t(x) >= width ||
      uint32_t(y) >= height || stride < uint64_t(width)*pixel_bytes ||
      level_offset > size || pixel_bytes > size-level_offset) return false;
  const uint64_t room=size-level_offset-pixel_bytes;
  if (uint64_t(y) && stride > room/uint64_t(y)) return false;
  const uint64_t row=uint64_t(y)*stride, col=uint64_t(x)*pixel_bytes;
  if (col > room-row) return false;
  const uint64_t offset=level_offset+row+col;
  if (base > UINT64_MAX-offset || pixel_bytes-1 > UINT64_MAX-(base+offset)) return false;
  *out=base+offset;
  return true;
}
inline void decode(format f, const unsigned char *p, float *out) {
  if (f==format::rgba32f) { std::memcpy(out,p,16); return; }
  for (unsigned i=0;i<4;++i) out[i]=p[f==format::bgra8 && i<3 ? 2-i : i]/255.0f;
}
inline void encode(format f, const float *in, unsigned char *p) {
  if (f==format::rgba32f) { std::memcpy(p,in,16); return; }
  for (unsigned i=0;i<4;++i) {
    const float v=std::isnan(in[i]) ? 0.0f : std::fmax(0.0f,std::fmin(1.0f,in[i]));
    p[f==format::bgra8 && i<3 ? 2-i : i]=static_cast<unsigned char>(std::round(v*255.0f));
  }
}
}
#endif
