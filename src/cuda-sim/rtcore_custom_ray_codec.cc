#include "rtcore_custom_compute.h"

#include <algorithm>

namespace rtcore {
namespace custom_compute {
namespace {
uint32_t read32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
         (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
}  // namespace

ray_words expand(const ray_bits& ray, const inverse_words& inverse) {
  ray_words p{};
  std::copy(ray.begin(), ray.end(), p.begin());
  std::copy(inverse.begin(), inverse.end(), p.begin() + 6);
  return p;
}
ray_words for_aabb(const result_words& p) {
  ray_words shared{};
  std::copy_n(p.begin(), shared.size(), shared.begin());
  return shared;
}
ray_words for_triangle(const result_words& p) { return for_aabb(p); }
data_words instance_operands(const std::array<uint8_t, 128>& raw,
                             const ray_bits& ray) {
  data_words d{};
  // Q and forward b occupy contiguous bytes 16..63. The old inverse
  // translation at 116..127 is intentionally not consumed by Q(O-b).
  for (unsigned i = 0; i < 12; ++i) d[i] = read32(raw.data() + 16 + i * 4);
  std::copy(ray.begin(), ray.end(), d.begin() + 12);
  return d;
}
data_words triangle_operands(const std::array<uint8_t, 64>& raw,
                             uint32_t t_min, uint32_t t_max) {
  data_words d{};
  for (unsigned i = 0; i < 9; ++i) d[i] = read32(raw.data() + 16 + i * 4);
  d[9] = t_min;
  d[10] = t_max;
  return d;
}
data_words aabb_operands(const std::array<uint32_t, 6>& bounds,
                         uint32_t t_min, uint32_t t_max) {
  data_words d{};
  std::copy(bounds.begin(), bounds.end(), d.begin());
  d[6] = t_min;
  d[7] = t_max;
  return d;
}
}  // namespace custom_compute
}  // namespace rtcore
