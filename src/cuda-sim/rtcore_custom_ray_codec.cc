#include "rtcore_custom_compute.h"

#include <algorithm>

namespace rtcore {
namespace custom_compute {
namespace {
void put(compact_ray& dst, unsigned first, unsigned width, uint32_t value) {
  for (unsigned bit = 0; bit < width; ++bit)
    dst[(first + bit) / 8] |= ((value >> bit) & 1u) << ((first + bit) % 8);
}
uint32_t get(const compact_ray& src, unsigned first, unsigned width) {
  uint32_t result = 0;
  for (unsigned bit = 0; bit < width; ++bit)
    result |= uint32_t((src[(first + bit) / 8] >> ((first + bit) % 8)) & 1u) << bit;
  return result;
}
// Bit-exact component adjacency, including its deterministic invalid encodings.
// NaN validity is carried separately, so std::nextafter is not interchangeable.
uint32_t adjacent(uint32_t w, bool upper) {
  if ((w & 0x7fffffffu) == 0) return upper ? 1u : 0x80000001u;
  const bool increment = upper != bool(w >> 31);
  if ((w & 0x7fffffffu) == 0x7f800000u)
    return increment ? w : (w & 0x80000000u) | 0x7f7fffffu;
  return increment ? w + 1u : w - 1u;
}
uint32_t read32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
         (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
}  // namespace

compact_ray pack(const ray_words& p) {
  compact_ray c{};
  put(c, 0, 2, p[6]);
  put(c, 2, 32, p[8]);
  put(c, 34, 32, p[9]);
  for (unsigned i = 0; i < 3; ++i) {
    put(c, 66 + i, 1, p[10 + i]);
    put(c, 69 + i, 1, p[15 + i * 3]);
  }
  return c;
}
ray_words expand(const ray_bits& ray, const inverse_words& inverse,
                 const compact_ray& compact) {
  ray_words p{};
  std::copy(ray.begin(), ray.end(), p.begin());
  p[6] = get(compact, 0, 2);
  p[7] = inverse[p[6] < 2 ? p[6] : 2];
  p[8] = get(compact, 2, 32);
  p[9] = get(compact, 34, 32);
  for (unsigned i = 0; i < 3; ++i) {
    p[10 + i] = get(compact, 66 + i, 1);
    p[13 + i * 3] = adjacent(adjacent(inverse[i], false), false);
    p[14 + i * 3] = adjacent(adjacent(inverse[i], true), true);
    p[15 + i * 3] = get(compact, 69 + i, 1);
  }
  return p;
}
ray_words for_aabb(const ray_words& p) {
  ray_words a = p;
  std::fill(a.begin() + 6, a.begin() + 12, 0);
  return a;
}
ray_words for_triangle(const ray_words& p) {
  ray_words t = p;
  std::fill(t.begin() + 13, t.end(), 0);
  return t;
}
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
