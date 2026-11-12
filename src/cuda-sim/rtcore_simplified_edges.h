// Sign-only F, FP32 numerical P edges, and finite outward-bound operations.
// Neither exact product subtraction nor FP64 enters the numerical edge path.
#pragma once
// Adapted from rt-precision-research@1e2d9de9 native/custom/gpu_edges.cuh.
// Retains sign-only products, scale selection, and FP32 numerical edges.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace simplified_edges {
using std::isfinite;
using std::max;
inline uint32_t to_bits(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
}
inline float from_bits(uint32_t b) {
  float x;
  std::memcpy(&x, &b, 4);
  return x;
}
inline float add(float a, float b) {
  volatile float r = a + b;
  return r;
}
inline float sub(float a, float b) {
  volatile float r = a - b;
  return r;
}
inline float mul(float a, float b) {
  volatile float r = a * b;
  return r;
}
struct Product {
  uint64_t m;
  int e, top, sign;
};
inline int leading(uint64_t m) { return 63 - __builtin_clzll(m); }
inline Product product(uint32_t a, uint32_t b) {
  unsigned ea = (a >> 23) & 255, eb = (b >> 23) & 255;
  uint64_t ma = (a & 0x7fffff) | (ea ? 0x800000 : 0),
           mb = (b & 0x7fffff) | (eb ? 0x800000 : 0);
  if (!ma || !mb) return {0, 0, 0, 0};
  uint64_t m = ma * mb;
  int e = (ea ? int(ea) - 150 : -149) + (eb ? int(eb) - 150 : -149);
  return {m, e, e + leading(m), ((a ^ b) >> 31) ? -1 : 1};
}
inline int sign_difference(Product a, Product b) {
  if (!a.m) return -b.sign;
  if (!b.m) return a.sign;
  if (a.sign != b.sign) return a.sign;
  if (a.top != b.top) return a.sign * (a.top > b.top ? 1 : -1);
  uint64_t na = a.m << (47 - leading(a.m)), nb = b.m << (47 - leading(b.m));
  return a.sign * ((na > nb) - (na < nb));
}
inline uint64_t round_shift(uint64_t m, int n) {
  if (n <= 0) return m << (-n);
  if (n >= 64) return 0;  // Our inputs have at most 48 significant bits.
  uint64_t q = m >> n, tail = m & ((uint64_t(1) << n) - 1),
           half = uint64_t(1) << (n - 1);
  return q + (tail > half || (tail == half && (q & 1)));
}
// Correct RN32 packing of the exact integer product after a binary exponent
// adjustment. Used only when common coordinate scaling loses information.
inline uint32_t pack(Product p, int shift) {
  if (!p.m) return 0;
  int top = p.top + shift, e = p.e + shift;
  uint32_t sign = p.sign < 0 ? 0x80000000 : 0;
  if (top > 127) return sign | 0x7f800000;
  if (top < -126) {
    uint64_t m = round_shift(p.m, -149 - e);
    return sign | uint32_t(m);
  }
  uint64_t m = round_shift(p.m, leading(p.m) - 23);
  if (m == 0x1000000) {
    m >>= 1;
    top++;
  }
  if (top > 127) return sign | 0x7f800000;
  return sign | (uint32_t(top + 127) << 23) | (uint32_t(m) & 0x7fffff);
}
struct Edges {
  int status = 0, signs[3] = {}, k = 0, evaluated = 0, rounded = 0, zeros = 0,
      conflicts = 0;
  uint32_t edges[3] = {};
};
inline void numeric_edges(const uint32_t* xy, const Product* p, Edges& out) {
  float v[6];
  bool lossless = true;
  for (int i = 0; i < 6; i++) {
    Product a = product(xy[i], 0x3f800000);
    uint32_t b = out.k ? pack(a, out.k) : xy[i];
    v[i] = from_bits(b);
    // Scaling and reversing is exact iff no overflow or underflow bits were
    // lost.
    if (out.k &&
        ((b & 0x7f800000) == 0x7f800000 ||
         ((pack(product(b, 0x3f800000), -out.k) ^ xy[i]) & 0x7fffffff)))
      lossless = false;
  }
  out.rounded = !lossless;
  out.conflicts = 0;
  const int pairs[6] = {2, 1, 0, 2, 1, 0};
  for (int i = 0; i < 3; i++) {
    float e = 0;
    if (out.signs[i]) {
      int a = pairs[2 * i], b = pairs[2 * i + 1];
      e = lossless
              ? sub(mul(v[2 * a], v[2 * b + 1]), mul(v[2 * a + 1], v[2 * b]))
              : sub(from_bits(pack(p[2 * i], 2 * out.k)),
                    from_bits(pack(p[2 * i + 1], 2 * out.k)));
    }
    out.edges[i] = to_bits(e);
    out.conflicts += (out.signs[i] > 0 && e < 0) || (out.signs[i] < 0 && e > 0);
  }
}
inline Edges edges(const uint32_t* xy, bool retry) {
  Edges out;
  Product p[6];
  bool pos = false, neg = false;
  for (int i = 0; i < 6; i++)
    if ((xy[i] & 0x7f800000) == 0x7f800000) {
      out.status = 1;
      return out;
    }
  const int pairs[6] = {2, 1, 0, 2, 1, 0};
  int h = -10000;
  for (int i = 0; i < 3; i++) {
    int a = pairs[2 * i], b = pairs[2 * i + 1];
    p[2 * i] = product(xy[2 * a], xy[2 * b + 1]);
    p[2 * i + 1] = product(xy[2 * a + 1], xy[2 * b]);
    int s = out.signs[i] = sign_difference(p[2 * i], p[2 * i + 1]);
    pos |= s > 0;
    neg |= s < 0;
    if (s)
      for (int j = 0; j < 2; j++)
        if (p[2 * i + j].m) h = max(h, p[2 * i + j].top);
  }
  if ((pos && neg) || (!pos && !neg)) return out;
  out.evaluated = 1;
  int k = h >= 0 ? -(h / 2) : (-h + 1) / 2;
  out.k = (h < -126 || h > 123) ? k : 0;
  numeric_edges(xy, p, out);
  float d = add(add(from_bits(out.edges[0]), from_bits(out.edges[1])),
                from_bits(out.edges[2]));
  if (retry && !out.k && k && (!isfinite(d) || d == 0 || out.conflicts)) {
    out.k = k;
    numeric_edges(xy, p, out);
  }
  for (int i = 0; i < 3; i++) {
    float e = from_bits(out.edges[i]);
    int s = out.signs[i];
    if (s && (e == 0 || (s > 0 && e < 0) || (s < 0 && e > 0)))
      out.edges[i] = s < 0 ? 0x80000000 : 0;
    out.zeros += s && (out.edges[i] & 0x7fffffff) == 0;
  }
  return out;
}

}  // namespace simplified_edges
