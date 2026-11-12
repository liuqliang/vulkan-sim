#include "rtcore_simplified_numeric.h"
#include <limits>
#include <stdexcept>
#include "rtcore_simplified_edges.h"
#include "rtcore_simplified_numeric_policy.h"

// Triangle adapted from the selected 2026-11-08 shared overlay of
// rt-precision-research (implementation 1e49b5fd, qualified aaf9fff9).
// Projection compensation and exact edge-sign logic retained; native
// reciprocal.
namespace rtcore {
namespace custom_compute {
namespace {
using namespace simplified_edges;
using std::isnan;
inline float fma(float a, float b, float c) { return std::fma(a, b, c); }
struct Ray {
  float origin[3], direction[3], minimum, maximum;
};
struct SharedContext {
  float origin[3], direction[3], reciprocal[3];
};
Ray context_ray(const SharedContext& c, float lo, float hi) {
  Ray r{};
  for (int i = 0; i < 3; ++i) {
    r.origin[i] = c.origin[i];
    r.direction[i] = c.direction[i];
  }
  r.minimum = lo;
  r.maximum = hi;
  return r;
}
struct TriangleHit {
  int status =
      0;  // 0=miss, 1=hit, 2=unsupported arithmetic (never silently miss)
  unsigned pe_status = 0,
           front = 0;  // RTL status: 0 normal, 1 invalid, 2 unsupported
  int reason = 0;      // zero dir, rcp, projection, edge sign, det, invdet,
                       // interval, candidate
  float t = 0, u = 0, v = 0;
};
struct PrimitiveOps {
  bool invalid = false;
  float keep(float x) {
    invalid |= !isfinite(x);
    return x;
  }
  float subtract(float a, float b) { return keep(sub(a, b)); }
  float multiply(float a, float b) { return keep(mul(a, b)); }
  float plus(float a, float b) { return keep(add(a, b)); }
  float fused(float a, float b, float c) { return keep(fma(a, b, c)); }
};
// Selected shared graph: compensated projection, sign-only F, FP32 edges,
// no determinant retry or depth residual; native determinant reciprocal.
inline TriangleHit triangle_shared(const float* vertices,
                                   const SharedContext& context, float minimum,
                                   float maximum, int /*unused*/) {
  Ray ray = context_ray(context, minimum, maximum);
  TriangleHit hit;
  PrimitiveOps op;
  float d[3];
  for (int i = 0; i < 3; i++) {
    if (!isfinite(ray.origin[i]) || !isfinite(ray.direction[i])) {
      hit.status = 2;
      hit.pe_status = 1;
      return hit;
    }
    d[i] = (to_bits(ray.direction[i]) & 0x7f800000) ? ray.direction[i] : 0.f;
  }
  for (int i = 0; i < 9; i++)
    if (!isfinite(vertices[i])) {
      hit.status = 2;
      hit.pe_status = 1;
      return hit;
    }
  if (isnan(ray.minimum) || isnan(ray.maximum)) {
    hit.status = 2;
    hit.pe_status = 1;
    return hit;
  }
  int kz = 0;
  for (int i = 1; i < 3; i++)
    if (fabsf(d[i]) > fabsf(d[kz])) kz = i;
  if (d[kz] == 0) {
    hit.reason = 0;
    return hit;
  }
  int kx = (kz + 1) % 3, ky = (kz + 2) % 3;
  float rz = context.reciprocal[kz];
  if (!isfinite(rz)) {
    hit.status = 2;
    hit.pe_status = 2;
    hit.reason = 1;
    return hit;
  }
  float relative[9];
  for (int i = 0; i < 9; i++)
    relative[i] = op.subtract(vertices[i], ray.origin[i % 3]);
  float sx = op.multiply(d[kx], -rz), sy = op.multiply(d[ky], -rz);
  float cx = op.multiply(-rz, op.fused(d[kz], sx, d[kx]));
  float cy = op.multiply(-rz, op.fused(d[kz], sy, d[ky]));
  uint32_t xy[6];
  for (int i = 0; i < 3; i++) {
    float z = relative[3 * i + kz];
    float x = op.fused(z, sx, relative[3 * i + kx]),
          y = op.fused(z, sy, relative[3 * i + ky]);
    xy[2 * i] = to_bits(op.fused(z, cx, x));
    xy[2 * i + 1] = to_bits(op.fused(z, cy, y));
  }
  if (op.invalid) {
    hit.status = 2;
    hit.pe_status = 2;
    hit.reason = 2;
    return hit;
  }
  auto stage = edges(xy, false);
  if (stage.status) {
    hit.status = 2;
    hit.pe_status = 2;
    hit.reason = 2;
    return hit;
  }
  if (!stage.evaluated) {
    hit.reason = 3;
    return hit;
  }
  float e[3];
  for (int i = 0; i < 3; i++) e[i] = from_bits(stage.edges[i]);
  float det = op.plus(op.plus(e[0], e[1]), e[2]);
  if (!isfinite(det) || det == 0) {
    hit.reason = 4;
    hit.status = op.invalid ? 2 : 0;
    hit.pe_status = op.invalid ? 2 : 0;
    return hit;
  }
  float rdet = (1.0f / det);
  if (!isfinite(rdet)) {
    hit.status = 2;
    hit.pe_status = 2;
    hit.reason = 5;
    return hit;
  }
  float u = op.multiply(e[1], rdet), v = op.multiply(e[2], rdet);
  // Match Python max(0., value), including canonical positive zero.
  u = u > 0 ? u : 0;
  v = v > 0 ? v : 0;
  u = u < 1 ? u : 1;
  v = v < 1 ? v : 1;
  float az = relative[kz], bz = relative[3 + kz], cz = relative[6 + kz];
  float z =
      op.fused(op.subtract(cz, az), v, op.fused(op.subtract(bz, az), u, az));
  float t = op.multiply(z, rz);
  if (op.invalid) {
    hit.status = 2;
    hit.pe_status = 2;
    hit.reason = 6;
    return hit;
  }
  if (!(ray.minimum < t && t < ray.maximum)) {
    hit.reason = 6;
    return hit;
  }
  hit.front = (to_bits(rdet) ^ to_bits(d[kz])) >> 31;
  hit.status = 1;
  hit.reason = 7;
  hit.t = t;
  hit.u = u;
  hit.v = v;
  return hit;
}

response instance(const request& r) {
  response out{};
  out.tag = r.tag;
  out.ray_tag = r.ray_tag;
  float o[3], d[3];
  for (int i = 0; i < 3; ++i) {
    o[i] = from_bits(r.data[12 + i]);
    d[i] = from_bits(r.data[15 + i]);
    if (!isfinite(o[i]) || !isfinite(d[i])) {
      out.status = 1;
      return out;
    }
  }
  if (!r.prepare_only) {
    for (int i = 0; i < 12; ++i)
      if (!isfinite(from_bits(r.data[i]))) {
        out.status = 1;
        return out;
      }
    float rel[3], lo[3], ld[3];
    for (int i = 0; i < 3; ++i) {
      rel[i] = sub(o[i], from_bits(r.data[9 + i]));
      if (!isfinite(rel[i])) {
        out.status = 2;
        return out;
      }
    }
    for (int row = 0; row < 3; ++row)
      for (int vec = 0; vec < 2; ++vec) {
        const float* v = vec ? d : rel;
        float a = mul(from_bits(r.data[3 * row]), v[0]);
        float b = fma(from_bits(r.data[3 * row + 1]), v[1], a);
        float c = fma(from_bits(r.data[3 * row + 2]), v[2], b);
        if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
          out.status = 2;
          return out;
        }
        (vec ? ld : lo)[row] = c;
      }
    std::copy(lo, lo + 3, o);
    std::copy(ld, ld + 3, d);
  }
  for (int i = 0; i < 3; ++i) {
    out.data[i] = to_bits(o[i]);
    out.data[3 + i] = to_bits(d[i]);
    out.inverse[i] = out.data[6 + i] = to_bits(simplified_inverse(d[i]));
  }
  out.hit = true;
  return out;
}
response aabb(const request& r) {
  response out{};
  out.tag = r.tag;
  out.ray_tag = r.ray_tag;
  float lo = from_bits(r.data[6]), hi = from_bits(r.data[7]);
  if (!isfinite(lo) || std::isnan(hi) ||
      hi == -std::numeric_limits<float>::infinity()) {
    out.status = 1;
    return out;
  }
  // Check all inputs before any early miss; invalid data is not silently miss.
  for (int i = 0; i < 3; ++i) {
    float b0 = from_bits(r.data[i]), b1 = from_bits(r.data[3 + i]);
    if (!isfinite(b0) || !isfinite(b1) || b0 > b1 ||
        !isfinite(from_bits(r.ray[i])) || !isfinite(from_bits(r.ray[3 + i]))) {
      out.status = 1;
      return out;
    }
  }
  if (lo > hi) return out;
  for (int i = 0; i < 3; ++i) {
    float b0 = from_bits(r.data[i]), b1 = from_bits(r.data[3 + i]);
    float o = from_bits(r.ray[i]), d = from_bits(r.ray[3 + i]);
    if (d == 0) {
      if (o < b0 || o > b1) return out;
      continue;
    }
    float inv = from_bits(r.ray[6 + i]);
    float a = mul(sub(b0, o), inv), b = mul(sub(b1, o), inv);
    if (!isfinite(a) || !isfinite(b) || !isfinite(inv) || inv == 0) {
      // Exceptional arithmetic only: no conservative widening or axis bypass.
      // Finite binary32 differences / nonzero binary32 directions fit in
      // double.
      const double da = (double(b0) - double(o)) / double(d);
      const double db = (double(b1) - double(o)) / double(d);
      auto fp32 = [](double x) {
        const double m = std::numeric_limits<float>::max();
        return x > m    ? std::numeric_limits<float>::infinity()
               : x < -m ? -std::numeric_limits<float>::infinity()
                        : float(x);
      };
      a = fp32(da);
      b = fp32(db);
    }
    const float near = std::min(a, b), far = std::max(a, b);
    lo = lo < near ? near : lo;
    hi = hi < far ? hi : far;
    if (lo > hi) return out;
  }
  out.hit = true;
  out.data[0] = to_bits(lo);
  out.data[1] = to_bits(hi);
  return out;
}
}  // namespace
response evaluate_simplified(kind unit, const request& r) {
  if (unit == kind::instance) return instance(r);
  if (unit == kind::aabb) return aabb(r);
  if (unit != kind::triangle)
    throw std::invalid_argument("invalid simplified numeric kind");
  SharedContext ctx{};
  float v[9];
  for (int i = 0; i < 3; ++i) {
    ctx.origin[i] = from_bits(r.ray[i]);
    ctx.direction[i] = from_bits(r.ray[3 + i]);
    ctx.reciprocal[i] = from_bits(r.ray[6 + i]);
  }
  for (int i = 0; i < 9; ++i) v[i] = from_bits(r.data[i]);
  const auto h =
      triangle_shared(v, ctx, from_bits(r.data[9]), from_bits(r.data[10]), 0);
  response out{};
  out.tag = r.tag;
  out.ray_tag = r.ray_tag;
  out.status = h.pe_status;
  out.hit = h.status == 1;
  if (out.hit) {
    out.data[0] = to_bits(h.t);
    out.data[1] = to_bits(h.u);
    out.data[2] = to_bits(h.v);
    out.data[3] = h.front;
  }
  return out;
}
}  // namespace custom_compute
}  // namespace rtcore
