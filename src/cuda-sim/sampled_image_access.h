// Explicit-LOD sampling of NVK simulator views. The callback reads one
// distinct texel and registers that same address for the timing request.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vulkan/vulkan_core.h>
#include "gpu_descriptor_table.h"

namespace sampled_image {
using color = std::array<float, 4>;
using record = gpu_descriptor::record;

inline bool level(record &r, unsigned mip, unsigned layer) {
    if (mip >= r.view.levels || layer >= r.view.layers ||
        (layer && r.view.layer_stride > (UINT64_MAX - r.offset) / layer)) return false;
    r.offset += layer * r.view.layer_stride;
    for (unsigned i = 0; i < mip; ++i) {
        if (!r.height || r.row_stride > (UINT64_MAX - r.offset) / r.height) return false;
        r.offset += r.row_stride * r.height;
        r.width = std::max(1u, r.width >> 1);
        r.height = std::max(1u, r.height >> 1);
        // Match the driver's 64-byte row alignment, including odd widths.
        uint64_t bytes = storage_image::bytes(static_cast<storage_image::format>(r.format));
        r.row_stride = (r.width * bytes + 63) & ~uint64_t(63);
    }
    return true;
}

struct face_uv { unsigned face; double u, v; };

inline face_uv project(double x, double y, double z) {
    double ax = std::abs(x), ay = std::abs(y), az = std::abs(z);
    if (az >= ax && az >= ay)
        return {z >= 0 ? 4u : 5u, 0.5 + 0.5*(z >= 0 ? x : -x)/az, 0.5 - 0.5*y/az};
    if (ay >= ax)
        return {y >= 0 ? 2u : 3u, 0.5 + 0.5*x/ay, 0.5 + 0.5*(y >= 0 ? z : -z)/ay};
    return {x >= 0 ? 0u : 1u, 0.5 + 0.5*(x >= 0 ? -z : z)/ax, 0.5 - 0.5*y/ax};
}

inline face_uv adjacent(unsigned face, double u, double v) {
    switch (face) {
    case 0: return project(1, -v, -u);
    case 1: return project(-1, -v, u);
    case 2: return project(u, 1, v);
    case 3: return project(u, -1, -v);
    case 4: return project(u, -v, 1);
    default: return project(-u, -v, -1);
    }
}

inline double wrap(double u, unsigned mode) {
    if (mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
        return std::max(0.0, std::min(1.0, u));
    if (mode == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT)
        return 1.0 - std::abs(1.0 - (u - 2.0 * std::floor(u / 2.0)));
    return u - std::floor(u);
}
inline int index(int i, unsigned n, unsigned mode) {
    if (mode == VK_SAMPLER_ADDRESS_MODE_REPEAT) return (i + int(n)) % int(n);
    return std::max(0, std::min(i, int(n) - 1));
}

template<class Read>
color sample(const record &view, float x, float y, float z, float lod, Read read) {
    const auto &info = view.view;
    const bool cube = info.flags & VSIM_VIEW_CUBE;
    if (!info.levels || !info.layers || !view.width || !view.height ||
        !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(lod) ||
        (cube && (info.layers != 6 || view.width != view.height || (!x && !y && !z)))) abort();

    const float lambda = std::max(info.min_lod, std::min(info.max_lod, lod));
    const bool linear = (view.sampler >> (lambda > 0 ? 1 : 0)) & 1;
    const float d = std::max(0.f, std::min(float(info.levels - 1), lambda));
    const bool trilinear = info.flags & VSIM_MIP_LINEAR;
    const unsigned first = trilinear ? std::floor(d) : std::ceil(d + 0.5) - 1;
    const float fraction = trilinear ? d - first : 0.f;
    const unsigned um = cube ? 2u : (view.sampler >> 2) & 3;
    const unsigned vm = cube ? 2u : (view.sampler >> 4) & 3;
    face_uv uv{0, wrap(x, um), wrap(y, vm)};
    if (cube) uv = project(x, y, z);
    else if (info.flags & VSIM_VIEW_ARRAY)
        uv.face = std::max(0.0, std::min(double(info.layers - 1), std::floor(double(z) + 0.5)));

    uint64_t addresses[8];
    color cache[8];
    unsigned count = 0;
    color result{};
    for (unsigned m = 0; m <= unsigned(fraction > 0); ++m) {
        record r = view;
        if (!level(r, first + m, uv.face)) abort();
        auto fetch = [&](int a, int b) -> color {
            record selected = r;
            if (cube && linear && (unsigned(a) >= r.width || unsigned(b) >= r.height)) {
                face_uv other = adjacent(uv.face, (2.0*a + 1)/r.width - 1,
                                         (2.0*b + 1)/r.height - 1);
                selected = view;
                if (!level(selected, first + m, other.face)) abort();
                a = std::floor(other.u * r.width);
                b = std::floor(other.v * r.height);
            }
            uint64_t address;
            if (!gpu_descriptor::address(selected, index(a, r.width, um), index(b, r.height, vm),
                                         &address)) abort();
            for (unsigned k = 0; k < count; ++k)
                if (addresses[k] == address) return cache[k];
            if (count == 8) abort();
            addresses[count] = address;
            cache[count] = read(address);
            return cache[count++];
        };
        const double sx = uv.u*r.width - (linear ? 0.5 : 0.0);
        const double sy = uv.v*r.height - (linear ? 0.5 : 0.0);
        const int ix = std::floor(sx), iy = std::floor(sy);
        const float fx = sx-ix, fy = sy-iy;
        color plane{};
        for (unsigned j = 0; j <= unsigned(linear); ++j) {
            for (unsigned i = 0; i <= unsigned(linear); ++i) {
                const int a = ix+i, b = iy+j;
                color tap;
                if (cube && linear && unsigned(a) >= r.width && unsigned(b) >= r.height) {
                    // The diagonal of a cube corner shares the three adjacent texels.
                    const int ca = index(a, r.width, um), cb = index(b, r.height, vm);
                    const color p = fetch(ca, cb), q = fetch(a, cb), s = fetch(ca, b);
                    for (int k = 0; k < 4; ++k) tap[k] = (p[k]+q[k]+s[k])/3;
                } else tap = fetch(a, b);
                const float weight = (i ? fx : 1-fx) * (j ? fy : 1-fy);
                for (int k = 0; k < 4; ++k) {
                    if (!linear) plane[k] = tap[k];
                    else if (weight) plane[k] += tap[k]*weight;
                }
            }
        }
        for (int k = 0; k < 4; ++k)
            result[k] = m ? result[k]*(1-fraction) + plane[k]*fraction : plane[k];
    }
    return result;
}
} // namespace sampled_image
