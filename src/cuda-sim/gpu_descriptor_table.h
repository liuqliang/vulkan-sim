#ifndef GPU_DESCRIPTOR_TABLE_H
#define GPU_DESCRIPTOR_TABLE_H
#include <cstdint>
#include <cstring>
#include "storage_image_access.h"
#include "vsim_driver.h"
namespace gpu_descriptor {
constexpr unsigned stride=VSIM_DESCRIPTOR_STRIDE, bindings=VSIM_BINDINGS, table_bytes=stride*bindings;
enum kind : uint32_t { invalid=0, buffer=1, storage=2, sampled=3, acceleration_structure=4 };
// H wire layout, independent of host pointers/Mesa objects/C++ padding.
struct record {
 uint64_t base=0, size=0, offset=0, row_stride=0;
 uint32_t width=0,height=0,format=0,type=0,sampler=0;
 vsim_sampled_info view = {};
};
inline void encode(const record &r, uint8_t *p, unsigned binding = 0) {
 // The final 24 bytes are type-specific. Keep all unused fields zero.
 uint64_t words[stride / 8]={r.base,r.offset,r.row_stride,
    uint64_t(r.width)|(uint64_t(r.height)<<32),uint64_t(r.format)|(uint64_t(r.sampler)<<8)|(uint64_t(r.type)<<32)};
 if (r.type == buffer && binding < VSIM_PUSH_BASE)
    words[VSIM_BUFFER_RANGE_OFFSET / 8] = r.size;
 if (r.type == sampled) {
    words[5] = r.view.layer_stride;
    words[6] = r.view.layers | (uint64_t(r.view.levels) << 32) |
               (uint64_t(r.view.flags) << 48);
    uint32_t lo, hi;
    std::memcpy(&lo, &r.view.min_lod, 4);
    std::memcpy(&hi, &r.view.max_lod, 4);
    words[7] = lo | (uint64_t(hi) << 32);
 }
 for(unsigned i=0;i<8;++i)for(unsigned b=0;b<8;++b)p[8*i+b]=uint8_t(words[i]>>(8*b));
}
// Storage images use five words. Sampled views can carry all eight.
template <unsigned N> inline record decode(const uint64_t (&w)[N]) {
 static_assert(N >= 5, "truncated GPU descriptor");
 record r;r.base=w[0];r.size=UINT64_MAX;r.offset=w[1];r.row_stride=w[2];
 r.width=uint32_t(w[3]);r.height=uint32_t(w[3]>>32);r.format=uint32_t(w[4])&255;r.sampler=uint32_t(w[4])>>8;r.type=uint32_t(w[4]>>32);
 if (N > VSIM_BUFFER_RANGE_OFFSET / 8 && r.type == buffer)
    r.size = w[VSIM_BUFFER_RANGE_OFFSET / 8];
 if (N >= 8 && r.type == sampled) {
    r.view.layer_stride = w[5];
    r.view.layers = uint32_t(w[6]);
    r.view.levels = uint16_t(w[6] >> 32);
    r.view.flags = uint16_t(w[6] >> 48);
    uint32_t lo = uint32_t(w[7]), hi = uint32_t(w[7] >> 32);
    std::memcpy(&r.view.min_lod, &lo, 4);
    std::memcpy(&r.view.max_lod, &hi, 4);
 }
 return r;
}
inline bool address(const record &r,int32_t x,int32_t y,uint64_t *out) {
 if((r.type!=storage&&r.type!=sampled)||r.format>2)return false;
 return storage_image::address(r.base,r.size,r.offset,r.row_stride,r.width,r.height,x,y,
    storage_image::bytes(static_cast<storage_image::format>(r.format)),out);
}
}
#endif
