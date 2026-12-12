#ifndef GPU_DESCRIPTOR_TABLE_H
#define GPU_DESCRIPTOR_TABLE_H
#include <cstdint>
#include <cstring>
#include "storage_image_access.h"
namespace gpu_descriptor {
constexpr unsigned stride=64, bindings=32, table_bytes=stride*bindings;
enum kind : uint32_t { invalid=0, buffer=1, storage=2, sampled=3, acceleration_structure=4 };
// H wire layout, independent of host pointers/Mesa objects/C++ padding.
struct record {
 uint64_t base=0, size=0, offset=0, row_stride=0; // size is launch-time V only; not serialized/read by hardware.
 uint32_t width=0,height=0,format=0,type=0,sampler=0;
};
inline void encode(const record &r, uint8_t *p) {
 const uint64_t words[]={r.base,r.offset,r.row_stride,
    uint64_t(r.width)|(uint64_t(r.height)<<32),uint64_t(r.format)|(uint64_t(r.sampler)<<8)|(uint64_t(r.type)<<32),0,0,0};
 for(unsigned i=0;i<8;++i)for(unsigned b=0;b<8;++b)p[8*i+b]=uint8_t(words[i]>>(8*b));
}
inline record decode(const uint64_t *w) {
 record r;r.base=w[0];r.size=UINT64_MAX;r.offset=w[1];r.row_stride=w[2];
 r.width=uint32_t(w[3]);r.height=uint32_t(w[3]>>32);r.format=uint32_t(w[4])&255;r.sampler=uint32_t(w[4])>>8;r.type=uint32_t(w[4]>>32);return r;
}
inline bool address(const record &r,int32_t x,int32_t y,uint64_t *out) {
 if((r.type!=storage&&r.type!=sampled)||r.format>2)return false;
 return storage_image::address(r.base,r.size,r.offset,r.row_stride,r.width,r.height,x,y,
    storage_image::bytes(static_cast<storage_image::format>(r.format)),out);
}
}
#endif
