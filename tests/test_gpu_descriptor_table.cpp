#include "../src/cuda-sim/gpu_descriptor_table.h"
#include <cassert>
#include <climits>
int main() {
 gpu_descriptor::record r;r.base=0x100000;r.size=4096;r.offset=128;r.row_stride=256;r.width=7;r.height=4;r.format=0;r.type=gpu_descriptor::storage;
 uint8_t bytes[64];gpu_descriptor::encode(r,bytes);uint64_t words[8]={};
 for(unsigned i=0;i<8;++i)for(unsigned b=0;b<8;++b)words[i]|=uint64_t(bytes[i*8+b])<<(8*b);
 auto decoded=gpu_descriptor::decode(words);uint64_t address=0;
 assert(gpu_descriptor::address(decoded,6,3,&address));assert(address==0x100000+128+768+96);
 assert(!gpu_descriptor::address(decoded,7,3,&address));assert(!gpu_descriptor::address(decoded,-1,0,&address));
 decoded.base=UINT64_MAX-16;assert(!gpu_descriptor::address(decoded,0,0,&address));
 decoded=r;decoded.type=0;assert(!gpu_descriptor::address(decoded,0,0,&address));
 decoded=r;decoded.format=3;assert(!gpu_descriptor::address(decoded,0,0,&address));
 static_assert(gpu_descriptor::stride == 64, "descriptor stride");
 for(unsigned i=40;i<64;++i)assert(bytes[i]==0);
 r.type = gpu_descriptor::buffer;
 r.size = UINT64_C(0x8877665544332211);
 gpu_descriptor::encode(r, bytes, VSIM_PUSH_BASE - 1);
 for(unsigned i=0;i<8;++i)assert(bytes[40+i]==uint8_t(r.size>>(8*i)));
 for(unsigned i=48;i<64;++i)assert(bytes[i]==0);
 for(unsigned i=0;i<8;++i){
   words[i]=0;
   for(unsigned b=0;b<8;++b)words[i]|=uint64_t(bytes[8*i+b])<<(8*b);
 }
 decoded = gpu_descriptor::decode(words);
 assert(decoded.size == r.size && decoded.base == r.base);
 for(unsigned binding=VSIM_PUSH_BASE;binding<=VSIM_RAYGEN_SLOT;++binding){
   gpu_descriptor::encode(r, bytes, binding);
   for(unsigned i=40;i<64;++i)assert(bytes[i]==0);
 }
 r.type = gpu_descriptor::sampled;
 gpu_descriptor::encode(r, bytes);
 for(unsigned i=40;i<64;++i)assert(bytes[i]==0);
 r.view = {UINT64_C(0x123456780), 6, 3, VSIM_VIEW_CUBE | VSIM_MIP_LINEAR, .25f, 1.75f};
 gpu_descriptor::encode(r, bytes);
 std::memcpy(words, bytes, 64);
 assert(words[5] == r.view.layer_stride && words[6] == UINT64_C(0x6000300000006));
 decoded = gpu_descriptor::decode(words);
 assert(decoded.view.layers == 6 && decoded.view.levels == 3 &&
        decoded.view.flags == r.view.flags && decoded.view.min_lod == .25f &&
        decoded.view.max_lod == 1.75f);
 r.type = gpu_descriptor::acceleration_structure;
 gpu_descriptor::encode(r, bytes);
 for(unsigned i=40;i<64;++i)assert(bytes[i]==0);
}
