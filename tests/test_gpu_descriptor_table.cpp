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
 for(unsigned i=48;i<64;++i)assert(bytes[i]==0);
}
