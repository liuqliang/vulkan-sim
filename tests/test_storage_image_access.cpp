#include "../src/cuda-sim/storage_image_access.h"
#include <cassert>
#include <limits>
#include <vector>
int main() {
  using namespace storage_image;
  uint64_t a=0;
  // Non-square image, padded rows, nonzero level offset and bound device base.
  assert(address(0x1000,2048,128,320,19,3,18,2,16,&a));
  assert(a==0x1420); // 0x1000 + 128 + 640 + 288
  assert(!address(0x1000,2048,128,320,19,3,19,2,16,&a));
  assert(!address(0x1000,2048,128,320,19,3,-1,0,16,&a));
  assert(!address(0x1000,2048,128,320,19,3,0,3,16,&a));
  assert(!address(0,1023,128,320,19,3,18,2,16,&a));
  assert(!address(UINT64_MAX-2,16,0,16,1,1,0,0,16,&a));
  assert(!address(0,UINT64_MAX,0,UINT64_MAX,1,3,0,2,4,&a));
  assert(!address(0,100,0,1,19,1,0,0,4,&a));
  assert(address(0x1000,384,0,128,19,3,18,2,4,&a));
  assert(a==0x1148);
  unsigned char raw[17]={}; float decoded[4]={};
  const float f[4]={-1.25f,0.375f,1024.5f,1.0f};
  encode(format::rgba32f,f,raw+1);decode(format::rgba32f,raw+1,decoded);
  assert(!std::memcmp(f,decoded,sizeof(f)));
  const float colors[4]={1.0f,0.5f,0.0f,0.25f};
  encode(format::rgba8,colors,raw);
  const unsigned char rgba[4]={255,128,0,64};assert(!std::memcmp(raw,rgba,4));
  encode(format::bgra8,colors,raw);
  const unsigned char bgra[4]={0,128,255,64};assert(!std::memcmp(raw,bgra,4));
  decode(format::bgra8,bgra,decoded);
  assert(decoded[0]==1 && decoded[1]==128/255.0f && decoded[2]==0 && decoded[3]==64/255.0f);
  const float clipped[4]={-1,2,std::numeric_limits<float>::quiet_NaN(),1};
  encode(format::rgba8,clipped,raw);
  assert(raw[0]==0 && raw[1]==255 && raw[2]==0 && raw[3]==255);
  // Repeated writes update only the addressed pixel, preserving padded neighbors.
  std::vector<unsigned char> memory(384,0xa5);
  assert(address(0,384,0,128,19,3,18,2,4,&a));
  encode(format::rgba8,colors,memory.data()+a);
  decode(format::rgba8,memory.data()+a,decoded);
  assert(decoded[0]==1 && memory[a-1]==0xa5 && memory[a+4]==0xa5);
}
