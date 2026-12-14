// Mixed dependent chain and excluded opcode forms, for the PTX timing model.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

#define CHECK(x) do { if ((x) != cudaSuccess) return 2; } while (0)

extern "C" __global__ void transitions(uint32_t *out) {
  unsigned i = threadIdx.x, x = i;
  // Same-kind and crossing edges in both directions. Use the same destination.
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    asm volatile("mad.lo.u32 %0, %0, 3, 1;" : "+r"(x));
    asm volatile("mad.lo.s32 %0, %0, 5, 7;" : "+r"(x));
    asm volatile("add.u32 %0, %0, 2;" : "+r"(x));
    asm volatile("add.u32 %0, %0, 3;" : "+r"(x));
  }
  out[i] = x;
}
extern "C" __global__ void exclusions(uint32_t *out) {
  unsigned i = threadIdx.x, x = i, hi;
  unsigned long long wide;
  asm volatile("{ .reg .pred p; setp.lt.u32 p, %0, 16; "
               "@p mad.lo.u32 %0, %0, 3, 1; }" : "+r"(x));
  asm volatile("mad.hi.u32 %0, %1, 0x80000000, 9;" : "=r"(hi) : "r"(x));
  asm volatile("mad.wide.u32 %0, %1, 11, 13;" : "=l"(wide) : "r"(x));
  out[i] = x ^ hi ^ unsigned(wide);
  unsigned a = 0xffffffe0u + i;
  asm volatile("mad.wide.u32 %0, %1, 0x80000001, 17;" : "=l"(wide) : "r"(a));
  out[32+i] = wide >> 32;
  out[64+i] = unsigned(wide);
  asm volatile("mad.hi.s32 %0, %1, 0x70000001, 11;" : "=r"(hi) : "r"(a));
  out[96+i] = hi;
  asm volatile("mad.wide.s32 %0, %1, 0x70000001, 11;" : "=l"(wide) : "r"(a));
  out[128+i] = wide >> 32;
  out[160+i] = unsigned(wide);
}
int main() {
  uint32_t *d, h[192];
  CHECK(cudaMalloc(&d, sizeof h));
  for (int k=0; k<2; ++k) {
    if (!k) transitions<<<1,32>>>(d);
    else exclusions<<<1,32>>>(d);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h, d, k ? sizeof h : 32*sizeof(*h), cudaMemcpyDeviceToHost));
    for (unsigned i=0;i<32;++i) {
      unsigned v=i;
      if (!k) {
        for(int j=0;j<3;++j) v=(3*v+1)*5+7+2+3;
      } else {
        if (i<16) v=3*i+1;
        v=v ^ (v/2+9) ^ (v*11+13);
        uint64_t u=uint64_t(0xffffffe0u+i)*0x80000001u+17;
        uint64_t s=uint64_t((int64_t(i)-32)*0x70000001LL);
        if (h[32+i]!=(u>>32) || h[64+i]!=unsigned(u) ||
            h[96+i]!=unsigned((s>>32)+11) || h[128+i]!=((s+11)>>32) ||
            h[160+i]!=unsigned(s+11)) {
          printf("wide/high mismatch lane=%u\n",i);
          return 4;
        }
      }
      if (h[i]!=v) {
        printf("mismatch case=%d lane=%u actual=%u expected=%u\n",k,i,h[i],v);
        return 3;
      }
    }
    printf("INTEGER_OK case=%d lanes=32\n",k);
  }
  return 0;
}
