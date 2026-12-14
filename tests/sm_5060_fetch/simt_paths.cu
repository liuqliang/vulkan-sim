// Keep both legs as actual branches in the PTX consumed by the simulator.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void nested(unsigned *out) {
  unsigned x = threadIdx.x;
  if (!(x & 1)) {
    if (x & 2) asm volatile("add.u32 %0, %0, 200;" : "+r"(x));
    else asm volatile("add.u32 %0, %0, 100;" : "+r"(x));
    asm volatile("mul.lo.u32 %0, %0, 5;" : "+r"(x));
  } else asm volatile("add.u32 %0, %0, 300;" : "+r"(x));
  out[threadIdx.x] = x+1;
}

__global__ void shared_join(unsigned *out) {
  unsigned x = threadIdx.x;
  if (x & 1) asm volatile("add.u32 %0, %0, 300;" : "+r"(x));
  else if (x & 2) asm volatile("add.u32 %0, %0, 200;" : "+r"(x));
  else asm volatile("add.u32 %0, %0, 100;" : "+r"(x));
  out[threadIdx.x] = x+1;
}

__global__ void early_exit(unsigned *out) {
  unsigned x = threadIdx.x;
  if ((x & 3) == 3) {
    out[x] = 99;
    asm volatile("exit;" ::: "memory");
  }
  unsigned y = x;
  if (x & 1) asm volatile("mad.lo.u32 %0, %0, 3, 7;" : "+r"(y));
  else asm volatile("add.u32 %0, %0, 8;" : "+r"(y));
  if (x & 2) asm volatile("add.u32 %0, %0, 17;" : "+r"(y));
  out[x] = y;
}

#define CHECK(e) do { if ((e) != cudaSuccess) return 2; } while (0)
int main() {
  unsigned *dst, data[63];
  CHECK(cudaMalloc(&dst, sizeof(data)));
  for (unsigned test=0; test<3; ++test) {
    CHECK(cudaMemset(dst, 0xff, sizeof(data)));
    if (!test) nested<<<1,63>>>(dst);
    if (test == 1) shared_join<<<1,63>>>(dst);
    if (test == 2) early_exit<<<1,63>>>(dst);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(data, dst, sizeof(data), cudaMemcpyDeviceToHost));
    for (unsigned x=0; x<63; ++x) {
      unsigned want = (x & 1) ? x+300 : (x+((x & 2) ? 200 : 100))*(test ? 1 : 5);
      ++want;
      if (test == 2)
        want = (x%4 == 3) ? 99 : ((x & 1) ? 3*x+7 : x+8) + ((x & 2) ? 17 : 0);
      if (want != data[x]) {
        std::fprintf(stderr,"path test=%u tid=%u expected=%u actual=%u\n",test,x,want,data[x]);
        return 1;
      }
    }
    printf("PASS path test=%u lanes=63\n",test);
  }
  CHECK(cudaFree(dst));
}
