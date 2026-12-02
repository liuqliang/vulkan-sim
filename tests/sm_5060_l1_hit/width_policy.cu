#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>
using U = unsigned long long;
__host__ __device__ U value(unsigned idx) {
  return (0xdadb5323ull << 32) + idx * 102ul + 42;
}
#define READ(ld) asm volatile(ld " %0,[%1];" : "=l"(x) : "l"(p) : "memory")
template <int policy> __device__ __forceinline__ U load(const U *p) {
  U x = 0;
  if (policy == 0) {
    READ("ld.global.ca.u64");
  }
  if (policy == 1) {
    READ("ld.global.cs.u64");
  }
  if (policy == 2) {
    READ("ld.global.nc.u64");
  }
  if (policy == 3) {
    READ("ld.global.cg.u64");
  }
  return x;
}
template <int policy> __global__ void run(const U *p, U *out) {
  unsigned lane = threadIdx.x, hot = lane * 16, cold = (lane + 32) * 16;
  U warm = load<0>(p + hot);
  __syncthreads();
  unsigned i = (lane & 1) ? cold : hot;
  U first = load<policy>(p + i + (warm & 1u));
  U again = load<policy>(p + i + (first & 1u));
  out[lane] = again;
}
__global__ void vectorcheck(const U *p, U *out) {
  unsigned lane = threadIdx.x, hot = lane * 16, cold = (lane + 32) * 16;
  U warm = load<0>(p + hot);
  __syncthreads();
  unsigned i = (lane & 1) ? cold : hot, lo, hi;
  asm volatile("ld.global.ca.v2.u32 {%0,%1},[%2];"
               : "=r"(lo), "=r"(hi)
               : "l"(p + i + (warm & 1u))
               : "memory");
  asm volatile("ld.global.ca.v2.u32 {%0,%1},[%2];"
               : "=r"(lo), "=r"(hi)
               : "l"(p + i + (lo & 1u))
               : "memory");
  unsigned *o = (unsigned *)(out + lane);
  asm volatile("st.global.u32 [%0],%1;" ::"l"(o), "r"(lo) : "memory");
  asm volatile("st.global.u32 [%0],%1;" ::"l"(o + 1), "r"(hi) : "memory");
}
#define CK(e)                                                                  \
  if ((e) != cudaSuccess)                                                      \
  return __LINE__
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  unsigned kind = atoi(argv[1]);
  if (kind > 4)
    return 1;
  std::vector<U> host(1024);
  for (unsigned i = 0; i < 1024; i++)
    host[i] = value(i);
  U *d, *o;
  CK(cudaMalloc(&d, 8192));
  CK(cudaMalloc(&o, 256));
  CK(cudaMemcpy(d, host.data(), 8192, cudaMemcpyHostToDevice));
  if (kind == 0)
    run<0><<<1, 32>>>(d, o);
  if (kind == 1)
    run<1><<<1, 32>>>(d, o);
  if (kind == 2)
    run<2><<<1, 32>>>(d, o);
  if (kind == 3)
    run<3><<<1, 32>>>(d, o);
  if (kind == 4)
    vectorcheck<<<1, 32>>>(d, o);
  U got[32];
  CK(cudaMemcpy(got, o, 256, cudaMemcpyDeviceToHost));
  for (unsigned lane = 0; lane < 32; lane++) {
    U expected = value(((lane & 1) ? 32 + lane : lane) * 16);
    if (got[lane] != expected) {
      std::fprintf(stderr, "mismatch lane=%u want=%llx got=%llx\n", lane,
                   expected, got[lane]);
      return 5;
    }
  }
  printf("U64_POLICY_OK %u\n", kind);
  return 0;
}
