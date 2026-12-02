// CUDA 11.8 compute_75 PTX input to Vulkan-Sim. Host passes whether fused RN is enabled.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void rounding(float a, float c, unsigned *out) {
  float rn, mad, ftz, sat, rz;
  asm volatile("fma.rn.f32 %0,%1,%1,%2;" : "=f"(rn) : "f"(a), "f"(c));
  asm volatile("mad.rn.f32 %0,%1,%1,%2;" : "=f"(mad) : "f"(a), "f"(c));
  asm volatile("fma.rn.ftz.f32 %0,%1,%1,%2;" : "=f"(ftz) : "f"(a), "f"(c));
  asm volatile("fma.rn.sat.f32 %0,%1,%1,%2;" : "=f"(sat) : "f"(a), "f"(c));
  asm volatile("fma.rz.f32 %0,%1,%1,%2;" : "=f"(rz) : "f"(a), "f"(c));
  const unsigned lane = threadIdx.x;
  out[5*lane] = __float_as_uint(rn);
  out[5*lane+1] = __float_as_uint(mad);
  out[5*lane+2] = __float_as_uint(ftz);
  out[5*lane+3] = __float_as_uint(sat);
  out[5*lane+4] = __float_as_uint(rz);
}

int main(int argc, char **argv) {
  if (argc != 2 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) return 2;
  unsigned *device, got[32*5];
  if (cudaMalloc(&device, sizeof got) != cudaSuccess) return 2;
  // (1 + 2^-23)^2 - (1 + 2^-22) is 2^-46 fused and zero after product rounding.
  const unsigned a_bits = 0x3f800001, c_bits = 0xbf800002;
  float a, c;
  std::memcpy(&a, &a_bits, 4);
  std::memcpy(&c, &c_bits, 4);
  rounding<<<1,32>>>(a, c, device);
  if (cudaMemcpy(got, device, sizeof got, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  for (unsigned i = 0; i < 32*5; ++i) {
    const unsigned want = i % 5 == 0 && argv[1][0] == '1' ? 0x28800000 : 0;
    if (got[i] != want) {
      std::fprintf(stderr, "lane %u opcode %u expected %08x got %08x\n", i/5, i%5, want, got[i]);
      return 1;
    }
  }
  return 0;
}
