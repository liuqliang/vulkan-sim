// CUDA 11.8 compute_75 PTX input to Vulkan-Sim.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

__global__ void rounding(float a, float c, float scale, float bias, unsigned *out) {
  float rn, mad, ftz, sat, rz, chain, split;
  asm volatile("fma.rn.f32 %0,%1,%1,%2;" : "=f"(rn) : "f"(a), "f"(c));
  asm volatile("mad.rn.f32 %0,%1,%1,%2;" : "=f"(mad) : "f"(a), "f"(c));
  asm volatile("fma.rn.ftz.f32 %0,%1,%1,%2;" : "=f"(ftz) : "f"(a), "f"(c));
  asm volatile("fma.rn.sat.f32 %0,%1,%1,%2;" : "=f"(sat) : "f"(a), "f"(c));
  asm volatile("fma.rz.f32 %0,%1,%1,%2;" : "=f"(rz) : "f"(a), "f"(c));
  asm volatile("{ .reg .f32 product;\n\t"
               "mul.rn.f32 product,%1,%1;\n\t"
               "add.rn.f32 %0,product,%2; }" : "=f"(split) : "f"(a), "f"(c));
  // Reuse one destination so the scoreboard must preserve the younger writer
  // when the preceding FFMA commits. Each step consumes the previous result.
  asm volatile("{ .reg .f32 acc;\n\t"
               "fma.rn.f32 acc,%1,%1,%2;\n\t"
               "fma.rn.f32 acc,acc,%3,%4;\n\t"
               "fma.rn.f32 acc,acc,%3,%4;\n\t"
               "mov.f32 %0,acc; }" : "=f"(chain)
               : "f"(a), "f"(c), "f"(scale), "f"(bias));
  const unsigned lane = threadIdx.x;
  out[5*lane] = __float_as_uint(rn);
  out[5*lane+1] = __float_as_uint(mad);
  out[5*lane+2] = __float_as_uint(ftz);
  out[5*lane+3] = __float_as_uint(sat);
  out[5*lane+4] = __float_as_uint(rz);
  out[5*32+lane] = __float_as_uint(chain);
  out[6*32+lane] = __float_as_uint(split);
}

int main() {
  unsigned *device, got[32*7];
  if (cudaMalloc(&device, sizeof got) != cudaSuccess) return 2;
  if (cudaMemset(device, 0xa5, sizeof got) != cudaSuccess) return 2;
  // (1 + 2^-23)^2 - (1 + 2^-22) is 2^-46 fused and zero after product rounding.
  const unsigned a_bits = 0x3f800001, c_bits = 0xbf800002;
  float a, c;
  std::memcpy(&a, &a_bits, 4);
  std::memcpy(&c, &c_bits, 4);
  rounding<<<1,32>>>(a, c, 2.0f, 0.0f, device);
  if (cudaMemcpy(got, device, sizeof got, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  // PTX ISA 9.7.3.7: MAD and FMA have identical single-rounding semantics
  // for sm_20 and later. The exact positive, normal result survives all
  // five variants independently of scheduler and scoreboard choices.
  constexpr unsigned want = 0x28800000;
  for (unsigned i = 0; i < 32*5; ++i) {
    if (got[i] != want) {
      std::fprintf(stderr, "lane %u opcode %u expected %08x got %08x\n", i/5, i%5, want, got[i]);
      return 1;
    }
  }
  constexpr unsigned expected_chain = 0x29800000;
  for (unsigned lane = 0; lane < 32; ++lane) {
    if (got[6*32+lane] != 0) {
      std::fprintf(stderr, "lane %u split multiply/add expected zero got %08x\n",
                   lane, got[6*32+lane]);
      return 1;
    }
    if (got[5*32+lane] != expected_chain) {
      std::fprintf(stderr, "lane %u chain expected %08x got %08x\n",
                   lane, expected_chain, got[5*32+lane]);
      return 1;
    }
  }
  std::printf("FFMA_ROUNDING_OK lanes=32 opcode_results=160 chain_results=32 rn=%08x chain=%08x split=%08x\n",
              got[0], got[5*32], got[6*32]);
  return 0;
}
