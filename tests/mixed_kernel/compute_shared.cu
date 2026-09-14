#include <stdint.h>

// 8 KiB static Shared per CTA, one barrier, and repeated Shared reads/writes.
// Each lane owns a distinct 64-word-spaced location, so the CPU oracle is
// identical to the ALU fixture despite the different storage path.
extern "C" __global__ void mixed_compute_probe(uint32_t *output,
                                                 uint32_t iterations) {
  __shared__ volatile uint32_t scratch[2048];
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t offset = threadIdx.x * 64;
  scratch[offset] = index;
  __syncthreads();
  for (uint32_t i = 0; i < iterations; ++i) {
    const uint32_t value = scratch[offset];
    scratch[offset] = (value + index) ^ 0x9e3779b9u;
  }
  output[index] = scratch[offset];
}
