#include <stdint.h>

// Keep sixty-four independent accumulators live across the loop. All indexes
// are compile-time unrolled, avoiding an unmodeled local-memory array.
extern "C" __global__ void mixed_compute_probe(uint32_t *output,
                                                 uint32_t iterations) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t value = index;
  uint32_t registers[64];
#pragma unroll
  for (unsigned k = 0; k < 64; ++k) registers[k] = index + k + 1;
  for (uint32_t i = 0; i < iterations; ++i) {
    value = (value + index) ^ 0x9e3779b9u;
#pragma unroll
    for (unsigned k = 0; k < 64; ++k)
      registers[k] = (registers[k] + value) ^ k;
  }
#pragma unroll
  for (unsigned k = 0; k < 64; ++k) value ^= registers[k];
  output[index] = value;
}
