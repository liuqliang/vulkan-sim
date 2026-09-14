#include <stdint.h>

// Each lane owns one output word. Volatile accesses force a global load and
// store every iteration without introducing cross-lane races.
extern "C" __global__ void mixed_compute_probe(uint32_t *output,
                                                 uint32_t iterations) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  volatile uint32_t *slot = output + index;
  *slot = index;
  for (uint32_t i = 0; i < iterations; ++i) {
    const uint32_t value = *slot;
    *slot = (value + index) ^ 0x9e3779b9u;
  }
}
