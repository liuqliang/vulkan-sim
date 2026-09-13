#include <stdint.h>

// Independent ALU/SM workload. Each thread writes one deterministic result;
// the timing probe validates the entire output after both streams retire.
extern "C" __global__ void mixed_compute_probe(uint32_t *output,
                                                 uint32_t iterations) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t value = index;
  for (uint32_t i = 0; i < iterations; ++i)
    value = (value + index) ^ 0x9e3779b9u;
  output[index] = value;
}
