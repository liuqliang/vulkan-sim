#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>


static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure %d\n", int(status)); std::exit(2);
  }
}
__constant__ unsigned constant_values[32] = {
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
  17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
};
// Ordinary global loads/stores only: no Vulkan, RT instruction or adapter.
// Volatile preserves the same-thread store/load and repeated write sequences.
__global__ void exercise(const unsigned *in, unsigned *out,
                         volatile unsigned *scratch, unsigned n, unsigned stride) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const unsigned j = (i * stride) & (n - 1);
  const unsigned a = in[j];
  scratch[i] = a ^ (i * 17u);
  const unsigned b = scratch[i];
  scratch[i] = b + 0x1020304u;
  const unsigned c = scratch[i];
  out[i] = c ^ in[(j + 7) & (n - 1)] ^ constant_values[j & 31];
}

int main(int argc, char **argv) {
  const bool corrupt = argc == 2;
  if (argc > 2 || (corrupt && argv[1][0] != 'x')) return 2;
  const unsigned n = 512;
  std::vector<unsigned> in(n), out(n), scratch(n);
  for (unsigned i = 0; i < n; ++i) in[i] = i * 12347u + 0x76543210u;
  unsigned *dev_in = nullptr, *dev_out = nullptr, *dev_scratch = nullptr;
  check(cudaMalloc(&dev_in, n * sizeof(unsigned)));
  check(cudaMalloc(&dev_out, n * sizeof(unsigned)));
  check(cudaMalloc(&dev_scratch, n * sizeof(unsigned)));
  check(cudaMemcpy(dev_in, in.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice));
  uint64_t hash = 1469598103934665603ull;
  const unsigned strides[] = {1, 9, 65};
  for (unsigned stride : strides) {
    exercise<<<8, 64>>>(dev_in, dev_out, dev_scratch, n, stride);
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(out.data(), dev_out, n * sizeof(unsigned), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(scratch.data(), dev_scratch, n * sizeof(unsigned), cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < n; ++i) {
      const unsigned j = (i * stride) & (n - 1);
      const unsigned stored = (in[j] ^ (i * 17u)) + 0x1020304u;
      const unsigned expected = (stored ^ in[(j + 7) & (n - 1)] ^ ((j & 31) + 1)) ^ unsigned(corrupt && i == 0);
      if (scratch[i] != stored || out[i] != expected) {
        std::fprintf(stderr, "LSU_ORACLE_FAIL stride=%u lane=%u stored=%u expected_stored=%u result=%u expected=%u\n",
                     stride, i, scratch[i], stored, out[i], expected);
        return 3;
      }
      hash = (hash ^ out[i]) * 1099511628211ull;
      hash = (hash ^ scratch[i]) * 1099511628211ull;
    }
    std::printf("LSU_ORACLE_PASS stride=%u threads=%u\n", stride, n);
  }
  check(cudaFree(dev_in)); check(cudaFree(dev_out)); check(cudaFree(dev_scratch));
  std::printf("LSU_FINAL_PASS kernels=3 threads=1536 output_hash=%llu\n",
              static_cast<unsigned long long>(hash));
}
