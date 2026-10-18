#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                  \
  do {                                                                    \
    cudaError_t error__ = (call);                                         \
    if (error__ != cudaSuccess) {                                         \
      std::fprintf(stderr, "%s:%d: CUDA error: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(error__));                          \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

texture<uint32_t, cudaTextureType1D, cudaReadModeElementType> texture_data;

constexpr uint64_t simulated_device_base = 0xc0000000ULL;

#ifdef TEXTURE_PROBE_SAME_LINE
#define TEXTURE_PROBE_TARGET_LINE(line) 1U
#else
#define TEXTURE_PROBE_TARGET_LINE(line) ((line) + 1U)
#endif

template <uint32_t Line>
__global__ void texture_probe_once() {
  constexpr uint32_t line_words = 128 / sizeof(uint32_t);
  const uint32_t index = TEXTURE_PROBE_TARGET_LINE(Line) * line_words;
  const uint32_t result = tex1Dfetch(texture_data, static_cast<int>(index));
  const uint64_t output_address = simulated_device_base;
  asm volatile("st.global.u32 [%0], %1;" : : "l"(output_address), "r"(result));
}

template <uint32_t Line>
__global__ void global_probe_once() {
  const uint64_t address =
      simulated_device_base + TEXTURE_PROBE_TARGET_LINE(Line) * 128ULL;
  uint64_t result;
  asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(result) : "l"(address));
  const uint64_t first_address = simulated_device_base;
  asm volatile("st.global.u64 [%0], %1;" : : "l"(first_address), "l"(result));
}

template <uint32_t Line>
__global__ void warm_l2_once() {
  const uint64_t address =
      simulated_device_base + TEXTURE_PROBE_TARGET_LINE(Line) * 128ULL;
  uint64_t result;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(result) : "l"(address));
  const uint64_t output_address = simulated_device_base;
  asm volatile("st.global.u64 [%0], %1;" : : "l"(output_address), "l"(result));
}

template <uint32_t Line, uint32_t Count>
struct probe_series {
  static void launch(bool texture) {
    // The common .cg kernel brings the target line into L2 while bypassing
    // L1D. The default build selects a different line for each measurement and
    // therefore measures L1 miss/L2 hit. TEXTURE_PROBE_SAME_LINE repeatedly
    // selects one line so measurements after the first one are private-L1 hits.
    warm_l2_once<Line><<<1, 1>>>();
    if (texture)
      texture_probe_once<Line><<<1, 1>>>();
    else
      global_probe_once<Line><<<1, 1>>>();
    probe_series<Line + 1, Count>::launch(texture);
  }
};

template <uint32_t Count>
struct probe_series<Count, Count> {
  static void launch(bool) {}
};

template <uint32_t Probes>
static void launch_probe(bool texture) {
  probe_series<0, Probes>::launch(texture);
}

static void run(bool texture, uint32_t probes) {
  switch (probes) {
    case 1:
      launch_probe<1>(texture);
      break;
    case 8:
      launch_probe<8>(texture);
      break;
    case 16:
      launch_probe<16>(texture);
      break;
    case 32:
      launch_probe<32>(texture);
      break;
    case 64:
      launch_probe<64>(texture);
      break;
    default:
      std::fprintf(stderr, "probes must be one of 1, 8, 16, 32, or 64\n");
      std::exit(2);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
}

int main(int argc, char **argv) {
  const bool texture = argc > 1 && std::string(argv[1]) == "texture";
  const bool global = argc > 1 && std::string(argv[1]) == "global";
  const uint32_t probes = argc > 2 ? std::strtoul(argv[2], nullptr, 0) : 32;
  if ((!texture && !global) || probes == 0) {
    std::fprintf(stderr, "usage: %s <global|texture> [probes]\n", argv[0]);
    return 2;
  }

  constexpr size_t line_bytes = 128;
  const size_t bytes = static_cast<size_t>(probes + 1) * line_bytes;
  void *device = nullptr;
  CUDA_CHECK(cudaMalloc(&device, bytes));
  if (reinterpret_cast<uint64_t>(device) != simulated_device_base) {
    std::fprintf(stderr, "expected simulated allocation base 0x%llx, got %p\n",
                 static_cast<unsigned long long>(simulated_device_base),
                 device);
    return 3;
  }

  if (texture) {
    constexpr uint32_t stride_words = line_bytes / sizeof(uint32_t);
    std::vector<uint32_t> host(bytes / sizeof(uint32_t), 1);
    for (uint32_t i = 0; i <= probes; ++i)
      host[static_cast<size_t>(i) * stride_words] =
          ((i + 1) % probes) * stride_words;
    CUDA_CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
    const cudaChannelFormatDesc channel = cudaCreateChannelDesc<uint32_t>();
    CUDA_CHECK(cudaBindTexture(nullptr, texture_data, device, channel, bytes));
  } else {
    constexpr uint32_t stride_words = line_bytes / sizeof(uint64_t);
    std::vector<uint64_t> host(bytes / sizeof(uint64_t), 1);
    const uint64_t base = reinterpret_cast<uint64_t>(device);
    for (uint32_t i = 0; i <= probes; ++i)
      host[static_cast<size_t>(i) * stride_words] =
          base + static_cast<uint64_t>((i + 1) % probes) * line_bytes;
    CUDA_CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
  }

  run(texture, probes);

  uint64_t result = 0;
  CUDA_CHECK(
      cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost));
  std::printf("mode=%s probes=%u final_value=0x%llx\n",
              texture ? "texture" : "global", probes,
              static_cast<unsigned long long>(result));

  if (texture) CUDA_CHECK(cudaUnbindTexture(texture_data));
  CUDA_CHECK(cudaFree(device));
  return 0;
}
