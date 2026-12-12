#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

struct alignas(8) Root {
    uint32_t header[10];
    uint32_t *output;
    uint32_t a, b, c, padding;
};
static_assert(offsetof(Root, output) == 0x28 && sizeof(Root) == 64, "NVK push ABI");

// CUDA-Sim loads the PTX from the NVK compiler. The sentinel catches an
// accidentally executed host fixture fatbin.
extern "C" __global__ void nvk_compute(Root args) { *args.output = 0xdeadbeef; }

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "split")) return 1;
    const uint32_t cancellation = argc == 2 ? 0 : 0xa8800000;
    const uint32_t vectors[][4] = {
        {0x3f800001, 0x3f7ffffe, 0xbf800000, cancellation}, // fused cancellation
        {1, 0x7e800000, 0, 0},                            // flush input
        {0x80800000, 0x3f000000, 0x80000000, 0x80000000}, // flush result, keep sign
        {0x80000001, 0x40000000, 0x80000000, 0x80000000}, // negative input zero
        {0x3f800000, 0x40000000, 0x40400000, 0x40a00000},
    };
    Root root{};
    if (cudaMalloc(&root.output, 4) != cudaSuccess) return 1;
    for (const auto &v : vectors) {
        root.a = v[0]; root.b = v[1]; root.c = v[2];
        if (cudaMemset(root.output, 0xff, 4) != cudaSuccess) return 2;
        nvk_compute<<<1, 1>>>(root);
        uint32_t bits;
        if (cudaGetLastError() || cudaDeviceSynchronize() ||
            cudaMemcpy(&bits, root.output, 4, cudaMemcpyDeviceToHost)) return 3;
        std::printf("NVK_BITS %08x %08x %08x -> %08x expected %08x\n",
                    v[0], v[1], v[2], bits, v[3]);
        if (bits != v[3]) return 4;
    }
    return cudaFree(root.output) != cudaSuccess;
}
