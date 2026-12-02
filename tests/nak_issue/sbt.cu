#include <cuda_runtime.h>
#include <cstdio>

// Eight instructions from the Context480 SBT selection helper. The surrounding
// argument load and result store expose the same interface as sbt.comp.
extern "C" __global__ void sbt(const unsigned *args, const unsigned *context, unsigned *output) {
    unsigned i = threadIdx.x, result;
    auto base = reinterpret_cast<unsigned long long>(context + 120 * i);
    asm volatile(
        "{\n\t.reg .u32 why;\n\t.reg .pred intr, ah, fin, cb;\n\t"
        "and.b32 why, %1, 255;\n\t"
        "setp.eq.u32 intr, why, 4;\n\tsetp.eq.u32 ah, why, 3;\n\t"
        "setp.eq.u32 fin, why, 2;\n\tor.pred cb, ah, intr;\n\t"
        "mov.u32 %0, 0;\n\t@fin ld.global.u32 %0, [%2+156];\n\t"
        "@cb ld.global.u32 %0, [%2+412];\n\t}"
        : "=r"(result) : "r"(args[i * 2]), "l"(base) : "memory");
    output[i * 4] = result;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    unsigned args[64] = {}, context[32 * 120] = {}, out[128], results[4][32];
    unsigned *da, *dc, *dp;
    for (unsigned i = 0; i < 32; ++i) {
        context[i * 120 + 39] = 0xa1000000u + i;
        context[i * 120 + 103] = 0xb2000000u + i;
    }
    if (cudaMalloc(&da, sizeof args) || cudaMalloc(&dc, sizeof context) || cudaMalloc(&dp, sizeof out) ||
        cudaMemcpy(dc, context, sizeof context, cudaMemcpyHostToDevice)) return 2;
    for (unsigned c = 0; c < 4; ++c) {
        for (unsigned i = 0; i < 32; ++i) {
            const unsigned reason[] = {1 + i % 4, 1, 2, 3 + i % 2};
            args[i * 2] = 0x100u | reason[c];
        }
        if (cudaMemcpy(da, args, sizeof args, cudaMemcpyHostToDevice) ||
            cudaMemset(dp, 0xff, sizeof out)) return 2;
        sbt<<<1, 32>>>(da, dc, dp);
        if (cudaGetLastError() || cudaDeviceSynchronize() ||
            cudaMemcpy(out, dp, sizeof out, cudaMemcpyDeviceToHost)) return 3;
        for (unsigned i = 0; i < 32; ++i) {
            const unsigned reason = args[i * 2] & 255;
            const unsigned expected = reason < 2 ? 0 : context[i * 120 + (reason == 2 ? 39 : 103)];
            if (out[i * 4] != expected) return 4;
            for (unsigned j = 1; j < 4; ++j) if (out[i * 4 + j] != ~0u) return 4;
            results[c][i] = expected;
        }
    }
    FILE *f = std::fopen(argv[1], "wb");
    if (!f || std::fwrite(results, sizeof results, 1, f) != 1 || std::fclose(f)) return 5;
    if (cudaFree(dp) || cudaFree(dc) || cudaFree(da)) return 2;
    std::puts("SBT_OK launches=4 lanes=128");
}
