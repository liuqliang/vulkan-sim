#include <cuda_runtime.h>
#include <cstdio>
#include <initializer_list>

extern "C" __global__ void fp_modes(float a, float b, float c, unsigned *dst) {
    float rn, rz, rp, rm;
    asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(rn) : "f"(a), "f"(b), "f"(c));
    asm("fma.rz.f32 %0,%1,%2,%3;" : "=f"(rz) : "f"(a), "f"(b), "f"(c));
    asm("fma.rp.f32 %0,%1,%2,%3;" : "=f"(rp) : "f"(a), "f"(b), "f"(c));
    asm("fma.rm.f32 %0,%1,%2,%3;" : "=f"(rm) : "f"(a), "f"(b), "f"(c));
    dst[0] = __float_as_uint(rn); dst[1] = __float_as_uint(rz);
    dst[2] = __float_as_uint(rp); dst[3] = __float_as_uint(rm);
    unsigned short half_tie, half_product, half_ftz;
    asm volatile("fma.rn.f16 %0,%1,%2,%3;" : "=h"(half_tie) : "h"((unsigned short)0x3c00),
                 "h"((unsigned short)0x1000), "h"((unsigned short)0x3c00));
    asm volatile("fma.rn.f16 %0,%1,%2,%3;" : "=h"(half_product) : "h"((unsigned short)0x3c01),
                 "h"((unsigned short)0x3bfe), "h"((unsigned short)0xbc00));
    asm volatile("fma.rn.ftz.f16 %0,%1,%2,%3;" : "=h"(half_ftz) : "h"((unsigned short)0x8400),
                 "h"((unsigned short)0x3800), "h"((unsigned short)0x8000));
    dst[4] = half_tie; dst[5] = half_product; dst[6] = half_ftz;
}

int main() {
    unsigned *gpu, actual[7];
    if (cudaMalloc(&gpu, sizeof(actual))) return 1;
    for (int sign : {1, -1}) {
        fp_modes<<<1, 1>>>(sign * 1.0f, 0x1p-24f, sign * 1.0f, gpu);
        if (cudaGetLastError() || cudaDeviceSynchronize() ||
            cudaMemcpy(actual, gpu, sizeof(actual), cudaMemcpyDeviceToHost)) return 2;
        unsigned base = sign == 1 ? 0x3f800000 : 0xbf800000;
        const unsigned expect[] = {base, base, base + (sign == 1), base + (sign == -1),
                                   0x3c00, 0x8010, 0x8000};
        for (unsigned i = 0; i < 7; ++i) {
            std::printf("FP_MODE sign=%d slot=%u actual=%08x expected=%08x\n", sign, i, actual[i], expect[i]);
            if (actual[i] != expect[i]) return 3;
        }
    }
    return cudaFree(gpu) != cudaSuccess;
}
