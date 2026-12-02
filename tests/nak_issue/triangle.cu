#include <cuda_runtime.h>
#include <cstdio>

// Each pixel is an orthographic ray. Pixel centres strictly below the
// hypotenuse of the right triangle sample a four-colour material.
extern "C" __global__ void triangle(const unsigned *palette, unsigned *image) {
    const unsigned i = threadIdx.x;
    unsigned rgb;
    asm volatile(
        "{\n\t.reg .u32 x, y, d, k; .reg .u64 offset, addr; .reg .pred hit;\n\t"
        "and.b32 x, %1, 7;\n\tshr.u32 y, %1, 3;\n\tadd.u32 d, x, y;\n\t"
        "setp.lt.u32 hit, d, 7;\n\tand.b32 k, x, 3;\n\t"
        "mul.wide.u32 offset, k, 4;\n\tadd.u64 addr, %2, offset;\n\t"
        "mov.u32 %0, 0x18243a;\n\t@hit ld.global.u32 %0, [addr];\n\t}"
        : "=r"(rgb) : "r"(i), "l"(palette) : "memory");
    image[i] = rgb;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    unsigned palette[4] = {0xe84a49, 0xf3684c, 0xff9b54, 0xffc857};
    unsigned pixels[64] = {}, *device_palette, *device_image;
    if (cudaMalloc(&device_palette, sizeof palette) || cudaMalloc(&device_image, sizeof pixels) ||
        cudaMemcpy(device_palette, palette, sizeof palette, cudaMemcpyHostToDevice) ||
        cudaMemset(device_image, 0, sizeof pixels)) return 2;
    triangle<<<1, 64>>>(device_palette, device_image);
    if (cudaGetLastError() || cudaDeviceSynchronize() ||
        cudaMemcpy(pixels, device_image, sizeof pixels, cudaMemcpyDeviceToHost)) return 3;
    FILE *f = std::fopen(argv[1], "wb");
    if (!f) return 4;
    std::fprintf(f, "P6\n8 8\n255\n");
    for (unsigned i = 0; i < 64; ++i) {
        const unsigned expected = (i % 8 + i / 8 < 7) ? palette[i % 4] : 0x18243a;
        if (pixels[i] != expected) {
            std::fprintf(stderr, "pixel %u expected=%06x received=%06x\n", i, expected, pixels[i]);
            return 5;
        }
        const unsigned char rgb[] = {static_cast<unsigned char>(pixels[i] >> 16),
                                     static_cast<unsigned char>(pixels[i] >> 8),
                                     static_cast<unsigned char>(pixels[i])};
        if (std::fwrite(rgb, 1, sizeof rgb, f) != sizeof rgb) return 4;
    }
    if (std::fclose(f) || cudaFree(device_palette) || cudaFree(device_image)) return 4;
    std::puts("TRIANGLE_OK pixels=64 hits=28 misses=36");
}
