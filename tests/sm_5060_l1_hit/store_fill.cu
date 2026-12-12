#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr unsigned cases = 14, stride = 64, written = 0x4321, marker = 0x8765;
__host__ __device__ unsigned offset(unsigned c) { return c * stride + (c % 4) * 8; }
__device__ unsigned load(const unsigned *p) {
  unsigned v;
  asm volatile("ld.global.ca.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ unsigned load_byte(const unsigned char *p) {
  unsigned v;
  asm volatile("ld.global.ca.u8 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ void store(unsigned *p, unsigned value) {
  asm volatile("st.global.u32 [%0],%1;" :: "l"(p), "r"(value) : "memory");
}
__device__ void store_byte(unsigned char *p, unsigned value) {
  asm volatile("st.global.u8 [%0],%1;" :: "l"(p), "r"(value) : "memory");
}

__global__ void store_fill(unsigned *data, unsigned *results) {
  const unsigned c = blockIdx.x, lane = threadIdx.x;
  unsigned *p = data + offset(c);
  unsigned char *bytes = reinterpret_cast<unsigned char *>(p);
  unsigned *out = results + c * 32;
  if (c == 12) {
    if (lane < 8) {
      store_byte(bytes + lane * 4, 0x21 + lane);
      const unsigned first = load_byte(bytes + lane * 4);
      const unsigned second = load_byte(bytes + lane * 4 + 1);
      out[lane] = first + second;
    }
    return;
  }
  if (lane) return;
  if (c < 8) {
    unsigned warm;
    if (c & 2) warm = load(p);
    else asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(warm) : "l"(p) : "memory");
    if (c & 4)
      asm volatile("st.global.L1::no_allocate.u32 [%0],%1;" :: "l"(p), "r"(warm + written) : "memory");
    else store(p, warm + written);
    out[0] = load(p + (c & 1));
  } else if (c == 8) {
    store_byte(bytes, 0x11);
    store_byte(bytes + 2, 0x33);
    const unsigned assigned = load_byte(bytes + 2);
    const unsigned missing = load_byte(bytes + 1);
    out[0] = assigned + load(p + (missing & 1));
  } else if (c == 9) {
    asm volatile("st.global.u16 [%0],%1;" :: "l"(bytes), "h"((unsigned short)0x1234) : "memory");
    asm volatile("st.global.u16 [%0],%1;" :: "l"(bytes + 2), "h"((unsigned short)0x5678) : "memory");
    out[0] = load(p);
  } else if (c == 10 || c == 11) {
    // Both independent reads miss the same sector before the fill. For case
    // 11 the sector already contains one valid word before either read.
    if (c == 11) store(p, written);
    const unsigned a = load(p + 2);
    const unsigned b = load(p + 3);
    store(p + 1, marker);
    const unsigned early = load(p + 1);
    // Even input words make this address depend on both completed misses.
    out[0] = load(p + ((a | b) & 1)) + early + a + b;
  } else {
    store(p, written);
    unsigned lo, hi;
    asm volatile("ld.global.ca.v2.u32 {%0,%1},[%2];" : "=r"(lo), "=r"(hi) : "l"(p) : "memory");
    out[0] = lo;
    out[1] = hi;
  }
}

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)
int main() {
  std::vector<unsigned> data(cases * stride), expected(cases * 32, 0);
  for (unsigned i = 0; i < data.size(); i++) data[i] = 0x24680000 + 2 * i;
  unsigned *device, *output;
  CHECK(cudaMalloc(&device, data.size() * sizeof(unsigned)));
  CHECK(cudaMalloc(&output, expected.size() * sizeof(unsigned)));
  CHECK(cudaMemcpy(device, data.data(), data.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(output, 0, expected.size() * sizeof(unsigned)));
  store_fill<<<cases,32>>>(device, output);
  CHECK(cudaGetLastError());
  for (unsigned c = 0; c < cases; ++c) {
    unsigned *p = data.data() + offset(c), *out = expected.data() + c * 32;
    auto *bytes = reinterpret_cast<unsigned char *>(p);
    if (c < 8) {
      *p += written;
      out[0] = p[c & 1];
    } else if (c == 8) {
      bytes[0] = 0x11;
      bytes[2] = 0x33;
      out[0] = 0x33 + p[bytes[1] & 1];
    } else if (c == 9) {
      out[0] = *p = 0x56781234;
    } else if (c == 10 || c == 11) {
      if (c == 11) *p = written;
      p[1] = marker;
      out[0] = *p + marker + p[2] + p[3];
    } else if (c == 12) {
      for (unsigned lane = 0; lane < 8; ++lane) {
        bytes[lane * 4] = 0x21 + lane;
        out[lane] = bytes[lane * 4] + bytes[lane * 4 + 1];
      }
    } else {
      out[0] = *p = written;
      out[1] = p[1];
    }
  }
  std::vector<unsigned> got(expected.size()), backing(data.size());
  CHECK(cudaMemcpy(got.data(), output, got.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(backing.data(), device, backing.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  if (got != expected || backing != data) {
    for (unsigned i = 0; i < got.size(); ++i)
      if (got[i] != expected[i]) std::fprintf(stderr, "case %u lane %u got %08x expected %08x\n", i/32, i%32, got[i], expected[i]);
    return 2;
  }
  std::printf("STORE_FILL_OK base=%p cases=%u outputs=%zu backing=%zu\n", (void*)device, cases, got.size(), backing.size());
  CHECK(cudaFree(output));
  CHECK(cudaFree(device));
}
