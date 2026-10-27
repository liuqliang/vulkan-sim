#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
static void check(cudaError_t e) { if(e!=cudaSuccess) {fprintf(stderr,"CUDA_ERROR %d\n",int(e));exit(2);} }
// Inline PTX fixes the tested instruction shape; no functional adapter or
// production injection hook is used. Every instruction uses normal SM/LSU.
__global__ void vectors(const unsigned *input, unsigned *output, unsigned mode,
                        unsigned stride, unsigned n) {
  const unsigned t=threadIdx.x, i=blockIdx.x*64+t;
  unsigned a=0,b=0,c=0,d=0,lo=0x1234abcd,hi=0xfedc3210;
  if(i<n) {
    const unsigned j=(i*17)%n;
    const unsigned *p=input+j*8+4;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(p) : "memory");
  }
  if(mode==1) {
    asm volatile("{ .local .align 16 .b8 vec_local[64];\n"
       "st.local.u32 [vec_local], %4;\n"
       "st.local.u32 [vec_local+48], %5;\n"
       "st.local.v4.u32 [vec_local+16], {%0,%1,%2,%3};\n"
       "ld.local.v4.u32 {%0,%1,%2,%3}, [vec_local+16];\n"
       "ld.local.u32 %4, [vec_local];\n"
       "ld.local.u32 %5, [vec_local+48]; }"
       : "+r"(a),"+r"(b),"+r"(c),"+r"(d),"+r"(lo),"+r"(hi)
       : : "memory");
  }
  if(mode>=2) {
    __shared__ __align__(16) unsigned tile[64*8*4];
    unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(tile+t*stride*4));
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(address),"r"(a),"r"(b),"r"(c),"r"(d):"memory");
    __syncthreads();
    const unsigned source=mode==3?0:(t+17)%64;
    address=static_cast<unsigned>(__cvta_generic_to_shared(tile+source*stride*4));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d):"r"(address):"memory");
  }
  if(i<n && (mode!=4 || i%3!=0)) {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(output+i*8),"r"(a),"r"(b),"r"(c),"r"(d):"memory");
    output[i*8+4]=lo;output[i*8+5]=hi;
  }
}
int main(int argc,char**argv) {
  const unsigned n=257; std::vector<unsigned> in(n*8),out(n*8);
  for(unsigned i=0;i<in.size();++i)in[i]=i*12347u+0x76543210u;
  unsigned *di,*doo;check(cudaMalloc(&di,in.size()*4));check(cudaMalloc(&doo,out.size()*4));
  check(cudaMemcpy(di,in.data(),in.size()*4,cudaMemcpyHostToDevice));
  uint64_t hash=1469598103934665603ull;unsigned cases=0;
  for(unsigned mode=0;mode<5;++mode) for(unsigned stride: {1u,8u}) {
    if(mode<2 && stride!=1)continue;
    std::fill(out.begin(),out.end(),0xa5a5a5a5u);check(cudaMemcpy(doo,out.data(),out.size()*4,cudaMemcpyHostToDevice));
    vectors<<<5,64>>>(di,doo,mode,stride,n);check(cudaDeviceSynchronize());
    check(cudaMemcpy(out.data(),doo,out.size()*4,cudaMemcpyDeviceToHost));
    for(unsigned i=0;i<n;++i)for(unsigned k=0;k<8;++k){
      unsigned source=i;if(mode>=2)source=i/64*64+(mode==3?0:(i%64+17)%64);
      unsigned want=k<4?(source<n?in[((source*17)%n)*8+4+k]:0):k==4?0x1234abcdu:k==5?0xfedc3210u:0xa5a5a5a5u;
      if(mode==4 && i%3==0)want=0xa5a5a5a5u;
      if(argc>1 && i==0 && k==0)want^=1;
      if(out[i*8+k]!=want){fprintf(stderr,"VECTOR_ORACLE_FAIL mode=%u stride=%u lane=%u word=%u actual=%u expected=%u\n",mode,stride,i,k,out[i*8+k],want);return 3;}
      hash=(hash^out[i*8+k])*1099511628211ull;
    }
    printf("VECTOR_ORACLE_PASS mode=%u stride=%u threads=%u\n",mode,stride,n);++cases;
  }
  check(cudaFree(di));check(cudaFree(doo));
  printf("VECTOR_FINAL_PASS kernels=%u hash=%llu\n",cases,(unsigned long long)hash);
}
