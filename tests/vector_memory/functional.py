#!/usr/bin/env python3
"""Execute actual scalar/vector ld_exec and st_impl cores with memory adapters.
Checks 64-bit addressing, canaries, signed widening and total transferred bytes.
"""
import pathlib,re,tempfile,subprocess,json,hashlib
root=pathlib.Path(__file__).resolve().parents[2]
s=(root/'src/cuda-sim/instructions.cc').read_text()
def core(name,end):
 body=s[s.index('void '+name+'('):s.index('\nvoid '+end+'(')]
 return 'void '+name+'(const ptx_instruction *pI, ptx_thread_info *thread){\n'+body[body.index('  const operand_info &dst ='):]
ld=core('ld_exec','ld_impl');st=core('st_impl','sub_impl')
sign=s[s.index('void sign_extend(ptx_reg_t &data, unsigned src_size, const operand_info &dst) {'):s.index('\nvoid ptx_thread_info::set_operand_value(',s.index('void sign_extend(ptx_reg_t &data, unsigned src_size, const operand_info &dst) {'))]
source=r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <initializer_list>
#include <vector>
#include "timed_memory_effect.h"
constexpr int global_space=1;
namespace rtcore {namespace simulator_profile {inline bool shared_l1_bank_ingress_enabled(){return true;}}}
using addr_t=uint64_t;using memory_space_t=int;
enum{U8_TYPE,U16_TYPE,S16_TYPE,U32_TYPE,S32_TYPE,U64_TYPE,F32_TYPE,V2_TYPE=100,V3_TYPE,V4_TYPE};
struct symbol{unsigned bits=64,index=0;};struct context{};
struct operand_info {bool address=false;unsigned lanes=0;symbol *sym=nullptr;
 operand_info(){}operand_info(symbol*s,context*):sym(s){}
 bool is_reg()const{return !lanes && !address;}unsigned get_vect_nelem()const{return lanes;}
 symbol*vec_symbol(unsigned i)const{return sym+i;}
 symbol*get_symbol()const{return sym;}int get_double_operand_type()const{return 0;}int get_operand_lohi()const{return 0;}};
unsigned get_operand_nbits(const operand_info&o){return o.sym->bits;}
union ptx_reg_t{uint64_t u64;int64_t s64;uint32_t u32;ptx_reg_t():u64(0){}};
struct ptx_instruction {unsigned type,vec;operand_info d,s;
 const operand_info&dst()const{return d;}const operand_info&src1()const{return s;}
 unsigned get_type()const{return type;}unsigned get_vector()const{return vec;}int get_space()const{return 1;}};
struct gpu {context ctx;context*gpgpu_ctx=&ctx;bool functional=true;bool is_functional_sim()const{return functional;}};
constexpr uint64_t base=0x123456780000ULL;
struct memory_space {unsigned char bytes[96];unsigned reads=0,writes=0;
 void read(uint64_t a,unsigned n,void*p){assert(a>=base&&a-base+n<=96);memcpy(p,bytes+a-base,n);reads+=n;}
 void write(uint64_t a,unsigned n,const void*p,void*,const void*){assert(a>=base&&a-base+n<=96);memcpy(bytes+a-base,p,n);writes+=n;}} memory;
struct ptx_thread_info {gpu g;ptx_reg_t input[4],output[4];uint64_t m_last_effective_address=0;int m_last_memory_space=0;
 std::shared_ptr<timed_memory_effect> pending_memory_effect;
 std::function<void(const ptx_reg_t&)> capture_register_writer(const symbol *s){return [this,s](const ptx_reg_t &v){output[s->index]=v;};}
 gpu*get_gpu(){return &g;}
 ptx_reg_t get_operand_value(const operand_info&o,const operand_info&,unsigned,void*,int){ptx_reg_t v;v.u64=o.address?base+16:input[0].u64;return v;}
 void get_vector_operand_values(const operand_info&,ptx_reg_t*v,unsigned n){for(unsigned i=0;i<n;++i)v[i]=input[i];}
 void set_operand_value(const operand_info&,ptx_reg_t v,unsigned,void*,const void*){output[0]=v;}
 void set_vector_operand_values(const operand_info&,ptx_reg_t a,ptx_reg_t b,ptx_reg_t c,ptx_reg_t d){output[0]=a;output[1]=b;output[2]=c;output[3]=d;}
};
struct type_info_key{static void type_decode(unsigned t,size_t&s,int&kind){s=t==U8_TYPE?8:t==U16_TYPE||t==S16_TYPE?16:t==U64_TYPE?64:32;kind=0;}};
void decode_space(memory_space_t&,ptx_thread_info*,const operand_info&,memory_space*&m,addr_t&){m=&memory;}
'''+sign+ld+st+r'''
int main(){unsigned cases=0;
 for(bool timed:{false,true})
 for(unsigned t:{U8_TYPE,U16_TYPE,S16_TYPE,U32_TYPE,S32_TYPE,U64_TYPE,F32_TYPE})
 for(unsigned lanes:{1u,2u,3u,4u}){
  size_t bits;int kind;type_info_key::type_decode(t,bits,kind);unsigned bytes=bits/8;
  for(unsigned dstbits:{32u,64u}){
   if(dstbits<bits)continue;symbol dstsymbol[4];for(unsigned i=0;i<4;++i)dstsymbol[i]={dstbits,i};ptx_thread_info th;th.g.functional=!timed;
   for(unsigned i=0;i<4;++i)th.input[i].u64=0xfedcba9876548000ULL+i;
   memset(memory.bytes,0xa5,sizeof(memory.bytes));memory.reads=memory.writes=0;
   ptx_instruction store;store.type=t;store.vec=lanes==1?0:lanes==2?V2_TYPE:lanes==3?V3_TYPE:V4_TYPE;
   store.d.address=true;store.s.lanes=lanes==1?0:lanes;
   st_impl(&store,&th);
   if(timed){assert(memory.writes==0);th.pending_memory_effect->accept(base+32,32);th.pending_memory_effect->accept(base,32);th.pending_memory_effect->accept(base,64);}
   assert(memory.writes==lanes*bytes);
   for(unsigned i=0;i<96;++i)if(i<16||i>=16+lanes*bytes)assert(memory.bytes[i]==0xa5);
   for(unsigned i=0;i<lanes;++i)for(unsigned b=0;b<bytes;++b)assert(memory.bytes[16+i*bytes+b]==uint8_t(th.input[i].u64>>(8*b)));
   ptx_instruction load;load.type=t;load.vec=store.vec;load.s.address=true;load.d.lanes=lanes==1?0:lanes;load.d.sym=dstsymbol;
   ld_exec(&load,&th);
   if(timed){assert(memory.reads==0);th.pending_memory_effect->accept(base+32,32);th.pending_memory_effect->accept(base,32);th.pending_memory_effect->accept(base,64);}
   assert(memory.reads==lanes*bytes);assert(th.m_last_effective_address==base+16);
   for(unsigned i=0;i<lanes;++i){uint64_t mask=bits==64?~0ULL:(1ULL<<bits)-1;uint64_t expected=th.input[i].u64&mask;
    if((t==S16_TYPE||t==S32_TYPE)&&dstbits>bits&&(expected&(1ULL<<(bits-1))))expected|=(dstbits==64?~0ULL:(1ULL<<dstbits)-1)^mask;
    assert(th.output[i].u64==expected);
   }
   ++cases;
  }
 }
 printf("functional load/store cases=%u PASS\n",cases);
}
'''
with tempfile.TemporaryDirectory(prefix='vector-functional-') as d:
 d=pathlib.Path(d);(d/'test.cc').write_text(source)
 subprocess.run(['g++','-std=c++14','-O1','-g','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-pie','-no-pie','-I'+str(root/'src'),str(d/'test.cc'),'-o',str(d/'test')],check=True)
 r=subprocess.run([str(d/'test')],capture_output=True,text=True,check=True)
 print(json.dumps(dict(passed=True,output=r.stdout,scope=__doc__,production_hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in [('load',ld),('store',st),('sign_extension',sign)]})))
