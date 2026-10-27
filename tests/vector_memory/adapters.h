#include <algorithm>
#include <cassert>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <vector>
#include <random>
using new_addr_type=uint64_t;using address_type=uint64_t;
constexpr unsigned MAX_MEMORY_ACCESS_SIZE=128,MAX_ACCESSES_PER_INSN_PER_THREAD=8;
constexpr uint64_t LOCAL_GENERIC_START=0x100000000ULL;
enum{TYPE_ENUM};enum{LD_OP=1000,LDU_OP,ST_OP,ATOM_OP,TXL_OP,MMA_LD_OP};
class ptx_instruction{public:unsigned type,vec,opcode;unsigned get_type()const{return type;}unsigned get_vector()const{return vec;}unsigned get_opcode()const{return opcode;}unsigned memory_access_size()const;};
enum{global_space,local_space,param_space_local,shared_space,sstarr_space,CACHE_GLOBAL};
using mem_access_type=int;
struct space_t{int value=global_space;int get_type()const{return value;}};
uint64_t line_size_based_tag_func(uint64_t a,unsigned s){return a&~(uint64_t(s)-1);}
struct stats_t {void ptx_file_line_stats_add_smem_bank_conflict(unsigned,unsigned){}};
struct context_t {stats_t holder;stats_t*stats=&holder;};
struct config_t{unsigned warp_size=32,mem_warp_parts=1,gpgpu_coalesce_arch=40;bool gmem_skip_L1D=false;context_t*gpgpu_ctx=nullptr;
 bool gpgpu_local_mem_map=true;unsigned n_thread_per_shader=64;bool shmem_limited_broadcast=false;unsigned WORD_SIZE=4;
 unsigned shmem_bank_func(uint64_t a)const{return (a/4)%32;}};
struct mem_access_t {uint64_t address;unsigned size;bool write;std::bitset<32> active;std::bitset<128>bytes;std::bitset<4>chunks;
 mem_access_t(int,uint64_t a,unsigned s,bool w,std::bitset<32>x,std::bitset<128>b,std::bitset<4>c,void*):address(a),size(s),write(w),active(x),bytes(b),chunks(c){} };
class warp_inst_t{public:
 config_t*m_config;unsigned data_size=4,cache_op=0,cycles=0,pc=0;space_t space;
 std::bitset<32>mask;struct lane_t{uint64_t memreqaddr[8]={};}m_per_scalar_thread[32];
 struct transaction_info {std::bitset<4>chunks;std::bitset<32>active;std::bitset<128>bytes;};
 std::vector<mem_access_t>m_accessq;
 bool active(unsigned t)const{return mask[t];}
 void memory_coalescing_arch(bool,int);void memory_coalescing_arch_reduce_and_send(bool,int,const transaction_info&,uint64_t,unsigned);void shared();
};
class shader_core_ctx{public:config_t*m_config;unsigned m_sid=1,kernel_padded_threads_per_cta=32,kernel_max_cta_per_shader=2;
 unsigned translate_local_memaddr(uint64_t,unsigned,unsigned,unsigned,uint64_t*);};
