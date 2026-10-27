unsigned checks=0,failures=0;
void check(bool ok,const char*what){++checks;if(!ok){if(failures<15)printf("FAIL %s\n",what);++failures;}}
void compare(const warp_inst_t&w,const std::set<uint64_t>&expected,bool write){
 std::set<uint64_t>actual;
 for(const auto&r:w.m_accessq){
  check(r.write==write,"read/write direction");
  for(unsigned i=0;i<128;++i)if(r.bytes[i]){
   uint64_t addr=(r.address&~127ULL)+i;
   check(addr>=r.address&&addr<r.address+r.size,"mask within request extent");
   check(r.chunks[i/32],"sector covers byte");actual.insert(addr);
  }
 }
 check(actual==expected,"exact byte coverage, no missing or extra bytes");
}
int main(){
 context_t ctx;config_t cfg;cfg.gpgpu_ctx=&ctx;std::mt19937 rng(93217);
 for(unsigned type:{unsigned(U8_TYPE),unsigned(U16_TYPE),unsigned(U32_TYPE),unsigned(U64_TYPE)})
 for(unsigned elements:{1u,2u,4u}){
  unsigned vec=elements==1?0:elements==2?V2_TYPE:V4_TYPE;
  unsigned expected=datatype2size(type)*elements;
  for(unsigned op:{unsigned(LD_OP),unsigned(LDU_OP),unsigned(ST_OP)}){
   ptx_instruction inst{type,vec,op};check(inst.memory_access_size()==expected,"per-lane vector width");
  }
  // Component tests use the expected input width to isolate coalescer faults
  // even when --revision demonstrates the old decode-width failure.
  for(unsigned arch:{13u,20u,40u})for(unsigned parts:{1u,2u})for(bool write:{false,true}){
   cfg.gpgpu_coalesce_arch=arch;cfg.mem_warp_parts=parts;
   for(unsigned trial=0;trial<35;++trial){
    warp_inst_t w;w.m_config=&cfg;w.data_size=expected;std::set<uint64_t>oracle;
    for(unsigned t=0;t<32;++t)if((rng()%3)!=0){
     w.mask.set(t);uint64_t addr=0x1000+((trial<16)?trial*16+t*expected:rng()%512);
     w.m_per_scalar_thread[t].memreqaddr[0]=addr;
     for(unsigned b=0;b<expected;++b)oracle.insert(addr+b);
    }
    w.memory_coalescing_arch(write,0);compare(w,oracle,write);
   }
  }
 }
 // Matrix, texture, atomic instruction sizes are not ordinary vector sizes.
 for(unsigned op:{unsigned(ATOM_OP),unsigned(TXL_OP),unsigned(MMA_LD_OP)}){
  ptx_instruction i{U32_TYPE,V4_TYPE,op};check(i.memory_access_size()==4,"special operation unchanged");
 }
 // Actual Local mapper -> actual global coalescer, sparse/full lanes, both maps.
 cfg.gpgpu_coalesce_arch=40;cfg.mem_warp_parts=1;
 for(bool map:{false,true})for(unsigned size:{1u,2u,4u,8u,12u,16u,24u,32u})for(bool write:{false,true}){
  cfg.gpgpu_local_mem_map=map;shader_core_ctx core;core.m_config=&cfg;
  warp_inst_t w;w.m_config=&cfg;w.space.value=local_space;w.data_size=size;std::set<uint64_t>expected;
  for(unsigned t=0;t<32;++t)if(t%3){
   w.mask.set(t);uint64_t logical=64+(t%4)*32;
   unsigned n=core.translate_local_memaddr(logical,t,2,size,w.m_per_scalar_thread[t].memreqaddr);
   check(n==(size<4?1:size/4),"Local count");
   uint64_t thread_base=4*(map?(32*(1+2*(t/32))+t%32):(64+t));
   uint64_t threads=128;
   for(unsigned b=0;b<size;++b){uint64_t addr=logical+b;expected.insert((addr/4)*threads*4+thread_base+LOCAL_GENERIC_START+addr%4);}
  }
  w.memory_coalescing_arch(write,0);compare(w,expected,write);
 }
 // Shared contiguous vectors consume all bank words (no extra policy change).
 for(bool limited:{false,true})for(unsigned parts:{1u,2u})for(unsigned size:{4u,8u,16u,32u}){
  cfg.shmem_limited_broadcast=limited;cfg.mem_warp_parts=parts;
  warp_inst_t w;w.m_config=&cfg;w.space.value=shared_space;w.data_size=size;w.mask.set();
  for(unsigned t=0;t<32;++t)w.m_per_scalar_thread[t].memreqaddr[0]=t*size;
  w.shared();check(w.cycles==std::max(parts,size/4),"Shared vector bank service");
 }
 printf("checks=%u failures=%u\n",checks,failures);return failures?1:0;
}
