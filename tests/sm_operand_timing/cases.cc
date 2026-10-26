static void check_roles(ptx_instruction&i,const std::vector<unsigned>&reads,const std::vector<unsigned>&writes){
 i.set_input_output_registers();i.counts();
 assert(i.incount==reads.size()&&i.outcount==writes.size());
 for(unsigned j=0;j<reads.size();++j){assert(i.in[j]==reads[j]);assert(i.arch_reg.src[j]==int(reads[j]));}
 for(unsigned j=0;j<writes.size();++j){assert(i.out[j]==writes[j]);assert(i.arch_reg.dst[j]==int(writes[j]));}
 opndcoll_rfu_t::collector_unit_t cu;register_set input;input.p=&i;register_set output;
 assert(cu.allocate(&input,&output));assert(cu.m_not_ready.count()==reads.size());
 for(unsigned j=0;j<reads.size();++j)assert(cu.m_src_op[j].reg==int(reads[j]));
 Scoreboard sb(0,1,nullptr);sb.reserveRegisters(&i);
 for(unsigned r:writes){inst_t consumer;consumer.in[0]=r;consumer.incount=1;assert(sb.checkCollision(0,&consumer));}
 inst_t independent;independent.in[0]=1000;independent.incount=1;assert(!sb.checkCollision(0,&independent));
 shader_adapter shader;opndcoll_rfu_t rfu;rfu.m_shader=&shader;
 unsigned attempts=0;while(!rfu.writeback(i)){assert(++attempts<8);rfu.m_arbiter.busy.clear();}
 assert(rfu.m_arbiter.writes==writes.size());assert(shader.writes==writes.size()*32);
 sb.releaseRegisters(&i);assert(!sb.pendingWrites(0));
 for(unsigned r:writes){inst_t consumer;consumer.in[0]=r;consumer.incount=1;assert(!sb.checkCollision(0,&consumer));}
}
int main(int argc,char**argv){
 assert(argc==2);std::string name=argv[1];unsigned cases=0;
 if(name=="launch_id"||name=="launch_size"){
  if(name=="launch_id")assert(LAUNCH_ID_CLASSIFICATION>=11);
  ptx_instruction i;i.m_opcode=name=="launch_id"?LD_RAY_LAUNCH_ID_OP:LD_RAY_LAUNCH_SIZE_OP;
  // All results map to the same bank: production writeback must take 3 attempts.
  i.operands={{1},{5},{9}};check_roles(i,{}, {1,5,9});cases=1;
 }else if(name=="txl_legacy"||name=="txl_descriptors"){
  bool extended=name=="txl_descriptors";rtcore::simulator_profile::descriptor_mode=extended;
  unsigned n=extended?14:9;std::vector<unsigned>sources;
  for(unsigned j=0;j<n;++j)if(j<2||j>=6)sources.push_back(j);
  // Every possible literal/register combination at source positions, including
  // leading address, sampler, coordinates, LOD and trailing metadata/binding.
  for(unsigned mask=0;mask<(1u<<sources.size());++mask){
   ptx_instruction i;i.m_opcode=TXL_OP;std::vector<unsigned>reads,writes;
   for(unsigned j=0;j<n;++j)i.operands.push_back({int(j+1)});
   for(unsigned k=0;k<sources.size();++k)if(mask&(1u<<k))i.operands[sources[k]].number=0;
   for(unsigned j=0;j<n;++j)if(j>=2&&j<6)writes.push_back(j+1);else if(i.operands[j].is_reg())reads.push_back(j+1);
   i.space.kind=tex_space;check_roles(i,reads,writes);++cases;
  }
 }else if(name=="images"){
  for(bool ext:{false,true})for(unsigned base:{13u,16u})for(bool load:{false,true})for(unsigned pos=0;pos<base+(ext?5:0);++pos){
   rtcore::simulator_profile::descriptor_mode=ext;ptx_instruction i;i.m_opcode=load?IMG_DEREF_LD_OP:IMG_DEREF_ST_OP;
   std::vector<unsigned>reads,writes;unsigned n=base+(ext?5:0);
   for(unsigned j=0;j<n;++j){bool out=load&&j>=1&&j<=4;int reg=(j==pos&&!out)?0:j+1;i.operands.push_back({reg});if(out)writes.push_back(reg);else if(reg)reads.push_back(reg);}
   check_roles(i,reads,writes);++cases;
  }
 }else assert(false);
 printf("PASS %s cases=%u (production decoder, scoreboard, collector allocation/writeback)\n",name.c_str(),cases);
}
