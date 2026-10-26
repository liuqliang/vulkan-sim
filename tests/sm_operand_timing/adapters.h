#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <string>
#include <vector>
#include <algorithm>
#include <set>
#include <bitset>
#define MAX_INPUT_VALUES 24
#define MAX_OUTPUT_VALUES 8
#define MAX_REG_OPERANDS 32
#define SHADER_DPRINTF(...)
enum { RT_CORE_OP=900, RT_CORE_SUBOP_SUBMIT, RT_CORE_SUBOP_RETIRE_CONTEXT,
 global_space,local_space,param_space_kernel,param_space_local,param_space_unclassified,tex_space };
struct space_t {int kind=0;int get_type()const{return kind;}};
class inst_t { public:
 unsigned in[MAX_INPUT_VALUES]={},out[MAX_OUTPUT_VALUES]={},incount=0,outcount=0,pred=0,ar1=0,ar2=0;
 int op=0,rt_subop=0;space_t space;
 struct {int src[MAX_REG_OPERANDS],dst[MAX_REG_OPERANDS];}arch_reg;
 inst_t(){std::fill_n(arch_reg.src,32,-1);std::fill_n(arch_reg.dst,32,-1);}
};
class warp_inst_t:public inst_t {public:
 unsigned warp_id()const{return 0;}bool is_load()const{return space.kind!=0;}
 bool empty()const{return false;}unsigned get_schd_id()const{return 0;}
 std::bitset<32> get_active_mask()const{return std::bitset<32>(0xffffffff);}
};
namespace rtcore {
namespace simulator_profile {bool descriptor_mode=true;bool gpu_descriptors_enabled(){return descriptor_mode;}}
namespace v05 {namespace dual_address_sm_init {bool gate_value_is_enabled(){return true;}}
namespace storage_path_gate {bool context480_private139_bringup_active(){return true;}}}
}
struct operand_info {int number;bool is_reg()const{return number>0;}int reg_num()const{return number;}};
class ptx_instruction:public warp_inst_t {public:
 using const_iterator=std::vector<operand_info>::const_iterator;
 int m_opcode;std::string m_source="test";std::vector<operand_info> operands;
 unsigned get_num_operands(){return operands.size();}
 const_iterator op_iter_begin(){return operands.begin();}const_iterator op_iter_end(){return operands.end();}
 void set_input_output_registers();
 void counts(){for(auto r:in)incount+=(r>0);for(auto r:out)outcount+=(r>0);}
};
bool rtcore_instruction_has_strict_operand_contract(int){return true;}
void rtcore_fail_closed_on_instruction_operand_contract(ptx_instruction*,unsigned,unsigned){abort();}
class register_set {public:warp_inst_t* p;warp_inst_t**get_ready(){return &p;}void move_out_to(warp_inst_t*&dest){dest=p;p=nullptr;}};
unsigned register_bank(int reg,unsigned,unsigned banks,unsigned,bool,unsigned,unsigned){return reg%banks;}
struct shader_adapter {
 struct config {bool gpgpu_clock_gated_reg_file=false;unsigned warp_size=32,n_regfile_gating_group=4;}cfg;
 unsigned writes=0;config*get_config(){return &cfg;}void incregfile_writes(unsigned n){writes+=n;}
 std::list<unsigned> get_regs_written(const inst_t&i){std::list<unsigned>r;for(auto x:i.out)if(x)r.push_back(x);return r;}
};
class opndcoll_rfu_t {public:
 struct op_t {int reg=-1;op_t(){}op_t(void*,unsigned,int r,unsigned,unsigned,bool,unsigned,unsigned):reg(r){}
 op_t(warp_inst_t*,int r,unsigned,unsigned,bool,unsigned,unsigned):reg(r){}};
 struct arbiter {std::set<unsigned>busy;unsigned writes=0;
 bool bank_idle(unsigned b){return !busy.count(b);}void allocate_bank_for_write(unsigned b,op_t){busy.insert(b);++writes;}}m_arbiter;
 shader_adapter *m_shader;unsigned m_num_banks=4,m_bank_warp_shift=0,m_num_banks_per_sched=4;bool sub_core_model=false;
 bool writeback(warp_inst_t&);
 class collector_unit_t {public:
 bool m_free=true;std::bitset<MAX_REG_OPERANDS>m_not_ready;register_set*m_output_register=nullptr;
 unsigned m_warp_id=0,m_num_banks=4,m_bank_warp_shift=0,m_num_banks_per_sched=4;bool m_sub_core_model=false;
 op_t m_src_op[MAX_REG_OPERANDS];warp_inst_t*m_warp=nullptr;
 bool allocate(register_set*,register_set*);
 };
};
