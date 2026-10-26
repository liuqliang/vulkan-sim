#!/usr/bin/env python3
"""Compile production clock branches and builtin-result assignment with adapters.
Checks 64-bit high-word/rollover without a multi-billion-cycle runtime.
Actual shader execution is separately covered by the clock/sign image probe.
"""
import pathlib,re,tempfile,subprocess,json,hashlib
root=pathlib.Path(__file__).resolve().parents[2]
sim=(root/'src/cuda-sim/ptx_sim.cc').read_text();inst=(root/'src/cuda-sim/instructions.cc').read_text()
signature=re.search(r'(unsigned(?: long long)?) ptx_thread_info::get_builtin\(',sim)[1]
branches=sim[sim.index('    case CLOCK_REG:'):sim.index('    case HALFCLOCK_ID:')]
assignment=re.search(r'result\.[a-z0-9]+ = get_builtin\(op.get_int\(\), op.get_addr_offset\(\)\);',inst)[0]
source='''#include <cassert>
#include <cstdint>
#include <initializer_list>
enum { CLOCK_REG, CLOCK64_REG };
struct GPU { uint64_t now, gpu_tot_sim_cycle; uint64_t current_sim_cycle(){return now;} } gpu;
GPU *m_gpu=&gpu;
'''+signature+' get_builtin(int builtin_id,unsigned) { switch(builtin_id) {\n'+branches+'''default: assert(false);return 0;} }
union result_type {uint32_t u32;uint64_t u64;result_type():u64(0){}};
struct operand {int value;int get_int(){return value;}unsigned get_addr_offset(){return 0;}};
uint64_t get_operand_value(int id) {result_type result;operand op={id};
'''+assignment+'''return result.u64;}
int main(){
  for(uint64_t now:{0ULL,1ULL,0xffffffffULL,0x100000000ULL,0x12345678ffffffffULL})
    for(uint64_t prior:{0ULL,3ULL,0x200000000ULL}){
      gpu={now,prior};
      assert(get_operand_value(CLOCK64_REG)==now+prior);
      assert(get_operand_value(CLOCK_REG)==uint32_t(now+prior));
    }
}
'''
with tempfile.TemporaryDirectory(prefix='sm-clock-') as d:
 d=pathlib.Path(d);(d/'test.cc').write_text(source)
 subprocess.run(['g++','-std=c++14','-O1','-g','-fsanitize=address,undefined','-fno-pie','-no-pie',str(d/'test.cc'),'-o',str(d/'test')],check=True)
 subprocess.run([str(d/'test')],check=True)
print(json.dumps(dict(passed=True,cases=15,source_sha256=hashlib.sha256(source.encode()).hexdigest(),scope=__doc__)))
