#!/usr/bin/env python3
"""Compile unchanged production decoder/scoreboard/collector methods with adapters.
No replacement decoder or scoreboard algorithm. Scalar operand and bank adapters
isolate dependencies; end-to-end parser/SM qualification is recorded separately.
"""
import argparse,pathlib,re,subprocess,tempfile,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--revision');p.add_argument('--output',type=pathlib.Path);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[2]
def read(path):
 return subprocess.check_output(['git','-C',str(root),'show',a.revision+':'+path],text=True) if a.revision else (root/path).read_text()
def function(text,start,end):return text[text.index(start):text.index(end,text.index(start))]
cuda=read('src/cuda-sim/cuda-sim.cc');shader=read('src/gpgpu-sim/shader.cc')
decode=function(cuda,'void ptx_instruction::set_input_output_registers() {','\nvoid function_info::add_param_name_type_size')
score=read('src/gpgpu-sim/scoreboard.cc');score=re.sub(r'^#include.*$','',score,flags=re.M)
score_header=read('src/gpgpu-sim/scoreboard.h');score_header=score_header[score_header.index('class Scoreboard {'):score_header.index('\n#endif')]
allocate=function(shader,'bool opndcoll_rfu_t::collector_unit_t::allocate(','\nvoid opndcoll_rfu_t::collector_unit_t::dispatch()')
writeback=function(shader,'bool opndcoll_rfu_t::writeback(','\nvoid opndcoll_rfu_t::dispatch_ready_cu()')
constants=sorted(set(re.findall(r'\b[A-Z][A-Z0-9_]*_OP\b',decode)) | {'LD_RAY_LAUNCH_ID_OP','LD_RAY_LAUNCH_SIZE_OP'})
text=(root/'tests/sm_operand_timing/adapters.h').read_text()
text+='\nenum{'+','.join(constants)+'};\n'+score_header+'\n'+score+'\n'+decode+'\n'+allocate+'\n'+writeback
text+='\n'+(root/'tests/sm_operand_timing/cases.cc').read_text()
# Check the actual pre_decode dispatch contract too, not just calling the helper.
ops=read('src/cuda-sim/opcodes.def')
launch_match=re.search(r'OP_DEF\(LD_RAY_LAUNCH_ID_OP,[^\n]+,0,(\d+)\)',ops)
launch_class=int(launch_match[1]) if launch_match else 0
text=text.replace('LAUNCH_ID_CLASSIFICATION',str(launch_class))
assert 'if (op_classification >= 11)' in cuda
results={}
with tempfile.TemporaryDirectory(prefix='sm-operand-timing-') as d:
 d=pathlib.Path(d);(d/'test.cc').write_text(text)
 subprocess.run(['g++','-std=c++14','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie',str(d/'test.cc'),'-o',str(d/'test')],check=True)
 for case in ((['launch_id','launch_size'] if launch_match else [])+['txl_legacy','txl_descriptors','images']):
  r=subprocess.run([str(d/'test'),case],capture_output=True,text=True)
  results[case]=dict(passed=r.returncode==0,exit_code=r.returncode,output=r.stdout+r.stderr)
result=dict(passed=all(x['passed'] for x in results.values()),revision=a.revision or 'working-tree',scope=__doc__,cases=results,production_hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in [('decoder',decode),('scoreboard',score),('collector_allocate',allocate),('collector_writeback',writeback)]})
if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
for n,r in results.items():print(n,'PASS' if r['passed'] else 'FAIL',r['output'][:350])
raise SystemExit(0 if result['passed'] else 1)
