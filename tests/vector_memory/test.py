#!/usr/bin/env python3
"""Compile production width, coalescer, Local mapper and Shared bank logic.
Adapters only supply containers/configuration; expected byte sets are built by
an independent byte-by-byte oracle. --revision checks the unfixed baseline.
"""
import argparse,pathlib,re,subprocess,tempfile,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--revision');p.add_argument('--output',type=pathlib.Path);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[2]
def read(name):
 return subprocess.check_output(['git','-C',str(root),'show',a.revision+':'+name],text=True) if a.revision else (root/name).read_text()
def between(s,x,y):return s[s.index(x):s.index(y,s.index(x))]
cuda=read('src/cuda-sim/cuda-sim.cc');hw=read('src/abstract_hardware_model.cc');shader=read('src/gpgpu-sim/shader.cc')
size=between(cuda,'static unsigned datatype2size(', '\nvoid ptx_instruction::pre_decode()')
types=sorted(set(re.findall(r'\b[A-Z0-9]+(?:_[A-Z0-9]+)*_TYPE\b',size))|{'V2_TYPE','V3_TYPE','V4_TYPE'})
if 'unsigned ptx_instruction::memory_access_size() const' not in size:
 size+='\nunsigned ptx_instruction::memory_access_size() const{return datatype2size(get_type());}\n'
else:
 assert 'data_size = memory_access_size();' in cuda
 assert 'insn_data_size = pI->memory_access_size();' in cuda
coalesce=between(hw,'void warp_inst_t::memory_coalescing_arch(', '\nvoid warp_inst_t::memory_coalescing_arch_atomic(')
reduce=between(hw,'void warp_inst_t::memory_coalescing_arch_reduce_and_send(', '\nnamespace {')
local=between(shader,'unsigned shader_core_ctx::translate_local_memaddr(', '\n////////////////////////////////////////////////////////////////////////////////')
shared=between(hw,'    case shared_space:\n    case sstarr_space: {', '\n    case tex_space:')
source=(root/'tests/vector_memory/adapters.h').read_text().replace('TYPE_ENUM',','.join(types))+'\n'+size+coalesce+reduce+local+'\nvoid warp_inst_t::shared(){switch(space.get_type()){\n'+shared+'\ndefault:abort();}}\n'+(root/'tests/vector_memory/cases.cc').read_text()
with tempfile.TemporaryDirectory(prefix='vector-memory-') as d:
 d=pathlib.Path(d);(d/'test.cc').write_text(source)
 subprocess.run(['g++','-std=c++14','-O1','-g','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-pie','-no-pie',str(d/'test.cc'),'-o',str(d/'test')],check=True)
 run=subprocess.run([str(d/'test')],capture_output=True,text=True)
 result=dict(passed=run.returncode==0,revision=a.revision or 'working-tree',scope=__doc__,exit_code=run.returncode,output=run.stdout+run.stderr,production_hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in [('size',size),('coalescer',coalesce),('reduce',reduce),('local',local),('shared',shared)]})
 if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
 print(result['output']);raise SystemExit(run.returncode)
