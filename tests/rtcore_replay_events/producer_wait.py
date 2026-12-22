from pathlib import Path
import ast,os,subprocess,tempfile,sys
kind=sys.argv[1] if len(sys.argv)>1 else "node"
sim=Path(__file__).resolve().parents[2]
root=sim.parent.parent if sim.parent.name=="Simulator" else sim.parent
probe=root/('Experiments/Probes/rtcore_v05_'+kind+'_result_arbitration')
module=ast.parse((probe/('test_'+kind+'_result_arbitration.py')).read_text())
assignment=next(n for n in ast.walk(module) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='sources' for t in n.targets))
sources=eval(compile(ast.Expression(assignment.value),'<existing fixture sources>','eval'),{'PROBE':probe,'CUDA_SIM':sim/'src/cuda-sim'})
sources[0]=Path(__file__).with_name('producer_wait.cc' if kind=='node' else 'instance_wait.cc')
with tempfile.TemporaryDirectory(prefix='producer-dependency-') as td:
 for name,flags in [('O0',['-O0']),('O3',['-O3']),('san',['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-no-pie'])]:
  exe=Path(td)/name
  subprocess.run(['g++','-std=c++11','-Wall','-Wextra','-Werror',*flags,'-I'+str(sim/'src/cuda-sim'),'-I'+str(probe),*map(str,sources),'-o',str(exe)],check=True)
  subprocess.run([str(exe)],check=True,env=dict(os.environ,VULKAN_SIM_RTCORE_REPLAY_EVENTS='on',VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT='shared'),timeout=60)
  print(name,'PASS',flush=True)
