#!/usr/bin/env python3
"""Bounded runtime experiment; settings are explicit benchmark inputs only."""
import argparse, hashlib, json, os, pathlib, subprocess, time, re, signal
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--backend',default='rtcore_sram');p.add_argument('--profile',action='store_true');p.add_argument('--pmu',action='store_true');p.add_argument('--candidate',default='');p.add_argument('--verify',action='store_true');p.add_argument('--perf',action='store_true');p.add_argument('--library',type=pathlib.Path);p.add_argument('--cpu',type=int,default=30);p.add_argument('--sms',type=int,default=1);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[3];out=root/'tmp/host-pending-validation-20260927'/a.name;out.mkdir(parents=True,exist_ok=False)
settings=out.parent/'settings.json'
if not settings.exists(): settings=root/'vulkan-sim/doc/host_pending_validation_20260927/settings.json'
base=json.loads(settings.read_text());env={k:v for k,v in os.environ.items() if not k.startswith(('VULKAN_SIM_','GPGPUSIM_','SIM_'))};env.update(base)
# Use existing verified renderer and Mesa artifacts, independently frozen by hash.
env.update(OUTPUT_DIR=str(out/'output'),GPGPUSIM_RUN_WORK_DIR=str(out/'execution_capsule/build/linux/bin'),SIM_CPU_LIST=str(a.cpu),VULKAN_SIM_HOST_PROFILE=str(int(a.profile)),VULKAN_SIM_RTCORE_V05_PMU_ATTRIBUTION_CANDIDATE=str(int(a.pmu)),VULKAN_SIM_HOST_PENDING_VERIFY=str(int(a.verify)))
if a.backend=='shared':
 env['VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT']='shared'
 for k in list(env):
  if k.startswith('VULKAN_SIM_RTCORE_V05_PRIVATE139_') or k in ['VULKAN_SIM_RTCORE_V05_CONTEXT480_CANDIDATE','VULKAN_SIM_RTCORE_V05_EVENT_INDEX_CANDIDATE']:env.pop(k,None)
if a.sms != 1:
 import shutil
 cfg=out/'config';shutil.copytree(base['GPGPUSIM_RUNTIME_CONFIG_DIR'],cfg)
 f=cfg/'gpgpusim.config';f.write_text(re.sub(r'(?m)^-gpgpu_n_clusters\s+\d+',f'-gpgpu_n_clusters {a.sms}',f.read_text()));env['GPGPUSIM_RUNTIME_CONFIG_DIR']=str(cfg)
if a.candidate:env['VULKAN_SIM_HOST_'+a.candidate.upper()+'_CANDIDATE']='1'
wrapper=pathlib.Path('/home/liuql/projects/graphics/tmp/host-speed-ab-20260922/run_raytracer_guarded.sh')
library_evidence={}
if a.library:
 # Stage privately; never replace a library that another process may map.
 import shutil
 library=a.library.resolve(strict=True);libdir=out/'selected-library';libdir.mkdir()
 selected=libdir/'libcudart.so';shutil.copy2(library,selected)
 for alias in ['libcudart.so.11','libcudart.so.11.0']: (libdir/alias).symlink_to('libcudart.so')
 env['HOST_PENDING_LIBRARY_DIR']=str(libdir)
 body=wrapper.read_text();needle='        setup_sim_env\n'
 if body.count(needle)!=1:raise RuntimeError('wrapper setup point changed')
 body=body.replace(needle,needle+'        export LD_LIBRARY_PATH="$HOST_PENDING_LIBRARY_DIR:$LD_LIBRARY_PATH"\n')
 wrapper=out/'selected-wrapper.sh';wrapper.write_text(body)
 library_evidence={'source':str(library),'selected':str(selected),'sha256':hashlib.sha256(selected.read_bytes()).hexdigest(),'wrapper_sha256':hashlib.sha256(wrapper.read_bytes()).hexdigest()}
cmd=['taskset','-c',str(a.cpu),'/usr/bin/time','-f','wall=%e\nuser=%U\nsystem=%S','-o',str(out/'time.txt'),'bash',str(wrapper)]
if a.perf:cmd=['perf','stat','-x,','-e','instructions:u,cycles:u,task-clock','-o',str(out/'perf.csv'),'--']+cmd
(out/'command.json').write_text(json.dumps({'command':cmd,'settings':{k:env[k] for k in base if k in env}|{k:v for k,v in env.items() if k.startswith('VULKAN_SIM_HOST_')},'backend':a.backend,'pmu':a.pmu,'library':library_evidence},indent=2))
def cpu_snapshot():
 d={}
 for line in pathlib.Path('/proc/stat').read_text().splitlines():
  q=line.split()
  if q and re.fullmatch(r'cpu\d+',q[0]):d[int(q[0][3:])]=list(map(int,q[1:9]))
 return d
siblings=pathlib.Path(f'/sys/devices/system/cpu/cpu{a.cpu}/topology/thread_siblings_list').read_text().strip()
cg=pathlib.Path('/proc/self/cgroup').read_text().strip().split('::')[-1]
quota_file=pathlib.Path('/sys/fs/cgroup'+cg)/'cpu.max'
quota=quota_file.read_text().strip() if quota_file.exists() else 'unavailable'
t=time.monotonic(); samples=[];affinity=[];libraries=set()
with (out/'stdout.log').open('wb') as o,(out/'stderr.log').open('wb') as e:
 proc=subprocess.Popen(cmd,env=env,stdout=o,stderr=e,start_new_session=True)
 while proc.poll() is None:
  prev=cpu_snapshot();time.sleep(1);cur=cpu_snapshot()
  samples.append({str(c):100*(1-(cur[c][3]-prev[c][3]+cur[c][4]-prev[c][4])/max(1,sum(cur[c])-sum(prev[c]))) for c in cur if str(c) in siblings.split(',')})
  # Verify the running renderer threads, whose own helper may change affinity.
  for stat in pathlib.Path('/proc').glob('[0-9]*/stat'):
   try:
    txt=stat.read_text();fields=txt[txt.rfind(')')+2:].split()
    if int(fields[3])!=proc.pid or '(RayTracer)' not in txt:continue
    for line in stat.parent.joinpath('maps').read_text().splitlines():
     if 'libcudart.so' in line:libraries.add(line.split()[-1])
    for tid in stat.parent.joinpath('task').iterdir():
     mask=sorted(os.sched_getaffinity(int(tid.name)))
     if mask!=[a.cpu]:affinity.append({'tid':tid.name,'mask':mask})
   except (OSError,ValueError):pass
  if time.monotonic()-t>180:
   os.killpg(proc.pid,signal.SIGKILL);break
 code=proc.wait()
log=(out/'stdout.log').read_text(errors='replace');cycles=re.findall(r'^gpu_tot_sim_cycle\s*=\s*(\d+)',log,re.M);ppm=list((out/'output').glob('*.ppm'))
if library_evidence:
 library_evidence['mapped_expected']=str(selected) in libraries and len(libraries)==1
 library_evidence['unchanged']=hashlib.sha256(selected.read_bytes()).hexdigest()==library_evidence['sha256']
result={'library':library_evidence,'exit_code':code,'cgroup':cg,'cpu_max':quota,'mapped_libraries':sorted(libraries),'cpu':a.cpu,'siblings':siblings,'cpu_samples':samples,'affinity_violations':affinity,'sms':a.sms,'elapsed':time.monotonic()-t,'cycles':cycles,'images':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in ppm},'time':(out/'time.txt').read_text() if (out/'time.txt').exists() else '', 'finals':[x for x in log.splitlines() if 'FUNCTIONAL_RESOURCE_FINAL' in x or 'KHR_LIFECYCLE_FINAL' in x]}
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['cpu_samples']}));raise SystemExit(code)
