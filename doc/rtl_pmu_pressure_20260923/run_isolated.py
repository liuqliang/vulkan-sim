from pathlib import Path
import os,subprocess,json,hashlib,time,re,collections,gzip,shutil
root=Path('/home/liuql/projects/graphics');base=root/'.build/rtl-pmu-pressure-20260923';wt=root/'tmp/worktrees/rtl-calibration/vulkan-sim'
settings=json.loads((root/'.build/rtl-calibration-20260923/calibrated/environment.json').read_text())
settings.update(VULKAN_SIM_RTCORE_V05_BACKEND_ATTRIBUTION_LOG='1',VULKAN_SIM_RTCORE_V05_PMU_ATTRIBUTION_CANDIDATE='1',VULKAN_SIM_RTCORE_V05_PRIVATE139_ARB_PMU_CANDIDATE='1',SIM_EXEC_MODE='perf')
cases=[(1,8,4)]+[(s,w,h) for s in (17,1,21) for w,h in ((8,4),(16,8),(32,16)) if (s,w,h)!=(1,8,4)]
(base/'plan.json').write_text(json.dumps({'baseline_commit':'b5e55d80','observation_fix':'explicit summary before _Exit; Node shared-credit occupancy','cases':cases,'fixed':'one SM; 2samples; rtl_compute_v1; unchanged units; Sponza shader0/bounces1, others shader18/bounces16; private Mesa shader directory per run','timeout_seconds_per_case':900,'settings':settings},indent=2))
for scene,w,h,control in [(1,8,4,True)]+[(s,w,h,False) for s,w,h in cases]:
 out=base/('observer-off-8x4' if control else f'scene{scene}-{w}x{h}');out.mkdir(exist_ok=True)
 if (out/'result.json').exists():continue
 env={k:v for k,v in os.environ.items() if not k.startswith(('VULKAN_SIM_','GPGPUSIM_','SIM_'))};env.update(settings)
 env.update(GPGPUSIM_ROOT=str(wt),OUTPUT_DIR=str(out/'output'),GPGPUSIM_RUN_WORK_DIR=str(out/'execution_capsule/build/linux/bin'),SIM_CPU_LIST='82',SCENE=str(scene),WIDTH=str(w),HEIGHT=str(h),SAMPLES='2',MAX_SAMPLES='2')
 overlay=out/'mesa';overlay.mkdir(exist_ok=True)
 for name in ('build','src'):
  if not (overlay/name).exists():(overlay/name).symlink_to(root/'mesa-vulkan-sim'/name,target_is_directory=True)
 (overlay/'gpgpusimShaders').mkdir(exist_ok=True)
 env['RAYTRACER_MESA_ROOT']=str(overlay)
 env['BOUNCES']='1' if scene==21 else '16'
 env['SHADER_TYPE']='0' if scene==21 else '18'
 if control:env.update(VULKAN_SIM_RTCORE_V05_PMU_ATTRIBUTION_CANDIDATE='0',VULKAN_SIM_RTCORE_V05_PRIVATE139_ARB_PMU_CANDIDATE='0')
 (out/'environment.json').write_text(json.dumps({k:v for k,v in env.items() if k in settings or k in ('SCENE','WIDTH','HEIGHT','SAMPLES','MAX_SAMPLES','GPGPUSIM_ROOT','OUTPUT_DIR','GPGPUSIM_RUN_WORK_DIR','RAYTRACER_MESA_ROOT','BOUNCES')},indent=2))
 start=time.time()
 with (out/'stdout.log').open('w') as stdout,(out/'stderr.log').open('w') as stderr:
  rc=subprocess.call(['timeout','--signal=TERM','--kill-after=15','600','taskset','-c','82','bash',str(base/'run_raytracer_isolated.sh')],env=env,stdout=stdout,stderr=stderr)
 result={'exit':rc,'wall_seconds':time.time()-start,'scene':scene,'width':w,'height':h,'images':{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'output').glob('*.ppm')},'pmu':[], 'arb_events':{},'arb_grants':{}}
 events=collections.Counter();grants=collections.Counter();markers=collections.Counter()
 with (out/'stdout.log').open(errors='replace') as f,(out/'metrics.log').open('w') as mf:
  for line in f:
   for metric in ('gpu_tot_sim_cycle','gpu_tot_sim_insn'):
    m=re.match(metric+r' = (\d+)',line)
    if m:result[metric]=int(m[1]);mf.write(line)
   if ('_FINAL ' in line and 'RTCORE_' in line) or 'RTCORE_V05_PMU_' in line or 'RTCORE_V05_BACKEND_ATTRIBUTION_' in line or 'RTCORE_V05_TIMING_CONFIG' in line or 'RTL_COMPUTE_CALIBRATION' in line:
    mf.write(line);result['pmu'].append(line.strip())
   m=re.search(r'RTCORE_V05_PRIVATE139_ARB_PMU_(EVENT|GRANT) .*?stage=(\w+)',line)
   if m:(events if m[1]=='EVENT' else grants)[m[2]]+=1
   m=re.search(r'(RTCORE_V05_[A-Z_]+) ',line)
   if m:markers[m[1]]+=1
 result.update(arb_events=dict(events),arb_grants=dict(grants),markers=dict(markers))
 (out/'result.json').write_text(json.dumps(result,indent=2))
 print(out.name,rc,result.get('gpu_tot_sim_cycle'),len(result['pmu']),flush=True)
 with (out/'stdout.log').open('rb') as src,gzip.open(out/'stdout.log.gz','wb',compresslevel=1) as dst:shutil.copyfileobj(src,dst)
 (out/'stdout.log').unlink()
 if not control and (scene,w,h)==(1,8,4):
  off=json.loads((base/'observer-off-8x4/result.json').read_text())
  assert off['exit']==0 and off['gpu_tot_sim_cycle']==result.get('gpu_tot_sim_cycle')
  assert rc==0,'PMU observation changed qualification or failed'
  assert any('conservation=1' in l for l in result['pmu']),'PMU absent or not conserved'
  assert set(result['images'].values())==set(off['images'].values()),'PMU image changed'
