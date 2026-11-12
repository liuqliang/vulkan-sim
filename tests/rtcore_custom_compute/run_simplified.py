#!/usr/bin/env python3
"""Bounded simplified-functional tests; no renderer/calibration batch is started.

Without --models, validate direct C++ functions without linking Verilator.
With --models, also compare all ready/valid edges against the retained RTL timing
model and exercise existing Node/Triangle and Instance consumers. Only C++ code
built here is sanitizer-instrumented; prebuilt RTL archives retain their flags.
"""
import argparse, hashlib, json, os, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--models',type=Path)
a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
src=ROOT/'src/cuda-sim';test=ROOT/'tests/rtcore_custom_compute'
commands=[];results=[]
env=dict(os.environ)
for key in ['VULKAN_SIM_RTCORE_NUMERIC_BACKEND','VULKAN_SIM_RTCORE_COMPUTE_TIMING',
            'VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY','VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY']:
    env.pop(key,None)
env['LSAN_OPTIONS']='suppressions='+str(test/'lsan.supp')
flags=['-std=c++14','-O1','-g','-Wall','-Wextra','-Werror','-Wno-unused-parameter',
       '-ffp-contract=off','-fno-fast-math','-fsanitize=address,undefined',
       '-fno-sanitize-recover=all','-fno-omit-frame-pointer','-no-pie','-pthread',
       '-ffunction-sections','-fdata-sections','-Wl,--gc-sections','-I'+str(src)]
def run(name,cmd,e=env):
    cmd=list(map(str,cmd));commands.append(dict(name=name,command=cmd))
    with (out/(name+'.log')).open('w') as f:
        subprocess.run(cmd,cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
    results.append(dict(name=name,passed=True))
run('event-comparator',['python3','-m','unittest','discover','-s',test/'render_regression','-p','test_*.py'])
run('build-numeric',['g++',*flags,'-DNUMERIC_ONLY',test/'simplified_test.cc',src/'rtcore_simplified_numeric.cc',src/'rtcore_custom_ray_codec.cc','-o',out/'numeric'])
run('numeric',[out/'numeric'])
run('build-pipeline',['g++',*flags,test/'pipeline_test.cc',src/'rtcore_simplified_numeric.cc','-o',out/'pipeline'])
run('pipeline',[out/'pipeline'])
if a.models:
    models=a.models.resolve();meta=json.loads((models/'summary.json').read_text());assert meta['passed']
    inc=Path('/opt/verilator/v5.050/share/verilator/include')
    includes=['-isystem',str(inc),'-isystem',str(inc/'vltstd')]+['-I'+str(models/k) for k in ['Aabb','Triangle','Instance']]
    libs=[models/k/('Vrtc'+k+'__ALL.a') for k in ['Aabb','Triangle','Instance']]
    objs=[]
    for name in ['verilated','verilated_threads']:
        obj=out/(name+'.o');run('build-'+name,['g++',*flags,'-Wno-error',*includes,'-c',inc/(name+'.cpp'),'-o',obj]);objs.append(obj)
    common=[src/(n+'.cc') for n in ['rtcore_custom_compute','rtcore_simplified_numeric','rtcore_custom_ray_codec']]
    run('build-stream',['g++',*flags,*includes,test/'simplified_test.cc',*common,*libs,*objs,'-o',out/'stream'])
    run('stream',[out/'stream'])
    run('build-pipeline-engine',['g++',*flags,*includes,'-DTEST_ENGINE',test/'pipeline_test.cc',*common,*libs,*objs,'-o',out/'pipeline-engine'])
    run('pipeline-engine',[out/'pipeline-engine'])
    names=['typed_primitive_kernel','typed_instance_kernel','typed_blas_decode_context','typed_node_kernel',
           'typed_stack_kernel','private_frontier_layout','short_stack_replay','short_stack_shared_codec',
           'private_state_352_codec','private_state_352_live_bridge','private_state_384_codec',
           'fetch_target_queue','request_owner_binding','timing_driver','instance_timing_driver',
           'stall_attribution','private_state_139_codec']
    extra=[src/('rtcore_v05_'+n+'.cc') for n in names]
    extra += [src/(n+'.cc') for n in ['rtcore_custom_instance','rtcore_custom_node','rtcore_custom_triangle']]
    run('build-consumers',['g++',*flags,*includes,test/'consumer_test.cc',*common,*extra,*libs,*objs,'-o',out/'consumers'])
    for mode in ['rtl','simplified']:
        for events in ['off','shadow','on']:
            e=dict(env,VULKAN_SIM_RTCORE_NUMERIC_BACKEND=mode,VULKAN_SIM_RTCORE_BACKEND_EVENTS=events)
            run('consumers-'+mode+'-'+events,[out/'consumers'],e)
    driver_sources=extra+[src/'rtcore_v05_primitive_timing_driver.cc',src/'rtcore_v05_functional_primitive_driver.cc']
    run('build-triangle-driver',['g++',*flags,*includes,test/'triangle_driver_test.cc',*common,*driver_sources,*libs,*objs,'-o',out/'triangle-driver'])
    for events in ['off','shadow','on']:
        run('triangle-driver-'+events,[out/'triangle-driver'],dict(env,VULKAN_SIM_RTCORE_BACKEND_EVENTS=events))
    assert len({(out/('triangle-driver-'+e+'.log')).read_text() for e in ['off','shadow','on']})==1
    run('build-instance',['g++',*flags,*includes,test/'instance_test.cc',*common,*extra,*libs,*objs,'-o',out/'instance'])
    for mode in ['rtl','simplified']:
        for events in ['off','shadow','on']:
            run('instance-'+mode+'-'+events,[out/'instance'],dict(env,VULKAN_SIM_RTCORE_NUMERIC_BACKEND=mode,VULKAN_SIM_RTCORE_BACKEND_EVENTS=events))
    ilogs=[(out/('instance-'+mode+'-'+event+'.log')).read_text() for mode in ['rtl','simplified'] for event in ['off','shadow','on']]
    assert len(set(ilogs))==1
    # Short synthetic stage counts verify integration, not calibrated HW latency.
    pe=dict(env,VULKAN_SIM_RTCORE_NUMERIC_BACKEND='simplified',
            VULKAN_SIM_RTCORE_COMPUTE_TIMING='pipeline',
            VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY='3',
            VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY='7')
    for events in ['off','shadow','on']:
        e=dict(pe,VULKAN_SIM_RTCORE_BACKEND_EVENTS=events)
        run('consumers-pipeline-'+events,[out/'consumers'],e)
        run('instance-pipeline-'+events,[out/'instance'],e)
    plogs=[(out/('consumers-pipeline-'+e+'.log')).read_text() for e in ['off','shadow','on']]
    assert len(set(plogs))==1
    assert all((out/('instance-pipeline-'+e+'.log')).read_text()==ilogs[0] for e in ['off','shadow','on'])
    # Analytic scene uses exact reciprocals: both modes must keep this schedule.
    logs=[(out/('consumers-'+mode+'-'+event+'.log')).read_text() for mode in ['rtl','simplified'] for event in ['off','shadow','on']]
    assert len(set(logs))==1
    run('build-reference',['g++',*flags,*includes,test/'test.cc',*common,*libs,*objs,'-o',out/'reference'])
    # Frozen corpus is a regression gate for the unchanged RTL backend only.
    dep=Path(meta['commands'][0]['cwd'])
    run('reference',[out/'reference',dep/'tests/vectors/input.txt',dep/'tests/vectors/expected.txt'],dict(env,VULKAN_SIM_RTCORE_NUMERIC_BACKEND='rtl'))
files=list(src.glob('rtcore_simplified_*'))+[src/'rtcore_custom_compute.cc',Path(__file__),test/'simplified_test.cc',test/'pipeline_test.cc',test/'triangle_driver_test.cc']
summary=dict(passed=True,scope='direct numerical functions; pure C++ II=1 AABB globally-stalled / Triangle elastic; optional retained-RTL regressions and consumers',
             models=str(a.models) if a.models else None,commands=commands,results=results,
             performance_measured=False,renderer_tested=False,full_fast_backend=False,aabb_triangle_cpp_pipeline=True,triangle_multi_owner=True,instance_timing="retained RTL FSM",
             hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('SIMPLIFIED_SUITE_PASS',len(results),out,flush=True)
