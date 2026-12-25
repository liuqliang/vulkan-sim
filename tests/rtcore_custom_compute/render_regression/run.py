#!/usr/bin/env python3
"""Two bounded full-render fixtures; no performance calibration/default change."""
import argparse, hashlib, json, os, pathlib, re, subprocess
TEST = pathlib.Path(__file__).resolve().parent
from event_compare import compare_events
# Current lifecycle checker reused from compute-shared-fsm-integration-20261111.
def current_retirement(text, summary):
    # Old REQUEST_STATE_RETIRED/REQUEST_OWNER_RELEASE markers were removed
    # with owners_quiet scanning. Verify actual admission/terminal/retire events.
    def rows(marker):
        return [dict(re.findall(r'(\w+)=([^ ]+)', line)) for line in text.splitlines()
                if 'GPGPU-Sim '+marker+' ' in line]
    admitted=rows('RTCORE_V04_ROOT_PACKET_ADMITTED')
    retired=rows('RTCORE_RESIDENT_RT_WARP_RETIRE_COMMIT')
    aliases={}
    for r in rows('RTCORE_V04_NATIVE_RESUBMIT_COMMITTED'):
        aliases[(r['owner_hw_sid'],r['warp_uid'])]=(r['owner_hw_sid'],r['previous_warp_uid'])
    def canonical(sid, uid):
        key=(sid,uid); seen=set()
        while key in aliases:
            assert key not in seen;seen.add(key);key=aliases[key]
        return key
    admissions={canonical(r['owner_hw_sid'],r['warp_uid']):r for r in admitted}
    assert len(admissions)==len(admitted)==len(retired)
    retired_keys=set()
    for r in retired:
        key=canonical(r['owner_hw_sid'],r['submit_warp_uid'])
        assert key in admissions and key not in retired_keys
        retired_keys.add(key)
        assert r['external_resources_released']==r['resident_record_released']=='1'
        assert int(r['bound_lane_mask'],0)==int(admissions[key]['active_mask'],0)
    released=set()
    for r in rows('RTCORE_V05_TERMINAL_LANE_RESOURCE_RELEASE'):
        key=(*canonical(r['owner_hw_sid'],r['warp_uid']),r['lane_id'])
        assert key not in released;released.add(key)
    assert len(released)==sum(int(r['lanes']) for r in admitted)
    for key,r in admissions.items():
        assert sum(x[:2]==key for x in released)==int(r['lanes'])
    finals=rows('RTCORE_V05_FUNCTIONAL_RESOURCE_FINAL');assert len(finals)==1
    assert finals[0]['quiescent']==finals[0]['lifecycle_conserved']=='1'
    assert summary['functional_resource_analysis']['passed']
    return dict(passed=True,admitted_warps=len(admitted),retired_warps=len(retired),released_lanes=len(released),final=finals[0])

def rows(text, marker):
    return [dict(re.findall(r'(\w+)=([^ ]+)', line)) for line in text.splitlines()
            if 'GPGPU-Sim '+marker+' ' in line]

def verify(out, pipeline):
    s=json.loads((out/'summary.json').read_text())
    text=pathlib.Path(s['full_log']).read_text()
    retirement=current_retirement(text,s)
    allowed={'missing_final_owner_release',
      'generation2_quiescence:warp_retire_count_mismatch:admitted='+str(retirement['admitted_warps'])+':retired=0'}
    assert set(s['errors']) <= allowed, s['errors']
    compute=rows(text,'LEAF_COMPUTE_FINAL')
    posts=rows(text,'LEAF_POST_FINAL')
    carriers=rows(text,'LEAF_FINAL_CARRIER')
    pipelines=rows(text,'LEAF_PIPELINE_FINAL')
    assert compute and posts and carriers
    triangle=0
    for r in compute:
        assert r['issued']==r['captured'] and int(r['input_live'])==int(r['compute_live'])==0
        if r['target']=='triangle':triangle+=int(r['issued'])
    assert triangle>0
    for r in posts:
        assert r['handoffs']==r['releases'] and int(r['live'])==0
        c=next(c for c in compute if (c['owner_hw_sid'],c['target'])==(r['owner_hw_sid'],r['target']))
        assert c['issued']==r['handoffs']
    for r in carriers:
        assert r['private_stored']==r['private_captured'] and r['memory_stored']==r['memory_captured']
    if pipeline:
        assert pipelines and max(int(r['peak']) for r in pipelines)>1
        assert sum(int(r['blocked']) for r in posts if r['target']=='triangle')>0
        for r in pipelines:
            assert r['capacity']=='7' and int(r['peak'])<=7
            assert int(r['reserved'])==int(r['pending'])==0 and int(r['output_peak'])<=1
    else:assert not pipelines
    custom=rows(text,'CUSTOM_RESOURCE_FINAL');assert len(custom)==1 and custom[0]['busy']=='0'
    starts=rows(text,'CUSTOM_TRIANGLE_START');assert len(starts)==triangle
    if pipeline:assert all(r['latency']=='7' for r in starts)
    pixels=list(map(int,(out/'render.ppm').read_text().split()[4:]))
    result=dict(passed=True,pixels=pixels,cycles=s['timing_cycle_metrics']['gpu_cycles'],
      boundary=s['boundary_analysis'],retirement=retirement,compute=compute,posts=posts,
      carriers=carriers,pipeline=pipelines,custom_starts=len(starts),
      functional_inventory=s['functional_resource_analysis'],source=s['simulator_source'],
      full_log=s['full_log'],log_sha256=hashlib.sha256(text.encode()).hexdigest())
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--simulator',type=pathlib.Path,default=TEST.parents[2])
    p.add_argument('--graphics',type=pathlib.Path,required=True)
    p.add_argument('--cross-assets',type=pathlib.Path,required=True)
    a=p.parse_args()
    ROOT=a.graphics.resolve();a.simulator=a.simulator.resolve()
    if ROOT.name == 'Simulator':
        ROOT = ROOT.parents[1] if ROOT.parent.name == 'code' else ROOT.parent
    components = ROOT / 'code/Simulator'
    if not components.is_dir():
        components = ROOT / 'Simulator' if (ROOT / 'Simulator').is_dir() else ROOT
    a.output=a.output.resolve();a.cross_assets=a.cross_assets.resolve()
    assert a.cross_assets.is_dir(), 'missing explicit cross scene assets'
    a.output.mkdir(parents=True,exist_ok=False)
    cpus=sorted(os.sched_getaffinity(0))[:4];os.sched_setaffinity(0,cpus)
    results={}
    for scene in ['triangle','cross']:
        assets=components/'RayTracingInVulkan' if scene=='triangle' else a.cross_assets
        assert assets.is_dir()
        for mode in ['fsm-off','fsm-on','pipeline-off','pipeline-on']:
            name=scene+'-'+mode;out=a.output/name
            cmd=json.loads((TEST/(scene+'-command.json')).read_text())
            for key,value in [('--output-dir',out),('--simulator-source',a.simulator),('--width',8),('--height',8 if scene=='triangle' else 1)]:
                cmd[cmd.index(key)+1]=str(value)
            settings={'VULKAN_SIM_RTCORE_NUMERIC_BACKEND':'simplified',
                'VULKAN_SIM_RTCORE_COMPUTE_TIMING':'rtl' if mode.startswith('fsm') else 'pipeline',
                'VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY':'3',
                'VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY':'7',
                'VULKAN_SIM_RTCORE_PMU_V2':'0',
                'VULKAN_SIM_RTCORE_BACKEND_EVENTS':'on' if mode.endswith('-on') else 'off'}
            for key,value in settings.items():
                for i,word in enumerate(cmd):
                    if word.startswith(key+'='):cmd[i]=key+'='+value;break
                else:cmd+=['--owned-timing-env',key+'='+value]
            env=dict(os.environ,SIM_PROFILE='custom',SIM_RUNTIME='source',
                RAYTRACING_ROOT=str(assets),EMBREE_DIR=str(components/'embree-3.13.4.x86_64.linux'),
                SIM_CPU_LIST=','.join(map(str,cpus)))
            (a.output/(name+'-command.json')).write_text(json.dumps(cmd,indent=2)+'\n')
            with (a.output/(name+'-driver.log')).open('w') as f:
                run=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=700)
            assert run.returncode in (0,1),(name,run.returncode)
            results[name]=verify(out,mode.startswith('pipeline'))
            if scene=='cross':assert results[name]['pixels']==sum(([64,128,191] if i%2==0 else [64,128,0] for i in range(8)),[])
            if mode!='fsm-off':
                for key in ['pixels','boundary']:
                    assert results[name][key]==results[scene+'-fsm-off'][key],(name,key)
            if mode.endswith('-on'):
                for key in ['cycles','pixels','boundary','compute','posts','carriers','pipeline']:
                    assert results[name][key]==results[name[:-2]+'off'][key],(name,key)
                reference=results[name[:-2]+'off']
                comparison=compare_events(pathlib.Path(reference['full_log']).read_text(),
                                          pathlib.Path(results[name]['full_log']).read_text(),
                                          pipeline=mode.startswith('pipeline'))
                (a.output/(name+'-event-comparison.json')).write_text(json.dumps(comparison,indent=2)+'\n')
            (a.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
            print(name,'PASS',results[name]['cycles'],[r for r in results[name]['pipeline'] if int(r['peak'])],flush=True)
    blocked=sum(int(p['blocked']) for name,r in results.items() if 'pipeline' in name for p in r['posts'] if p['target']=='triangle')
    assert blocked>0,'No Triangle post backpressure exercised'
    summary=dict(passed=True,process_mode='compact_l0_l1',scope='two full-render fixtures',
        default_changed=False,performance_measured=False,triangle_post_blocked_cycles=blocked,
        affinity=cpus,results=results)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('TRIANGLE_FULL_RENDER_PASS',flush=True)
if __name__=='__main__':main()
