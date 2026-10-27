#!/usr/bin/env python3
"""Actual CUDA shader -> SM -> LSU end-to-end vector memory regression."""
import argparse,collections,hashlib,json,os,pathlib,re,shutil,subprocess
HERE=pathlib.Path(__file__).resolve().parent
SIM=HERE.parents[1]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def oracle():
 h=1469598103934665603
 for mode in range(5):
  for stride in (1,8):
   if mode<2 and stride!=1:continue
   for i in range(257):
    src=i if mode<2 else i//64*64+(0 if mode==3 else (i%64+17)%64)
    for k in range(8):
     v=((((src*17)%257)*8+4+k)*12347+0x76543210)&0xffffffff if k<4 and src<257 else 0 if k<4 else 0x1234abcd if k==4 else 0xfedc3210 if k==5 else 0xa5a5a5a5
     if mode==4 and i%3==0:v=0xa5a5a5a5
     h=((h^v)*1099511628211)&0xffffffffffffffff
 return h

def masks(text):
 vectors=collections.defaultdict(list);requests=collections.defaultdict(list)
 for m in re.finditer(r'SM_VECTOR_MEMORY thread=(\d+) uid=(\d+) pc=(\d+) lane=(\d+) write=(\d+) space=(\d+) address=(0x[0-9a-f]+) bytes=(\d+)',text):
  vectors[int(m[2])].append(dict(pc=int(m[3]),lane=int(m[4]),write=int(m[5]),space=int(m[6]),address=int(m[7],16),size=int(m[8])))
 for m in re.finditer(r'SM_ACCOUNTING_COALESCED uid=(\d+) pc=(\d+) write=(\d+) address=(0x[0-9a-f]+) bytes=(\d+) lanes=([01]+) mask=([01]+)',text):
  requests[int(m[1])].append(dict(pc=int(m[2]),write=int(m[3]),address=int(m[4],16),size=int(m[5]),lanes=int(m[6],2),mask=int(m[7],2)))
 counts=collections.Counter();shared=collections.Counter();shared_warps=0;partial=0
 for uid,lanes in vectors.items():
  space=lanes[0]['space'];write=lanes[0]['write'];counts[f'{space}:{write}']+=1
  assert all(x['size']==16 and x['space']==space and x['write']==write for x in lanes)
  partial+=len(lanes)<32
  if space==3:
   banks=collections.defaultdict(set)
   for x in lanes:
    for b in range(x['address'],x['address']+16,4):banks[(b//4)%32].add(b//4)
   shared[max(map(len,banks.values()))]+=1;shared_warps+=1
   assert uid not in requests
   continue
  assert space in (2,11) and uid in requests,(uid,space)
  actual=set();local_lanes=collections.Counter()
  for r in requests[uid]:
   assert r['pc']==lanes[0]['pc'] and r['write']==write
   bs={(r['address']&~127)+b for b in range(128) if (r['mask']>>b)&1}
   assert all(r['address']<=b<r['address']+r['size'] for b in bs)
   assert not actual&bs,'duplicate coverage';actual|=bs
   if space==11:
    for b in bs:assert any(r['lanes']>>x['lane']&1 and x['address']<=b<x['address']+16 for x in lanes)
   else:
    for b in bs:
     lane=(b//4)%32;assert r['lanes']>>lane&1;local_lanes[lane]+=1
  if space==11:assert actual=={b for x in lanes for b in range(x['address'],x['address']+16)}
  else:
   # Current Local ABI interleaves 4B words across contiguous 32-thread warps.
   assert local_lanes==collections.Counter({x['lane']:16 for x in lanes}),local_lanes
   assert len(actual)==len(lanes)*16
 for space in (2,3,11):
  for write in (0,1):assert counts[f'{space}:{write}']>0,counts
 assert partial and shared=={4:50,32:50,1:20},shared
 return dict(instructions=dict(counts),partial_warp_instructions=partial,shared_service_histogram=dict(shared),shared_service_sum=sum(k*v for k,v in shared.items()),shared_warps=shared_warps)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();root=a.output.resolve();root.mkdir(parents=True,exist_ok=False)
 cuda=pathlib.Path('/usr/local/cuda-11.8');lib=SIM/'lib/gcc-13.3.0/cuda-11080/release/libcudart.so'
 clean={k:v for k,v in os.environ.items() if not k.startswith(('VULKAN_SIM_','GPGPUSIM_','PTX_','CUOBJDUMP_'))}
 env={**clean,'CUDA_INSTALL_PATH':str(cuda),'GPGPUSIM_ROOT':str(SIM),'PATH':str(cuda/'bin')+':'+clean.get('PATH',''),'LD_LIBRARY_PATH':str(lib.parent)+':'+clean.get('LD_LIBRARY_PATH',''),'CUOBJDUMP_SIM_FILE':'jj'}
 binary=root/'vectors';cmd=[str(cuda/'bin/nvcc'),'-ccbin','/usr/bin/g++-11','-std=c++14','-arch=compute_52','-code=sm_52,compute_52','--cudart','shared',str(HERE/'end_to_end.cu'),'-o',str(binary)]
 manifest=dict(status='running',simulator_commit=subprocess.check_output(['git','-C',str(SIM),'rev-parse','HEAD'],text=True).strip(),library_sha256=sha(lib),source_hashes={p.name:sha(p) for p in [HERE/'end_to_end.cu',HERE/'end_to_end.py']},compile_command=cmd,runs=[],expected_hash=oracle())
 def save():(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 save()
 with (root/'compile.log').open('w') as f:subprocess.run(cmd,env=clean,stdout=f,stderr=subprocess.STDOUT,check=True)
 ptx=subprocess.check_output([str(cuda/'bin/cuobjdump'),'--dump-ptx',str(binary)],text=True);(root/'input.ptx').write_text(ptx)
 for space in ['global','local','shared']:
  for op in ['ld','st']:assert op+'.'+space+'.v4.u32' in ptx,(op,space)
 ldd=subprocess.check_output(['ldd',str(binary)],env=env,text=True);(root/'ldd.log').write_text(ldd);assert str(lib.parent/'libcudart.so.11.0') in ldd
 configenv=json.loads((SIM/'tests/ordinary_lsu/runtime_env.json').read_text())['sram']
 reference=None
 try:
  for audit,negative in [(1,False),(0,False),(1,True)]:
   name='negative' if negative else 'audit'+str(audit);run=root/name;run.mkdir()
   for p in (SIM/'configs/tested-cfgs/SM75_RTX2060').iterdir():
    if p.is_file():shutil.copyfile(p,run/p.name)
   with (run/'gpgpusim.config').open('a') as f:f.write('\n-gpgpu_max_simulated_rt_kernels 0\n-gpgpu_perfect_inst_const_cache 0\n')
   e={**env,**configenv,'VULKAN_SIM_SM_LOCAL_AUDIT':str(audit),'VULKAN_SIM_TEST_ORDINARY_LSU_ORDER':'1','VULKAN_SIM_RTCORE_BACKEND_V1_LSU_RESPONSES':'1'}
   cpus=sorted(os.sched_getaffinity(0))[:8];cmd=['taskset','-c',','.join(map(str,cpus)),str(binary)]+(['x'] if negative else [])
   (run/'command.json').write_text(json.dumps(dict(command=cmd,environment={k:v for k,v in e.items() if clean.get(k)!=v},config_sha256={p.name:sha(p) for p in run.iterdir() if p.suffix in ['.config','.icnt']}),indent=2)+'\n')
   with (run/'run.log').open('w') as f:r=subprocess.run(cmd,cwd=run,env=e,stdout=f,stderr=subprocess.STDOUT,timeout=180)
   text=(run/'run.log').read_text()
   if negative:
    assert r.returncode==3 and 'VECTOR_ORACLE_FAIL' in text,(r.returncode,text[-2000:]);manifest['negative']=dict(exit=r.returncode,log_sha256=sha(run/'run.log'));save();continue
   assert r.returncode==0,(r.returncode,text[-3500:])
   final=re.findall(r'VECTOR_FINAL_PASS kernels=8 hash=(\d+)',text);assert final==[str(oracle())],final
   assert text.count('VECTOR_ORACLE_PASS ')==8
   cycles=list(map(int,re.findall(r'^gpu_sim_cycle = (\d+)$',text,re.M)));assert len(cycles)==8 and min(cycles)>0
   issued=re.findall(r'^gpu_tot_issued_cta = (\d+)$',text,re.M);completed=re.findall(r'^ctas_completed (\d+),',text,re.M);assert issued==completed==[str(i*5) for i in range(1,9)]
   events=[s for s in text.splitlines() if ' ORDINARY_LSU_ORDER ' in s];assert events
   phases=collections.defaultdict(dict)
   for s in events:
    fields=dict(re.findall(r'(\w+)=([^ ]+)',s));assert fields['phase'] not in phases[fields['uid']];phases[fields['uid']][fields['phase']]=fields
   writes=reads=0
   for ps in phases.values():
    if 'cache' not in ps:continue
    start=ps['cache']
    for event in ps.values():
     assert all(event[k]==start[k] for k in ('sid','address','bytes','write','kind'))
     assert int(event['cycle'])>=int(start['cycle'])
    if start['write']=='1':assert 'ack' in ps and 'writeback_l1' not in ps;writes+=1
    else:
     assert 'ack' not in ps
     assert 'writeback_l1' in ps or start['status']=='0',ps
     reads+=1
   assert writes>0
   row=dict(name=name,cycles=cycles,hash=int(final[0]),completed_ctas=40,write_acks=writes,completed_reads=reads,log_sha256=sha(run/'run.log'),events_sha256=hashlib.sha256('\n'.join(events).encode()).hexdigest())
   if audit:
    row['mask_checks']=masks(text)
    stats=run/'gpgpu_inst_stats.txt'
    values=[list(map(int,line.split(' : ')[1].split())) for line in stats.read_text().splitlines()[1:]]
    bank_services=sum(v[3] for v in values);shared_warps=sum(v[4] for v in values)
    assert bank_services==row['mask_checks']['shared_service_sum']==1820
    assert shared_warps==row['mask_checks']['shared_warps']==120
    row['shared_actual_stats']=dict(bank_services=bank_services,warp_instructions=shared_warps,sha256=sha(stats))
    # A deliberately incomplete transaction mask must fail even with correct pixels/data.
    vector_uid=re.search(r'SM_VECTOR_MEMORY thread=\d+ uid=(\d+)[^\n]* space=11 ',text)[1]
    bad=re.sub(r'(SM_ACCOUNTING_COALESCED uid='+vector_uid+r' [^\n]* mask=)([01]+)',lambda m:m[1]+'0'*len(m[2]),text,count=1)
    try:masks(bad)
    except AssertionError:row['negative_mask_oracle_rejected']=True
    else:raise AssertionError('mask verifier accepted missing bytes')
   else:assert 'SM_VECTOR_MEMORY ' not in text
   if reference:assert (cycles,final,events)==reference,'observation changed execution'
   else:reference=(cycles,final,events)
   manifest['runs'].append(row);save();print('PASS',name,cycles,flush=True)
  assert sha(lib)==manifest['library_sha256'];manifest['status']='passed';manifest['input_ptx_sha256']=sha(root/'input.ptx');manifest['binary_sha256']=sha(binary);save()
 except Exception as error:manifest['status']='failed';manifest['error']=repr(error);save();raise
if __name__=='__main__':main()
