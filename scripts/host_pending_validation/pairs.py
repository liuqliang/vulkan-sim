#!/usr/bin/env python3
"""Serial AB/BA pilot with a preregistered SMT-load exclusion rule."""
import argparse,hashlib,json,os,statistics,subprocess,time
from pathlib import Path
from compare import signature
p=argparse.ArgumentParser();p.add_argument('--candidate',required=True,choices=['completion','occupancy','activity']);p.add_argument('--pairs',type=int,default=4);a=p.parse_args()
root=Path(__file__).resolve().parents[3];out=root/'tmp/host-pending-validation-20260927';runner=Path(__file__).with_name('run.py')
def snapshot():
 d={}
 for l in Path('/proc/stat').read_text().splitlines():
  q=l.split()
  if q and q[0].startswith('cpu') and q[0][3:].isdigit():d[int(q[0][3:])]=list(map(int,q[1:9]))
 return d
def choose():
 x=snapshot();time.sleep(2);y=snapshot();rank=[]
 for c in sorted(os.sched_getaffinity(0)):
  sib=list(map(int,Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text().split(',')))
  if c!=min(sib):continue
  busy=[100*(1-(y[k][3]-x[k][3]+y[k][4]-x[k][4])/max(1,sum(y[k])-sum(x[k]))) for k in sib];rank.append((max(busy),c))
 return min(rank)
manifest=json.loads((out/'manifest.json').read_text())
def check_build():
 paths=dict(manifest['dependencies']);paths[str(root/'vulkan-sim/lib/gcc-13.3.0/cuda-11080/release/libcudart.so')]=manifest['candidate_library_sha256']
 for name,expected in paths.items():
  if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:raise SystemExit('build changed: '+name)
check_build()
records=[];accepted=0
for attempt in range(1,13):
 if accepted>=a.pairs:break
 check_build();pre,cpu=choose();rec={'attempt':attempt,'cpu':cpu,'pretest_busy':pre,'runs':[],'accepted':False}
 order=['A','B'] if accepted%2==0 else ['B','A']
 for label in order:
  name=f'pair-{a.candidate}-{attempt:02d}-{label}';cmd=['python3',str(runner),'--name',name,'--cpu',str(cpu)]
  if a.candidate=='activity':cmd+=['--sms','16']
  if a.candidate=='occupancy':cmd+=['--pmu']
  if label=='B':cmd+=['--candidate',a.candidate]
  print('START',name,'cpu',cpu,flush=True);r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);print(r.stdout[-1000:],flush=True)
  data=json.loads((out/name/'result.json').read_text());times=dict(line.split('=') for line in data['time'].splitlines() if '=' in line)
  sibling=[v for sample in data['cpu_samples'] for k,v in sample.items() if int(k)!=cpu]
  rec['runs'].append({'label':label,'path':str(out/name),'times':{k:float(v) for k,v in times.items()},'sibling_mean':statistics.mean(sibling) if sibling else 100,'exit_code':r.returncode,'signature':signature(out/name),'affinity_violations':data['affinity_violations']})
  if r.returncode:break
 check_build()
 if len(rec['runs'])==2:
  aa,bb=sorted(rec['runs'],key=lambda x:x['label']);rec['correct']=aa['signature']==bb['signature'] and aa['exit_code']==bb['exit_code']==0
  rec['accepted']=rec['correct'] and pre<10 and all(x['sibling_mean']<6 and not x['affinity_violations'] for x in rec['runs'])
  if rec['accepted']:
   accepted+=1;rec['reductions_pct']={k:100*(aa['times'][k]-bb['times'][k])/aa['times'][k] for k in ['wall','user','system']}
 records.append(rec);(out/f'pairs-{a.candidate}.json').write_text(json.dumps({'candidate':a.candidate,'required_pairs':a.pairs,'accepted_pairs':accepted,'records':records},indent=2))
 if not rec.get('correct',False):raise SystemExit('correctness failure; stop candidate')
 print('ACCEPTED',accepted,'attempt',attempt,flush=True)
raise SystemExit(0 if accepted==a.pairs else 2)
