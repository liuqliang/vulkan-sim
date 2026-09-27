#!/usr/bin/env python3
"""Bounded pristine-main versus S6 comparison; noisy wall samples never accepted."""
import hashlib,json,os,statistics,subprocess,time
from pathlib import Path
from compare import signature
root=Path(__file__).resolve().parents[3];out=root/'tmp/host-pending-validation-20260927';runner=Path(__file__).with_name('run.py');manifest=json.loads((out/'manifest.json').read_text())
libs={'A':out/'libcudart-baseline.so','B':root/'vulkan-sim/lib/gcc-13.3.0/cuda-11080/release/libcudart.so'}
expected={'A':manifest['baseline_sha256'],'B':manifest['candidate_library_sha256']}
for mode,lib in libs.items():assert hashlib.sha256(lib.read_bytes()).hexdigest()==expected[mode]
for lib,h in manifest['dependencies'].items():assert hashlib.sha256(Path(lib).read_bytes()).hexdigest()==h

def snapshot():
 return {int(q[0][3:]):list(map(int,q[1:9])) for l in Path('/proc/stat').read_text().splitlines() if (q:=l.split()) and q[0].startswith('cpu') and q[0][3:].isdigit()}
def choose():
 a=snapshot();time.sleep(3);b=snapshot();rank=[]
 for c in os.sched_getaffinity(0):
  sib=list(map(int,Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text().split(',')))
  if c!=min(sib):continue
  busy=[100*(1-(b[k][3]-a[k][3]+b[k][4]-a[k][4])/max(1,sum(b[k])-sum(a[k]))) for k in sib];rank.append({'cpu':c,'busy':max(busy),'siblings':sib})
 return sorted(rank,key=lambda x:x['busy'])[0]
record={'contrast':'pristine main ELF vs experimental ELF with only S6 enabled','preflight':[],'runs':[],'pairs':[],'wall_acceptance':'preflight <10%, sibling mean <6%, no affinity violations, identical signatures and verified ELF'}
summary=out/'net-completion.json'
def save():summary.write_text(json.dumps(record,indent=2)+'\n')
for i in range(3):
 q=choose();record['preflight'].append(q);save();print('PREFLIGHT',q,flush=True)
 if q['busy']<10:break
# If no qualifying CPU, perform only a small net-instruction diagnostic, not wall benchmark retries.
perf=q['busy']>=10;record['mode']='instruction_diagnostic' if perf else 'wall_time';save()
for pair in range(2 if perf else 4):
 q=choose();order=['A','B'] if pair%2==0 else ['B','A'];runs=[]
 for mode in order:
  name=f'net-s6-{record["mode"]}-{pair+1}-{mode}';cmd=['python3',str(runner),'--name',name,'--cpu',str(q['cpu']),'--library',str(libs[mode])]
  if mode=='B':cmd+=['--candidate','completion']
  if perf:cmd+=['--perf']
  print('START',name,'cpu',q['cpu'],flush=True);subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
  p=out/name;r=json.loads((p/'result.json').read_text());assert r['exit_code']==0 and r['library']['mapped_expected'] and r['library']['unchanged'];assert r['library']['sha256']==expected[mode]
  row={'name':name,'mode':mode,'signature':signature(p),'sibling_mean':statistics.mean(v for sample in r['cpu_samples'] for k,v in sample.items() if int(k)!=q['cpu']),'affinity_violations':r['affinity_violations'],'time':dict(l.split('=') for l in r['time'].splitlines() if '=' in l)}
  if perf:row['instructions']=int(next(l.split(',')[0] for l in (p/'perf.csv').read_text().splitlines() if ',instructions:u,' in l))
  runs.append(row);record['runs'].append(row);save()
 assert runs[0]['signature']==runs[1]['signature'];assert not any(r['affinity_violations'] for r in runs)
 record['pairs'].append({'pair':pair+1,'preflight':q,'correct':True,'accepted_wall':not perf and q['busy']<10 and all(r['sibling_mean']<6 for r in runs)});save()
if perf:
 means={m:statistics.mean(r['instructions'] for r in record['runs'] if r['mode']==m) for m in ['A','B']};record['instructions_reduction_percent']=100*(1-means['B']/means['A'])
record['accepted_wall_pairs']=sum(p['accepted_wall'] for p in record['pairs']);save();print(json.dumps({k:v for k,v in record.items() if k not in ['runs']},indent=2))
