from pathlib import Path
import json,gzip,hashlib,collections
b=Path(__file__).resolve().parent
rows=json.loads((b/'analysis.json').read_text());assert len(rows)==9
for r in rows:
 assert r['exit']==0 and r['drained'] and r['private_conservation'],r['case']
 assert all(d['conservation']==1 for d in r['pmu']['ATTRIBUTION_SUMMARY']),r['case']
 assert all(d['invalid_snapshots']==0 for d in r['pmu']['DIAGNOSTIC']),r['case']
 assert r['images'] and r['ordered_completion']['count']>0,r['case']
 env=json.loads((b/r['case']/'environment.json').read_text())
 assert env['RAYTRACER_MESA_ROOT']==str(b/r['case']/'mesa')
 if r['case'].startswith('scene21'):
  primitive=next(d for d in r['final_counters']['RTCORE_V04_DSE_TYPED_RESOURCE_FINAL'] if d['target']=='primitive')
  assert primitive['issued']>0
high=next(r for r in rows if r['case']=='scene1-32x16')
assert high['cycles']==438023 and high['instructions']==549888
assert set(high['images'].values())=={'04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80'}
q={}
markers=('RTCORE_V04_NATIVE_COMPLETION_INGRESS','RTCORE_V05_PRIVATE139_ATOMIC_READ_FIRED','RTCORE_V05_PRIVATE139_RESULT_WRITE_FIRED','RTCORE_V05_PRIVATE139_RESULT_WRITE_ACK')
for name in ('observer-off-8x4','scene1-8x4'):
 p=b/name;r=json.loads((p/'result.json').read_text());h=hashlib.sha256();counts=collections.Counter()
 with gzip.open(p/'stdout.log.gz','rt') as f:
  for line in f:
   for m in markers:
    if m+' ' in line:
     counts[m]+=1
     if m==markers[0]:h.update(line.encode())
 q[name]={'exit':r['exit'],'cycles':r['gpu_tot_sim_cycle'],'instructions':r['gpu_tot_sim_insn'],'image_sha256':list(set(r['images'].values())),'ordered_completion_sha256':h.hexdigest(),'event_counts':dict(counts)}
assert q['observer-off-8x4']==q['scene1-8x4']
q['status']='PASS';q['matrix_passed']=len(rows);q['coverage']='Same final build; PMU/arb off/on preserves cycles, instructions, image, ordered completion and selected Private139 events. All nine formal runs use private Mesa shader output directories and pass PMU accounting/Private pairing/final queue drain. Sponza uses real triangle path.'
(b/'qualification.json').write_text(json.dumps(q,indent=2)+'\n')
print('PASS: 9 pressure points, PMU conservation, Private139 pairing/drain, triangle coverage; observer off/on identical; 32x16 calibration qualification unchanged')
