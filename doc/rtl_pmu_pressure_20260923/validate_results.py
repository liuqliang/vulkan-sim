from pathlib import Path
import json

b=Path(__file__).resolve().parent
points=b/'points'
rows=json.loads((b/'analysis.json').read_text());assert len(rows)==9
for r in rows:
 assert r['exit']==0 and r['drained'] and r['private_conservation'],r['case']
 assert all(d['conservation']==1 for d in r['pmu']['ATTRIBUTION_SUMMARY']),r['case']
 assert all(d['invalid_snapshots']==0 for d in r['pmu']['DIAGNOSTIC']),r['case']
 assert r['images'] and r['ordered_completion']['count']>0,r['case']
 env=json.loads((points/r['case']/'environment.json').read_text())
 mesa_root=Path(env['RAYTRACER_MESA_ROOT'])
 assert mesa_root.name=='mesa' and mesa_root.parent.name==r['case']
 if r['case'].startswith('scene21'):
  primitive=next(d for d in r['final_counters']['RTCORE_V04_DSE_TYPED_RESOURCE_FINAL'] if d['target']=='primitive')
  assert primitive['issued']>0
high=next(r for r in rows if r['case']=='scene1-32x16')
assert high['cycles']==438023 and high['instructions']==549888
assert set(high['images'].values())=={'04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80'}
q=json.loads((b/'qualification.json').read_text())
assert q['observer-off-8x4']==q['scene1-8x4']
assert q['status']=='PASS' and q['matrix_passed']==len(rows)
assert q['scene1-8x4']['ordered_completion_sha256']
assert q['scene1-8x4']['event_counts']['RTCORE_V04_NATIVE_COMPLETION_INGRESS']>0
print('PASS: 9 pressure points, PMU conservation, Private139 pairing/drain, triangle coverage; observer off/on identical; 32x16 calibration qualification unchanged')
