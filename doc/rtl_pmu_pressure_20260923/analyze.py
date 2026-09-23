from pathlib import Path
import json,re,gzip,hashlib
base=Path(__file__).resolve().parent
rows=[]
for p in sorted(base.glob('scene*/result.json')):
 r=json.loads(p.read_text()); groups={}
 for line in r['pmu']:
  m=re.search(r'(RTCORE_V05_PMU_\w+) ',line)
  if not m:continue
  d=dict(re.findall(r'(\w+)=([^\s]+)',line));d={k:int(v) if v.isdigit() else v for k,v in d.items()}
  groups.setdefault(m[1].removeprefix('RTCORE_V05_PMU_'),[]).append(d)
 out={'case':p.parent.name,'exit':r['exit'],'cycles':r.get('gpu_tot_sim_cycle'),'instructions':r.get('gpu_tot_sim_insn'),'images':r['images'],'pmu':groups,'arb_pair_counts':r['arb_events'],'arb_grants':r['arb_grants']}
 if groups.get('ATTRIBUTION_SUMMARY'):
  s=groups['ATTRIBUTION_SUMMARY'][0];t=s['service_cycles'];z=s['active_zero_issue_cycles']
  assert s['conservation']==1
  assert s['issue_progress_cycles']+s['ready_not_issued_cycles']+s['no_ready_winner_cycles']==t
  assert sum(d['weight_q16'] for d in groups['ROOT'] if d['cause']!='INACTIVE')==z*65536
  out['service_cycles']=t;out['cycles_per_pixel']=out['cycles']/(r['width']*r['height']);out['issues']=s['issues'];out['issues_per_service_cycle']=s['issues']/t
  out['active_zero_issue_pct']=100*z/t
  out['root_pct_active_zero_issue']={d['cause']:100*d['weight_q16']/(z*65536) if z else 0 for d in groups['ROOT'] if d['cause']!='INACTIVE'}
  out['resources']={}
  for d in groups['RESOURCE']:
   v=dict(d);v['raw_occupancy_pct']=100*d['occupancy_integral']/d['capacity_integral'] if d['capacity_integral'] else 0
   if d['resource']=='NODE_EXECUTION':
    v['note']='Shared credits3, includes pending input reservations, pipeline and blocked results; this is credit occupancy, not ALU utilization.'
   out['resources'][d['resource']]=v
  out['direct_reasons']=sorted(groups.get('DIRECT',[]),key=lambda d:d['blocked_winners'],reverse=True)
 out['final_counters']={}
 for line in r['pmu']:
  m=re.search(r'(RTCORE_\w+_FINAL) ',line)
  if m:
   d=dict(re.findall(r'(\w+)=([^\s]+)',line));d={k:int(v) if v.isdigit() else v for k,v in d.items()}
   out['final_counters'].setdefault(m[1],[]).append(d)
 typed=out['final_counters'].get('RTCORE_V04_DSE_TYPED_RESOURCE_FINAL',[])
 out['drained']=bool(typed) and all(d['final_pending']==0 for d in typed)
 for d in typed:
  if d['target']=='node':out['cycles_per_node_issue']=d['service_cycles']/d['issued'] if d['issued'] else None
 atoms=out['final_counters'].get('RTCORE_V05_PRIVATE139_ATOMIC_PMU_FINAL',[])
 out['private_conservation']=bool(atoms) and all(d['read_grants']==d['read_returns']==d['response_accepted'] and d['write_grants']==d['write_returns']==d['write_acks'] and d['useful_bytes']==d['accepted_bytes'] and d['reads_inflight_final']==d['writes_inflight_final']==d['late_rejects']==d['stale_drops']==0 for d in atoms)
 log=p.parent/'stdout.log.gz'
 out['cache_stats']={};h=hashlib.sha256();n=0
 if log.exists():
  with gzip.open(log,'rt',errors='replace') as f:
   for line in f:
    m=re.match(r'(L[12]D?_total_cache_\w+|L2_cache_\w+_util|gpu_stall_\w+|L2_BW_total)\s*=\s*([\d.]+)',line)
    if m:out['cache_stats'][m[1]]=float(m[2])
    if 'RTCORE_V04_NATIVE_COMPLETION_INGRESS ' in line:h.update(line.encode());n+=1
  out['ordered_completion']={'count':n,'sha256':h.hexdigest()}
 out['backend_final']=[dict(re.findall(r'(\w+)=([^\s]+)',line)) for line in r['pmu'] if 'RTCORE_V05_BACKEND_ATTRIBUTION_FINAL ' in line]
 rows.append(out)
(base/'analysis.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:
 print(r['case'],'exit',r['exit'],'cycles',r['cycles'])
 if 'root_pct_active_zero_issue' in r:
  print('roots',[(k,round(v,2)) for k,v in sorted(r['root_pct_active_zero_issue'].items(),key=lambda x:-x[1])[:4]])
  print('execution',[(k,round(v.get('credit_occupancy_lower_bound_pct',v['raw_occupancy_pct']),2),v['high_water']) for k,v in r['resources'].items() if 'EXECUTION' in k])
  print('direct',r['direct_reasons'][:3])
