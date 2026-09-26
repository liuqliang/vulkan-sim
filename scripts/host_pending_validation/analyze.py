#!/usr/bin/env python3
"""Summarize all pilot samples; do not equate a noisy mean with a speedup."""
import json,math,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[3];out=root/'tmp/host-pending-validation-20260927'
summary={}
for name in ['completion','occupancy','activity']:
 p=out/f'pairs-{name}.json'
 if not p.exists():continue
 d=json.loads(p.read_text());accepted=[x for x in d['records'] if x['accepted']];item={'accepted_pairs':len(accepted),'attempts':len(d['records']),'all_correct':all(x.get('correct',False) for x in d['records']),'metrics':{}}
 for metric in ['wall','user','system']:
  values=[x['reductions_pct'][metric] for x in accepted]
  if not values:continue
  mean=statistics.mean(values)
  # Two-sided Student t 95% intervals for preregistered small pilot sizes.
  critical={2:12.706,3:4.303,4:3.182,5:2.776,6:2.571}.get(len(values))
  half=critical*statistics.stdev(values)/math.sqrt(len(values)) if critical else None
  item['metrics'][metric]={'mean_reduction_pct':mean,'paired_reductions_pct':values,'ci95_pct':None if half is None else [mean-half,mean+half]}
 item['decision']='inconclusive_no_promotion'
 if len(accepted)==d['required_pairs'] and item['all_correct']:
  if all(item['metrics'][k]['ci95_pct'][0]>0 for k in ['wall','user']):item['decision']='positive_pilot_requires_broader_validation'
  else:item['decision']='no_reliable_benefit_do_not_retain'
 summary[name]=item
(out/'performance-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
