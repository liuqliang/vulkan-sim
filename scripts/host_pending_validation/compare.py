#!/usr/bin/env python3
import hashlib,json,re,sys
from pathlib import Path
EVENTS=set('RTCORE_V04_NATIVE_BOUNDARY_ACK RTCORE_V05_PRIVATE139_ATOMIC_READ_FIRED RTCORE_V05_PRIVATE139_FRONTIER_ATOMIC_ACCEPTED RTCORE_V05_PRIVATE139_FRONTIER_ATOMIC_FIRED RTCORE_V05_PRIVATE139_PAUSE_FRONTIER_READY RTCORE_V05_PRIVATE139_RESULT_WRITE_ACK RTCORE_V05_PRIVATE139_TARGET_DIRECT_READY RTCORE_V05_PRIVATE139_TARGET_SERVICE_READY RTCORE_V05_RESULT_COMMIT_COMPLETE RTCORE_V05_TERMINAL_ARMED RTCORE_V05_TERMINAL_LANE_RESOURCE_RELEASE RTCORE_V05_TERMINAL_OPERANDS_ISSUED RTCORE_V05_TERMINAL_OPERANDS_READY'.split())
STAT_PREFIX=('gpu_occupancy =','gpu_tot_occupancy =','Total_core_cache_stats_breakdown','Total_core_cache_fail_stats_breakdown','RT_Total_core_cache_stats_breakdown','L2_cache_bank[','L2_total_cache','L2_cache_stats_breakdown','L2_cache_stats_fail_breakdown','icnt_total_pkts_')
def signature(path):
 p=Path(path);r=json.loads((p/'result.json').read_text());events=hashlib.sha256();stats=hashlib.sha256();pmu=hashlib.sha256();n=ns=np=0
 for line in (p/'stdout.log').open('rb'):
  text=line.decode(errors='replace');q=text.split(None,2)
  if len(q)>1 and q[0]=='GPGPU-Sim' and q[1] in EVENTS:events.update(line);n+=1
  if text.lstrip('\t').startswith(STAT_PREFIX):stats.update(line);ns+=1
  if (q and q[0].startswith('RTCORE_V05_PMU_')) or (len(q)>1 and q[0]=='GPGPU-Sim' and q[1].startswith('RTCORE_V05_PMU_')):pmu.update(line);np+=1
 return dict(exit_code=r['exit_code'],cycles=r['cycles'],images=sorted(r['images'].values()),events=[n,events.hexdigest()],stats=[ns,stats.hexdigest()],pmu=[np,pmu.hexdigest()],finals=r['finals'])
if __name__=='__main__':
 a,b=map(signature,sys.argv[1:]);changed={k:[a[k],b[k]] for k in a if a[k]!=b[k]};print(json.dumps({'equal':not changed,'differences':changed,'baseline':a},indent=2));sys.exit(bool(changed))
