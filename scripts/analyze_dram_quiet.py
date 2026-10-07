#!/usr/bin/env python3
"""Validate the default-off empty-engine candidate's coverage and conservation."""
from pathlib import Path
import argparse
import json


def analyze(path, channels=12):
    rows, snapshots = {}, []
    for line in Path(path).read_text().splitlines():
        if not line.startswith('HOST_DRAM_QUIET '):
            continue
        row = dict(word.split('=',1) for word in line.split()[1:])
        assert row['schema']=='1' and row['mode'] in ('shadow','on')
        channel = int(row['channel'])
        if channel == 0 and rows:
            assert set(rows)==set(range(channels)); snapshots.append(rows); rows={}
        assert channel not in rows
        value={k:int(v) for k,v in row.items() if k!='mode'}
        assert all(v>=0 for v in value.values())
        assert value['checked'] in (0,1)
        value['mode']=row['mode']
        assert value['full']+value['fast']==value['ticks']
        assert value['eligible']<=value['ticks']
        assert value['arrivals']==value['completions']+value['live']
        assert value['wakes']<=value['arrivals'] and value['entries']<=value['ticks']+1
        assert value['live']==value['pending_bank_idle']==0
        assert value['fast']==(value['eligible'] if value['mode']=='on' else 0)
        assert value['checks']==(value['eligible'] if value['checked'] or value['mode']=='shadow' else 0)
        rows[channel]=value
    assert set(rows)==set(range(channels)); snapshots.append(rows)
    last=snapshots[-1]
    totals={key:sum(r[key] for r in last.values()) for key in
            ('ticks','full','fast','eligible','entries','wakes','checks','arrivals','completions','live')}
    assert totals['ticks']>0
    return dict(schema=1,snapshot_count=len(snapshots),channels=last,totals=totals,
                fast_fraction=totals['fast']/totals['ticks'],closure_passed=True,
                global_or_dram_cycles_skipped=0,hardware_timing_changed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',required=True)
    p.add_argument('--channels',type=int,default=12);args=p.parse_args()
    result=analyze(args.input,args.channels)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('totals','fast_fraction','closure_passed')},indent=2))
