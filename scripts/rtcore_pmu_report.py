#!/usr/bin/env python3
"""Render candidate PMU summaries without replaying scheduling or cause walks."""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

TARGETS = {'Node', 'Triangle', 'Procedural', 'Instance', 'FrontierControl'}
FAMILIES = ['EXEC', 'PRIVATE', 'MEMORY', 'COMMIT', 'CONTROL', 'BOUNDARY', 'INITIALIZATION']
RELATIONS = ['SINGLE', 'AND', 'OR', 'MIXED']
MISSING = ['HOOK_MISSING', 'UNKNOWN_PROVIDER', 'BUDGET', 'CYCLE', 'DEPTH']


def integer(row, key):
    value = int(row[key], 0)
    assert 0 <= value < 1 << 64, (key, value)
    return value


def build_report(lines):
    rows = collections.defaultdict(dict)
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode())
        match = re.search(r'\b(PMU_V2_\w+) ', line)
        if not match:
            continue
        marker = match[1]
        if not ('FINAL' in marker or marker.startswith('PMU_V2_CAUSAL_')):
            continue
        row = dict(re.findall(r'(\w+)=([^ ]+)', line.strip()))
        owner = integer(row, 'owner_hw_sid')
        if marker == 'PMU_V2_FACT_PROBE_FINAL':
            assert row['target'] in TARGETS and integer(row, 'schema') >= 15
            key = owner, row['target']
        elif marker.startswith('PMU_V2_CAUSAL_'):
            assert row['target'] in TARGETS and integer(row, 'window') < 2
            suffix = ('families', 'relation') if marker.endswith('JOINT') else ('missing',) if marker.endswith('UNKNOWN') else ('leaf',)
            key = (owner, integer(row, 'window'), row['target'], *(row[k] for k in suffix))
        elif marker == 'PMU_V2_RESOURCE_FINAL':
            key = owner, integer(row, 'window'), row['point'], row['resource']
        elif marker in {'PMU_V2_L1_SERVICE_FINAL', 'PMU_V2_BACKEND_SERVICE_FINAL'}:
            key = owner, integer(row, 'window'), row['service']
        elif marker == 'PMU_V2_WORK_SOURCE_FINAL':
            key = owner, row['source']
        else:
            continue
        assert key not in rows[marker], ('duplicate summary', marker, key)
        rows[marker][key] = row
    finals = rows['PMU_V2_FACT_PROBE_FINAL']
    assert finals, 'missing completed PMU summary'
    owners = sorted({owner for owner, target in finals})
    result = []
    for owner in owners:
        assert {target for sid, target in finals if sid == owner} == TARGETS
        for target in sorted(TARGETS):
            row = finals[owner, target]
            assert row['valid'] == '1' and integer(row, 'unclocked') == 0
            clocks = integer(row, 'clocks')
            assert clocks == integer(row, 'last_cycle') - integer(row, 'first_cycle') + 1
            assert integer(row, 'work_cycles') <= clocks
            for window, prefix in [(0, ''), (1, 'work_')]:
                count = integer(row, prefix + 'slots')
                classes = {name: integer(row, prefix + name) for name in ['filled', 'backend', 'supply', 'unresolved']}
                assert sum(classes.values()) == count
                joint = []
                unknown = []
                for key, r in rows['PMU_V2_CAUSAL_JOINT'].items():
                    if key[:3] != (owner, window, target):
                        continue
                    mask, relation = integer(r, 'families'), integer(r, 'relation')
                    assert 0 < mask < 128 and relation < len(RELATIONS)
                    joint.append(dict(families=[name for bit, name in enumerate(FAMILIES) if mask & (1 << bit)], relationship=RELATIONS[relation], slots=integer(r, 'slots')))
                for key, r in rows['PMU_V2_CAUSAL_UNKNOWN'].items():
                    if key[:3] != (owner, window, target):
                        continue
                    mask = integer(r, 'missing')
                    assert 0 < mask < 32
                    unknown.append(dict(diagnostics=[name for bit, name in enumerate(MISSING) if mask & (1 << bit)], slots=integer(r, 'slots')))
                known = sum(r['slots'] for r in joint)
                missing = sum(r['slots'] for r in unknown)
                assert known + missing == classes['backend']
                if not window:
                    assert known == integer(row, 'backend_known') and missing == integer(row, 'backend_unknown')
                result.append(dict(owner=owner, target=target, window='RTWork' if window else 'Full', slots=count, classes=classes, shares={k: v / count if count else None for k, v in classes.items()}, joint=joint, unknown=unknown))
    stocks = list(rows['PMU_V2_RESOURCE_FINAL'].values())
    services = list(rows['PMU_V2_L1_SERVICE_FINAL'].values()) + list(rows['PMU_V2_BACKEND_SERVICE_FINAL'].values())
    assert len(stocks) == len(owners) * 2 * 2 * 18 and len(services) == len(owners) * 2 * (12 + 66)
    for row in stocks:
        assert row['invalid'] == '0'
        acquired, released, live = (integer(row, k) for k in ['acquired', 'released', 'live'])
        assert acquired - released == live == 0 and integer(row, 'prebooked') == 0
    for row in services:
        assert row['invalid'] == '0'
        window = integer(row, 'window')
        anchor = finals[integer(row, 'owner_hw_sid'), 'Node']
        count = integer(anchor, 'work_cycles' if window else 'clocks')
        assert integer(row, 'covered_cycles') + integer(row, 'uncovered_cycles') == count
    return dict(schema='rt_backend_v1_pmu_summary_v1', status='completed_summary_conserved', source_log_sha256=digest.hexdigest(), owner_count=len(owners), operation_slot_boundary='actual Scheduler-to-target input reservation', hardware_acceptance=False, counters=result, resource_stocks=stocks, services=services, limitations=['Unknown/truncation remain explicit; no arbitration or cause walk is rerun.', 'Service coverage is per original receiver; this report does not infer Cache internals or fault recovery.', 'Completed summaries and source hashes do not replace semantic, memory-effect and actual-order verification.'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('log', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.log.open() as stream:
        report = build_report(stream)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
