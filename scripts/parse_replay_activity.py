#!/usr/bin/env python3
"""Parse sampled owner-local activity. Counts are visits, never unique objects.
Inclusive phase CPU nests; exclusive phase CPU alone can be added.
Estimated totals extrapolate within each owner from its own sample fraction.
"""
import argparse
import json
from pathlib import Path

STAGES = ('advance base private139 root node result_commit address instance '
          'primitive complex boundary runtime_writes sideband pmu').split()

def parse(path):
    owners = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith('RTCORE_REPLAY_ACTIVITY '):
            raise ValueError('unexpected record')
        pairs = [token.split('=', 1) for token in line.split()[1:]]
        if len(dict(pairs)) != len(pairs):
            raise ValueError('duplicate field')
        fields = dict(pairs)
        stage = fields.pop('stage')
        if stage not in STAGES:
            raise ValueError('unknown stage')
        row = {key: int(value) for key, value in fields.items()}
        if any(value < 0 for value in row.values()):
            raise ValueError('negative counter')
        if row['schema'] != 1 or row['behavior_changed'] != 0:
            raise ValueError('invalid schema/behavior')
        by_stage = owners.setdefault(row['owner'], {})
        if stage in by_stage:
            raise ValueError('duplicate owner/stage')
        by_stage[stage] = row
    if not owners:
        raise ValueError('empty report')
    estimates = {stage: {'exclusive_cpu_seconds': 0.0, 'metrics': {}} for stage in STAGES}
    metadata = {'schema', 'owner', 'period', 'opportunities', 'samples', 'calls',
                'inclusive_ns', 'exclusive_ns', 'behavior_changed'}
    for owner, stages in owners.items():
        if set(stages) != set(STAGES):
            raise ValueError('missing stage')
        root = stages['advance']
        if root['period'] == 0 or root['samples'] > root['opportunities']:
            raise ValueError('invalid sample fraction')
        if root['samples'] == 0:
            raise ValueError('owner has no samples; shorten period')
        if root['calls'] != root['samples']:
            raise ValueError('root sample/call mismatch')
        if sum(row['exclusive_ns'] for row in stages.values()) != root['inclusive_ns']:
            raise ValueError('exclusive CPU does not close')
        weight = root['opportunities'] / root['samples']
        for stage, row in stages.items():
            if any(row[key] != root[key] for key in ('period', 'opportunities', 'samples')):
                raise ValueError('inconsistent denominator')
            if row['inclusive_ns'] < row['exclusive_ns']:
                raise ValueError('invalid nested CPU')
            if row['slot_checks'] != sum(row[k] for k in ('empty_checks', 'future_checks', 'eligible_checks')):
                raise ValueError('slot classification does not close')
            estimates[stage]['exclusive_cpu_seconds'] += row['exclusive_ns'] * weight / 1e9
            for key in row.keys() - metadata:
                metrics = estimates[stage]['metrics']
                metrics[key] = metrics.get(key, 0.0) + row[key] * weight
    return {'schema': 1, 'checks_passed': True, 'owners': owners,
            'estimated': estimates,
            'limits': ['sampled observations, not speedup',
                       'loop iterations and slot probes are not unique transactions',
                       'future means temporal eligibility only',
                       'unobserved transitions remain unknown; no skip certificate']}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = parse(args.input)
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')
