#!/usr/bin/env python3
"""Validate the actual DRAM observer and report retrospective event density."""
import argparse
import json
from pathlib import Path

EVENTS = ('latency_admit', 'request_enter', 'scheduler_transfer', 'bank_assign',
          'column_read', 'column_write', 'row_activate', 'row_precharge',
          'beat_return', 'request_complete', 'response_drain', 'timer_expire')
CLASSES = ('event', 'quiet', 'timer_only', 'live_wait')


def validate(channels, count):
    assert set(channels) == set(range(count)), 'missing or extra channel'
    for channel, data in channels.items():
        h, e, c = data['header'], data['events'], data['classes']
        assert all(v >= 0 for v in h.values())
        assert h['sample_period'] == 256
        assert set(e) == set(EVENTS), ('events', channel)
        assert all(v >= 0 for v in e.values())
        assert set(c) == set(CLASSES), ('classes', channel)
        assert sum(x['ticks'] for x in c.values()) == h['ticks']
        assert h['ticks'] > 0 and h['model_nop'] <= h['ticks']
        assert h['padding_only_ticks'] <= h['ticks']
        assert e['row_activate'] == h['model_act']
        assert e['row_precharge'] == h['model_pre']
        assert e['column_read'] == h['model_read']
        assert e['column_write'] == h['model_write']
        assert e['request_enter'] == h['model_requests']
        assert e['request_enter'] == e['request_complete'] + h['live_requests']
        assert e['column_read'] + e['column_write'] == e['beat_return'] + h['valid_beats']
        assert c['event']['ticks'] >= h['ticks'] - h['model_nop']
        assert c['event']['ticks'] <= sum(e.values())
        for name, row in c.items():
            bins = row['bins']
            assert all(v >= 0 for k, v in row.items() if k != 'bins')
            assert len(bins) == 64 and all(v >= 0 for v in bins)
            assert row['runs'] == sum(bins)
            assert row['ticks'] == row['run_ticks']
            assert 0 <= row['runs'] <= row['ticks']
            assert row['samples'] <= row['ticks'] and row['cpu_ns'] >= 0
            assert row['samples'] or row['cpu_ns'] == 0
            assert sum(n * (1 << b) for b, n in enumerate(bins)) <= row['ticks']
            assert row['ticks'] <= sum(n * ((1 << (b + 1)) - 1) for b, n in enumerate(bins))
            assert row['run_max'] <= row['ticks']
            assert bool(row['ticks']) == bool(row['run_max'])
            assert row['ticks'] <= row['runs'] * row['run_max']
            if row['runs']:
                largest = max(b for b, n in enumerate(bins) if n)
                assert (1 << largest) <= row['run_max'] < (1 << (largest + 1))
            assert row['retrospective_merge_upper'] == (0 if name == 'event' else row['ticks'] - row['runs'])


def analyze(path, count=12):
    channels, snapshots = {}, []
    for line in Path(path).read_text().splitlines():
        if not line.startswith('HOST_DRAM_EVENT_PROFILE '):
            continue
        row = dict(word.split('=', 1) for word in line.split()[1:])
        assert row['schema'] == '1'
        channel, kind = int(row['channel']), row['kind']
        if kind == 'channel':
            if channel == 0 and channels:
                validate(channels, count); snapshots.append(channels); channels = {}
            assert channel not in channels, 'duplicate channel'
            assert row['mode'] == 'observe_only'
            h = {k: int(v) for k, v in row.items() if k not in ('kind', 'mode')}
            channels[channel] = {'header': h, 'events': {}, 'classes': {}}
        elif kind == 'event':
            e = channels[channel]['events']; assert row['event'] not in e, 'duplicate event'
            e[row['event']] = int(row['count'])
        elif kind == 'class':
            c = channels[channel]['classes']; assert row['class'] not in c, 'duplicate class'
            c[row['class']] = {k: [int(x) for x in v.split(',')] if k == 'bins' else int(v)
                              for k, v in row.items() if k not in ('kind', 'class')}
        else:
            raise AssertionError('unknown record')
    validate(channels, count); snapshots.append(channels)
    last = snapshots[-1]
    totals = {name: {key: sum(d['classes'][name][key] for d in last.values())
                     for key in ('ticks', 'samples', 'cpu_ns', 'runs', 'retrospective_merge_upper')}
              for name in CLASSES}
    ticks = sum(d['header']['ticks'] for d in last.values())
    for name, row in totals.items():
        row['tick_fraction'] = row['ticks'] / ticks
        # Expand within the class, preserving missing-sample information.
        row['estimated_cpu_s'] = (row['cpu_ns'] / row['samples'] * row['ticks'] / 1e9
                                  if row['samples'] else None)
    return {'schema': 1, 'mode': 'observation_only', 'snapshot_count': len(snapshots),
            'channels': last, 'total_partition_ticks': ticks, 'classes': totals,
            'padding_only_ticks': sum(d['header']['padding_only_ticks'] for d in last.values()),
            'events': {e: sum(d['events'][e] for d in last.values()) for e in EVENTS},
            'retrospective_merge_upper': sum(totals[k]['retrospective_merge_upper'] for k in CLASSES if k != 'event'),
            'closure_passed': True, 'online_safe_skip_proven': False,
            'limitations': ['Retrospective event gaps do not predict future ingress or backpressure',
                            'Timing/statistics/status timestamp updates remain per cycle in the actual model',
                            'Diagnostic overhead and deterministic sampling bias included; no performance A/B',
                            'Latest complete per-channel snapshot selected; reports are not additive across kernels']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('input'); p.add_argument('--channels', type=int, default=12)
    p.add_argument('--output', required=True); a = p.parse_args()
    result = analyze(a.input, a.channels)
    Path(a.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('total_partition_ticks', 'classes', 'events',
                                           'padding_only_ticks', 'retrospective_merge_upper', 'closure_passed')}, indent=2))
