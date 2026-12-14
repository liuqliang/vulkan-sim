"""Check exact lane outcomes as well as the simulated issue/return path."""
from collections import Counter
from pathlib import Path
import argparse
import json
import struct


def flags():
    # Miss, Any-Hit, Closest-Hit, original lane. Two visible candidates on
    # lanes 3 and 12, with first-hit termination and explicit terminateRay.
    return [(int(i in (5, 8, 9, 10, 11, 14, 17, 19)),
             int(i in (0, 2, 3, 4, 6, 7, 11, 12, 16, 20)),
             int(i in (0, 1, 2, 3, 6, 7, 12, 13, 15, 16)), i)
            for i in range(21)]


def verify(out, hardware):
    mode = (out / 'mode').read_text().strip() if (out / 'mode').exists() else 'flags'
    has_call = mode in ('callfirst', 'calllast', 'record', 'record-swap')
    pixels = [(m, a, h, x + 32 * has_call) for m, a, h, x in flags()]
    counts = [(m, a, h, int(i in (4, 18, 20))) for m, a, h, i in flags()]
    if mode == 'identity':
        pixels = [(i // 7, 7, i // 7, 7) for i in range(21)]
        counts = [(0, 1, 1, 0)] * 21
    if mode in ('record', 'record-swap'):
        pixels, counts = [], []
        for i in range(21):
            offset = 10 * ((i & 1) ^ (mode == 'record-swap'))
            pixels.append((10, 30 + offset if i < 18 else 20,
                           30 + offset if i < 18 else 0, 60 + offset))
            counts.append((int(i >= 18), int(i < 18), int(i < 18), 0))
    expected = b''.join(struct.pack('<4f', *p) for p in pixels)
    for path in [out / 'result.bin'] + ([hardware] if hardware else []):
        data = path.read_bytes()
        if data != expected:
            for i, (a, b) in enumerate(zip(data, expected)):
                if a != b:
                    lane = i // 16
                    raise ValueError((path, lane, struct.unpack_from('<4f', data, lane*16),
                                      pixels[lane]))
            raise ValueError((path, len(data), len(expected)))
    live = set()
    roles = Counter()
    calls = Counter()
    loads = set()
    rtir = json.loads((out / 'mesa/gpgpusimShaders/pipeline_0.native/pipeline.rtir').read_text())
    targets = {inst['site']: inst['args'][0] for stage in rtir['stages']
               for fn in stage['functions'].values() for inst in fn['ops']
               if inst['role'] == 'call' and inst['args'][0].startswith('__rt_sm_callable_entry_')}
    for line in (out / 'issue').read_text().splitlines():
        event, *fields = line.split()
        f = dict(pair.split('=', 1) for pair in fields)
        key = (f['kernel'], f['uid'])
        if event == 'NAK_ISSUE':
            assert key not in live
            live.add(key)
            roles[f['role']] += 1
            if f['role'] == 'global_load' and f['op'].startswith('ld.global'):
                loads.add(int(f['site']))
            if f['role'] == 'call' and int(f['site']) in targets:
                calls[targets[int(f['site'])]] += int(f['effect_mask'], 16).bit_count()
        elif event == 'NAK_COMPLETE':
            live.remove(key)
    assert not live and roles['rt_traverse'] and roles['alu']
    if mode in ('record', 'record-swap'):
        assert len(rtir['stages']) == 5
        for stage in rtir['stages']:
            assert any(op['site'] in loads for fn in stage['functions'].values()
                       for op in fn['ops'] if op['role'] == 'global_load'), stage['file']
    target = '__rt_sm_callable_entry_' + ('0' if mode == 'callfirst' else '4')
    assert calls == ({target: len(pixels)} if has_call else {}), calls
    events = Counter()
    for line in (out / 'events').read_text().splitlines():
        fields = line.split()
        events[int(fields[-1]), fields[1]] += 1
    launches = Counter()
    for line in (out / 'render.log').open():
        if 'RTCORE_SHADER_CONTINUATION_CALL_FRAME_LAUNCH ' in line:
            f = dict(pair.split('=', 1) for pair in line.split() if '=' in pair)
            for lane in range(len(pixels)):
                if int(f['cohort_lane_mask'], 16) & (1 << lane):
                    stage = ('null' if int(f['cohort_shader_id']) == 0xffffffff
                             else f['validated_entry_stage'])
                    launches[lane, stage] += 1
    for i, p in enumerate(counts):
        null = p[3]
        assert events[i, 'call'] == sum(p[:3]) + null + has_call, (i, p, events[i, 'call'])
        for stage, count in zip(('miss', 'any_hit', 'closest_hit', 'null'), (*p[:3], null)):
            assert launches[i, stage] == count, (i, stage, launches[i, stage], count)
        assert events[i, 'image_store'] == 1 and events[i, 'release'] == 1
        assert events[i, 'traverse'] >= 1
    print(json.dumps(dict(pixels=len(pixels), issued=sum(roles.values()),
                          calls=sum(sum(p[:3]) for p in counts), callable_edges=dict(calls), compared_5060=bool(hardware))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--hardware', type=Path)
    args = parser.parse_args()
    verify(args.out, args.hardware)
