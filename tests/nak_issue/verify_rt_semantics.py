"""Check exact lane outcomes as well as the simulated issue/return path."""
from collections import Counter
from pathlib import Path
import argparse
import json
import re
import struct


def flags():
    # Miss, Any-Hit, Closest-Hit, original lane. Two visible candidates on
    # lanes 3 and 12, with first-hit termination and explicit terminateRay.
    return [(int(i in (5, 8, 9, 10, 11, 14, 17, 19)),
             int(i in (0, 2, 3, 4, 6, 7, 11, 12, 16, 20)),
             int(i in (0, 1, 2, 3, 6, 7, 12, 13, 15, 16)), i)
            for i in range(21)]


def expected_samples(out, cube):
    # Physical rows are 128,64,64,64 bytes for 8,4,2,1 wide RGBA32F.
    stride = 8*128 + (4+2+1)*64
    measured = {}
    for line in (out / 'render.log').read_text().splitlines():
        if not line.startswith('SAMPLED_IMAGE_ACCESS '):
            continue
        fields = dict(item.split('=', 1) for item in line.split()[1:])
        lane = int(fields['lane'])
        assert lane not in measured and fields['levels'] == '2'
        assert int(fields['layers']) == (6 if cube else 2)
        measured[lane] = {int(v, 16) for v in fields['addresses'].split(',') if v}
        assert len(measured[lane]) == int(fields['taps'])
    assert len(measured) == 21
    pixels = []
    for i in range(21):
        lod = [-2, 0, 0.5, 1, 4][i % 5]
        taps = set()
        if cube:
            layer = 1+i%6
            mip = 1+(i//6)%2
            x, y = (3, 1) if mip == 1 else (1, 0)
        else:
            layer = 1+2*(i%2)+int((i//2)%4 >= 2)
            if i % 2:
                blend = max(.25, min(.75, lod))
                mip, x, y = 1+blend, 1.5-blend, 1.5-blend
                for base, a in [(1024, 1), (1280, 0)]:
                    for u in (a, a+1):
                        for v in (a, a+1):
                            taps.add(stride*layer + base + 64*v + 16*u)
            else:
                mip = 1+int(lod > 0.5)
                x = y = 2 if mip == 1 else 1
        if not taps:
            taps.add(stride*layer + (1024 if mip == 1 else 1280) + 64*y + 16*x)
        assert measured[i] == taps, (i, measured[i], taps)
        pixels.append((layer, mip, x, y))
    return pixels


def verify(out, hardware):
    mode = (out / 'mode').read_text().strip() if (out / 'mode').exists() else 'flags'
    lengths = mode in ('ssbo-length', 'ssbo-packed')
    passes = 4 if lengths else 1
    proc = mode in ('proc', 'proc-swap')
    has_call = mode in ('callfirst', 'calllast', 'record', 'record-swap') or proc
    pixels = [(m, a, h, x + 32 * has_call) for m, a, h, x in flags()]
    counts = [(m, a, h, int(i in (4, 18, 20))) for m, a, h, i in flags()]
    if mode.startswith('texture-'):
        pixels = expected_samples(out, mode == 'texture-cube')
    if mode == 'identity':
        pixels = [(i // 7, 7, i // 7, 7) for i in range(21)]
        counts = [(0, 1, 1, 0)] * 21
    if mode == 'image-size':
        # Odd lanes select mip 1 of 59 x 23, distinct from the launch extent.
        values = [(21, 1) if i % 2 == 0 else (29, 11) for i in range(21)]
        guard = bytes([0xa5]) * 256
        expected = b"".join(struct.pack("<II", *v) for v in values)
        assert (out / "queries.bin").read_bytes() == guard + expected + guard
    if mode == 'ssbo-array':
        data = bytearray((out / 'initial.bin').read_bytes())
        assert len(data) == 2048
        for i in range(21):
            base = 256 + (i % 2) * 1024
            value, = struct.unpack_from('<I', data, base + 8 * i)
            struct.pack_into('<II', data, base + 8 * (21 + i), value + 2000 + i,
                             [352, 408][i % 2] // 8)
        assert data == (out / 'queries.bin').read_bytes()
    if mode.startswith('ssbo-atomic'):
        data = bytearray((out / 'initial.bin').read_bytes())
        actual = (out / 'queries.bin').read_bytes()
        assert len(data) == len(actual) == 2048
        def put(slot, a, b):
            struct.pack_into('<II', data, 256 + slot * 8, a & 0xffffffff, b & 0xffffffff)
        if mode == 'ssbo-atomic':
            tickets = [struct.unpack_from('<I', actual, 256 + 8*(22+i))[0] for i in range(21)]
            assert sorted(tickets) == list(range(21)), tickets
            put(21, 21, 63)
            for i, old in enumerate(tickets):
                put(22+i, old, i+1)
                put(43+i, 0, i+1)
                put(64+i, i+5, 0)
                put(85+i, 0x80000000+i, i+2)
                put(106+i, 19 ^ 5, 0)
                put(127+i, 63, 19)
        else:
            for i in range(21):
                put(22+i, 0, -i-1)
                put(43+i, i+42, 0)
        assert actual == data, [(i, x, y) for i, (x, y) in enumerate(zip(actual, data)) if x != y][:10]
    if lengths:
        stride = 16 if mode == 'ssbo-length' else 12
        # Independent reference, including the whole-size range and the
        # binding which ends before the runtime array's member offset.
        sizes = [313, 115, 16, 1031 - 256]
        expected = bytearray([0xa5] * (passes * 1024))
        for p, size in enumerate(sizes):
            n = max(0, size - 32) // stride
            for i in range(21):
                struct.pack_into('<II', expected, 1024*p + 256 + 8*i, n, 168//8)
        actual = (out / 'queries.bin').read_bytes()
        assert actual == expected, [struct.unpack_from('<II', actual, p*1024+256)
                                    for p in range(passes)]
        log = (out / 'render.log').read_text()
        bindings = re.findall(r'GPU_DESCRIPTOR_BIND binding=4 type=1 base=(0x[0-9a-f]+) bytes=(\d+)', log)
        assert [int(size) for _, size in bindings] == sizes
        bases = [int(base, 16) for base, _ in bindings]
        assert [v - bases[-1] for v in bases] == [256, 512, 256, 0]
    if mode in ('record', 'record-swap'):
        pixels, counts = [], []
        for i in range(21):
            offset = 10 * ((i & 1) ^ (mode == 'record-swap'))
            pixels.append((10, 30 + offset if i < 18 else 20,
                           30 + offset if i < 18 else 0, 60 + offset))
            counts.append((int(i >= 18), int(i < 18), int(i < 18), 0))
    if proc:
        pixels, counts = [], []
        for i in range(21):
            which = (i & 1) ^ (mode == 'proc-swap')
            hit, parent = 30+10*which, 50+10*which
            marker = hit+100
            if i < 18:
                # Even lanes ignore the nearer candidate. Lanes 3 mod 4
                # ignore the first. Others accept both.
                kind = 1 + (i & 1)
                a = hit + marker + 18*kind + i
                b = marker + kind + (7 if kind == 1 else 21 + (90 if i%4 == 3 else 9))
                pixels.append((10, 2*(hit+marker)+3, a, b + 3*parent + 80))
            else:
                pixels.append((10, 20, 0, 3*parent + 80))
            counts.append((int(i >= 18), 0, int(i < 18), 0))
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
    live = {}
    issued_sites = Counter()
    atomic_outputs = {}
    consumed = set()
    roles = Counter()
    calls = Counter()
    edges = Counter()
    loads = set()
    accesses = Counter()
    rtir = json.loads((out / 'mesa/gpgpusimShaders/pipeline_0.native/pipeline.rtir').read_text())
    assert rtir['target_sm'] == 120 and all(s['sm'] == 120 for s in rtir['nvk_sources'].values())
    constants = set()
    bundle = (out / 'mesa/gpgpusimShaders/pipeline_0.native/pipeline.nak').read_text().splitlines()
    assert bundle[0] == 'NAK-SM120-RT-v2'
    if mode.startswith('ssbo-atomic'):
        operands = {int(row[1])*16: (set(row[11].split(',')), row[12])
                    for line in bundle if (row := line.split())[0] == 'N'}
    if proc:
        # The linker emits both Any-Hit entry points. All candidates in
        # this scene are procedural, so only the Report entry can run.
        entries = {r[1]: int(r[2]) for line in bundle if (r := line.split())[0] == 'E'}
        triangle = range(entries['__rt_sm_terminal_3'], entries['__rt_sm_report_anyhit_3'])
        assert triangle
    for line in bundle:
        fields = line.split()
        if fields[0] == 'N' and fields[5] == 'ldc.b32':
            assert fields[-2] == 'cb0' and int(fields[8]) >= 0
            if proc and int(fields[1]) in triangle:
                continue
            constants.add(int(fields[1]) * 16)
    assert constants
    targets = {inst['site']: (stage['file'], inst['args'][0]) for stage in rtir['stages']
               for fn in stage['functions'].values() for inst in fn['ops']
               if inst['role'] == 'call' and
               inst['args'][0].startswith(('__rt_sm_callable_entry_', '__rt_sm_report_anyhit_'))}
    for line in (out / 'issue').read_text().splitlines():
        event, *fields = line.split()
        f = dict(pair.split('=', 1) for pair in fields)
        key = (f['kernel'], f['uid'])
        if event == 'NAK_ISSUE':
            if proc:
                assert int(f['pc'], 16) // 16 not in triangle
            if mode.startswith('ssbo-atomic'):
                # One warp. A later issue may use a returned register only
                # once the originating native request has completed.
                sources, dst = operands[int(f['pc'], 16)]
                for reg in sources & atomic_outputs.keys():
                    producer = atomic_outputs.pop(reg)
                    assert producer not in live, (reg, producer, key)
                    consumed.add(producer)
                if f['role'] == 'global_atomic':
                    assert int(f['effect_mask'], 16) == (1 << len(pixels)) - 1
                    if dst != '-':
                        assert dst not in atomic_outputs
                        atomic_outputs[dst] = key
            if f['op'] == 'ldc.b32':
                constants.discard(int(f['pc'], 16))
            assert key not in live
            live[key] = (f['pc'], int(f['cycle']))
            roles[f['role']] += 1
            issued_sites[int(f['site']), f['op']] += 1
            if f['role'] == 'global_load' and f['op'].startswith('ld.global'):
                loads.add(int(f['site']))
                accesses[int(f['kernel']), int(f['pc'], 16), int(f['site'])] += 1
            if f['role'] == 'call' and int(f['site']) in targets:
                origin, callee = targets[int(f['site'])]
                mask = int(f['effect_mask'], 16)
                if mask:
                    edges[origin, callee, mask] += 1
                    if 'callable' in callee:
                        calls[callee] += mask.bit_count()
        elif event == 'NAK_COMPLETE':
            pc, start = live.pop(key)
            assert pc == f['pc'] and start <= int(f['cycle'])
    assert not constants, f"unissued SM120 launch constants at {sorted(constants)}"
    assert not live and roles['rt_traverse'] and roles['alu']
    if mode.startswith('texture-'):
        assert roles['txl'] == 1
        txl, = [op for fn in rtir['stages'][0]['functions'].values() for op in fn['ops']
                if op['role'] == 'txl']
        assert len(txl['args']) == 18
        fetches = {(int(row[2]), int(row[-1])): int(row[1])*16 for line in bundle
                   if (row := line.split())[0] == 'N' and row[5].startswith('ld.global.')
                   and row[5].endswith('.b64') and row[-2] == 'reg'}
        operands = [txl['args'][0], *txl['args'][10:17]]
        for i, operand in enumerate(operands):
            load, = [op for fn in rtir['stages'][0]['functions'].values() for op in fn['ops']
                     if op['op'] == 'ld.global.u64' and
                     op['args'] == [operand, f"[{txl['args'][1]}+{i*8}]"]]
            pc = fetches[load['site'], i*8]
            assert accesses[1, pc, load['site']] == 1
    if mode.startswith('ssbo-atomic'):
        kinds = ('add add cmpexch cmpexch exch min max or and xor'
                 if mode == 'ssbo-atomic' else 'min max').split()
        signed = mode.endswith('signed')
        assert not atomic_outputs and len(consumed) == len(kinds) - int(not signed)
        ptx = (out / 'mesa/gpgpusimShaders/pipeline_0/MESA_SHADER_RAYGEN_0.ptx').read_text()
        native = [(int(v[1]), v[5]) for line in bundle if (v := line.split())[0] == 'V'
                  and v[5].startswith('atom.')]
        assert len(native) == roles['global_atomic'] == len(kinds)
        assert Counter(op.split('.')[1] for _, op in native) == Counter(kinds)
        for site, op in native:
            kind = op.split('.')[1]
            assert op == f"atom.{kind}.{'i32' if signed else 'u32'}.global.a64.strong.gpu"
            assert issued_sites[site, op] == 1
            typ = 's32' if signed else 'u32' if kind in ('add', 'min', 'max') else 'b32'
            assert f"atom.global.{'cas' if kind == 'cmpexch' else kind}.{typ} " in ptx
    if mode == 'ssbo-array':
        bindings = re.findall(r'GPU_DESCRIPTOR_BIND binding=3 type=1 base=(0x[0-9a-f]+) bytes=(\d+)',
                              (out / 'render.log').read_text())
        assert [int(size) for _, size in bindings] == [352, 408]
        assert int(bindings[1][0], 16) - int(bindings[0][0], 16) == 1024
        imported = [(int(row[1]), row[-1]) for line in bundle if (row := line.split())[0] == 'V'
                    and row[2:4] == ['0', '1'] and row[-1].startswith(('r2ur', 'ld.global.', 'st.global.'))]
        assert any(op == 'r2ur' for _, op in imported)
        assert sum(op.endswith('.b64') for _, op in imported) >= 4
        assert all(issued_sites[site, op] == 1 for site, op in imported)
    if mode == 'image-size':
        # Both view queries are in the continuation after TraceRay. Match
        # offsets in functional PTX to real, issued 64-bit loads in NAK.
        check_descriptor_loads(out, rtir, bundle, accesses, [24, 64 + 24], passes)
    if lengths:
        check_descriptor_loads(out, rtir, bundle, accesses, [40, 40], passes)
    if mode in ('record', 'record-swap') or proc:
        assert len(rtir['stages']) == (7 if proc else 5)
        for stage in rtir['stages']:
            assert any(op['site'] in loads for fn in stage['functions'].values()
                       for op in fn['ops'] if op['role'] == 'global_load'), stage['file']
    target = '__rt_sm_callable_entry_' + ('0' if mode == 'callfirst' else '4')
    if proc:
        assert edges == {
            ('MESA_SHADER_RAYGEN_0.ptx', target, 0x1fffff): 1,
            ('MESA_SHADER_CALLABLE_4.ptx', '__rt_sm_callable_entry_6', 0x1fffff): 1,
            ('MESA_SHADER_INTERSECTION_5.ptx', '__rt_sm_report_anyhit_3', 0x3ffff): 2}, edges
    else:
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
        extra = (2 + 3*(i < 18)) if proc else has_call
        assert events[i, 'call'] == passes * (sum(p[:3]) + null + extra), (i, p, events[i, 'call'])
        assert launches[i, 'intersection'] == int(proc and i < 18)
        for stage, count in zip(('miss', 'any_hit', 'closest_hit', 'null'), (*p[:3], null)):
            assert launches[i, stage] == passes * count, (i, stage, launches[i, stage], count)
        assert events[i, 'image_store'] == passes and events[i, 'release'] == passes
        assert events[i, 'traverse'] >= passes
    print(json.dumps(dict(pixels=len(pixels), issued=sum(roles.values()),
                          dispatches=passes, calls=sum(events[i, 'call'] for i in range(len(pixels))),
                          callable_edges=dict(calls), compared_5060=bool(hardware))))


def check_descriptor_loads(out, rtir, bundle, accesses, expected, passes):
    ptx = (out / 'mesa/gpgpusimShaders/pipeline_0/MESA_SHADER_RAYGEN_0.ptx').read_text()
    ops = {op['site']: op for fn in rtir['stages'][0]['functions'].values()
           for op in fn['ops'] if op['role'] == 'global_load'}
    found = Counter()
    for line in bundle:
        row = line.split()
        if (row[0] != 'N' or not row[5].startswith('ld.global.')
                or not row[5].endswith('.b64') or row[-2] != 'reg'):
            continue
        site, offset = int(row[2]), int(row[-1])
        if offset not in expected or site not in ops:
            continue
        op = ops[site]
        if op['args'][-1].endswith(f'+{offset:#x}]') and op['text'] in ptx:
            pc = int(row[1]) * 16
            for kernel in range(1, passes + 1):
                assert accesses[kernel, pc, site] == 1, (kernel, pc, site)
            found[offset] += 1
    assert found == Counter(expected), (found, expected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--hardware', type=Path)
    args = parser.parse_args()
    verify(args.out, args.hardware)
