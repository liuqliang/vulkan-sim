"""Verify Scene 34's 25-source stores from a detailed strict NAK and a PTX run."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from rt_scene import require


ROOT = Path(__file__).resolve().parents[2]
EXPECTED = struct.pack('<4f', 0.75, 0.5, 0.5, 1.0)


def fields(line):
    return dict(word.split('=', 1) for word in line.split() if '=' in word)


def store_sites(nak):
    compiled = nak / 'mesa/gpgpusimShaders/pipeline_0.native'
    bundle = json.loads((compiled / 'pipeline.rtir').read_text())
    lines = {op['site']: op['line'] for stage in bundle['stages']
             for fn in stage['functions'].values() for op in fn['ops']}
    # A whole shader can reuse the same GPR in several logical image ports.
    # Compare the collector input with the distinct physical dependencies of
    # the actual linked instruction, including its last argument.
    physical = {}
    for path in compiled.glob('MESA_SHADER_*.nak'):
        for line in path.read_text().splitlines():
            if '; site=' in line:
                site = int(re.search(r'; site=(-?\d+)',line)[1])
            if line.lstrip().startswith('sim.image_deref_store '):
                args = line.split(' delay=',1)[0].split()[1:]
                require(all(re.fullmatch(r'r\d+',r) for r in args),'invalid NAK image operands')
                physical[site] = list(dict.fromkeys(args))
    stores = {}
    for line in (compiled / 'pipeline.nak').read_text().splitlines():
        row = line.split()
        if row[:1] == ['N'] and row[5] == 'sim.image_deref_store':
            sources = row[11].split(',')
            site = int(row[2])
            require(sources == physical[site], f'invalid physical sources: {line}')
            if 'nvk_sources' not in bundle:
                require(len(sources)==25,'legacy regression requires 25 distinct sources')
            stores[int(row[1]) * 16] = (site, lines[site], [int(r[1:]) for r in sources])
    require(len(stores) == 2, 'expected two image store instructions')
    return stores


def store_issues(nak, stores):
    issues, completed = {}, {}
    for line in (nak / 'issue').open():
        f = fields(line)
        pc = int(f['pc'], 16)
        if pc not in stores:
            continue
        uid, cycle = int(f['uid']), int(f['cycle'])
        if line.startswith('NAK_ISSUE '):
            require(uid not in issues and int(f['site']) == stores[pc][0] and
                    f['op'] == 'sim.image_deref_store', f'bad image issue {uid}')
            issues[uid] = dict(pc=pc, sm=int(f['sm']), mask=int(f['effect_mask'], 16), issue=cycle)
        else:
            require(line.startswith('NAK_COMPLETE ') and uid in issues and
                    issues[uid]['pc'] == pc and uid not in completed, f'bad image completion {uid}')
            completed[uid] = cycle
    require(issues.keys() == completed.keys() and {v['pc'] for v in issues.values()} == stores.keys(),
            'missing dynamic store or completion')
    for uid in issues:
        issues[uid]['complete'] = completed[uid]
    return issues


def verify_reads(log, stores, issues, probe):
    reads = defaultdict(dict)
    decoded = {}
    for line in log.open():
        if not line.startswith('SM_RESULT_EVENT ') or '"event":"rf_read"' not in line:
            continue
        row = json.loads(line.split(' ', 1)[1])
        uid = row['uid']
        if uid not in issues:
            continue
        inst = issues[uid]
        pc = inst['pc']
        regs = stores[pc][2]
        ids = [r + 1 for r in regs]
        count = row['incount']
        require(count == len(regs) and row['src'][:count] == regs and all(r == -1 for r in row['src'][count:]) and
                row['in'][:count] == ids and not any(row['in'][count:]), f'physical operands changed at {uid}')
        operand = row['operand']
        require(row['sid'] == inst['sm'] and row['mask'] == inst['mask'] and
                inst['issue'] < row['cycle'] <= inst['complete'] and row['bank'] >= 0 and
                operand not in reads[uid], f'invalid/duplicate RF grant for {uid}/{operand}')
        reads[uid][operand] = (row['cycle'], row['bank'])
        decoded[pc] = row['in'][:count]
    results = {}
    for uid, inst in issues.items():
        count = len(stores[inst['pc']][2])
        require(set(reads[uid]) == set(range(count)), f'missing RF grants for {uid}')
        slot = count-1
        inst[f'slot{slot}_read_cycle'], inst[f'slot{slot}_bank'] = reads[uid][slot]
    for pc, ids in decoded.items():
        env = dict(os.environ, ISPASS_SM_RESULT_OBSERVER='0', VULKAN_SIM_SM_FORWARDING_CANDIDATE='0')
        check = subprocess.run([probe, *map(str, ids)], check=True, capture_output=True, text=True, env=env)
        warps = {uid: inst for uid, inst in issues.items() if inst['pc'] == pc}
        results[hex(pc)] = dict(site=stores[pc][0], ptx_line=stores[pc][1], physical_sources=len(ids),
                                decoded_scoreboard_ids=ids, rf_grants=sum(len(reads[uid]) for uid in warps),
                                scoreboard=check.stdout.strip(), warps=warps)
        results[hex(pc)][f'source_{len(ids)}'] = f'r{ids[-1]-1}'
    return results


def image_extent(run):
    with (run / 'render.log').open() as log:
        for line in log:
            if line.startswith('GPU_DESCRIPTOR_BIND '):
                desc = fields(line)
                if desc['binding'] == '1' and desc['type'] == '2':
                    return int(desc['width']), int(desc['height'])
    raise ValueError('missing storage image descriptor')


def logical_pixel(lane, bit, width, height):
    cta, tid = ([int(v) for v in part.split(',')] for part in lane.split('/'))
    x, y = cta[0] * 32 + tid[0], cta[1]
    require(cta[2] == 0 and tid[1:] == [0, 0] and 0 <= tid[0] == bit < 32
            and 0 <= x < width and 0 <= y < height, f'invalid launch lane {lane}/{bit}')
    return x, y


def verify_writes(run, image_lines, issues=None, *, width, height, mixed=False):
    pixels = {(x, y) for y in range(height) for x in range(width)}
    descriptors, writes = {}, {}
    candidates = defaultdict(list)
    for line in (run / 'render.log').open():
        if line.startswith('GPU_DESCRIPTOR_BIND '):
            f = fields(line)
            if f['binding'] in ('1', '2'):
                require(f['type'] == '2' and (int(f['width']), int(f['height'])) == (width, height), 'wrong storage image')
                descriptors[int(f['binding'])] = tuple(int(f[k], 0) for k in ('base', 'offset', 'stride', 'bytes'))
        elif line.startswith('STORAGE_IMAGE_WRITE '):
            f = fields(line)
            binding, x, y = (int(f[k]) for k in ('binding', 'x', 'y'))
            key = (binding, x, y)
            require(key not in writes, f'duplicate store {key}')
            writes[key] = (int(f['line']), int(f['address'], 16), bytes.fromhex(f['data']))
        elif ' RTCORE_BOUNDARY_CANDIDATE_EVIDENCE ' in line:
            f = fields(line)
            xy = tuple(map(int, f['launch'].strip('()').split(',')))
            candidates[xy].append((f['reason'], int(f['t_bits'], 16)))
    expected_hits = [('any_hit_required', 0x40000000), ('any_hit_required', 0x40a00000),
                     ('closest_hit', 0x40a00000)]
    require(set(candidates) == pixels and all(
                hits == ([('miss', 0)] if mixed and x % 2 else expected_hits)
                for (x, _), hits in candidates.items()),
            'expected near/far any-hit followed by far closest-hit for each ray')
    require(set(descriptors) == {1, 2} and set(writes) == {(b, x, y) for b in (1, 2) for x, y in pixels},
            'incomplete image coverage')
    order = defaultdict(list)
    lanes = Counter()
    seen_addresses = set()
    for line in (run / 'events').open():
        lane, kind, src, _, _, _, _, address, size, uid, bit = line.split()
        if kind != 'image_store':
            continue
        bit = int(bit)
        x,y = logical_pixel(lane, bit, width, height)
        require(size == '16', f'invalid image write width: {line}')
        binding, pc = image_lines[int(src)]
        order[x, y].append(binding)
        address = int(address, 16)
        base, offset, stride, length = descriptors[binding]
        require(address == base + offset + y * stride + x * 16 and
                address + 16 <= base + length and address % 16 == 0 and address not in seen_addresses,
                f'store address mismatch or overlap at {binding}/{x}/{y}')
        seen_addresses.add(address)
        expected = EXPECTED
        if mixed:
            rgb = (1., 0., 1.) if x % 2 else (0.75, 0.5, 0.5)
            expected = struct.pack('<4f', *rgb, float(y * width + x + 1) if binding == 1 else 1.)
        require(writes[binding, x, y] == (int(src), address, expected), f'wrong RGBA32F write at {binding}/{x}/{y}')
        if issues is not None:
            inst = issues[int(uid)]
            require(inst['mask'] & (1 << bit) and inst['pc'] == pc, f'unbound NAK store: {line}')
            lanes[int(uid), bit] += 1
    require(set(order) == pixels and all(v == [1, 2] for v in order.values()), 'incorrect per-pixel store order')
    if issues is not None:
        require(lanes == Counter((uid, i) for uid, inst in issues.items() for i in range(32)
                                 if inst['mask'] & (1 << i)), 'unaccounted image-store lanes')
    return writes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path, help='directory containing nak/ and ptx/ captures')
    parser.add_argument('--library', type=Path, required=True, help='CUDA 11.8 simulator libcudart.so used for the run')
    parser.add_argument('--cuda', type=Path, default=os.environ.get('CUDA_INSTALL_PATH', '/usr/local/cuda-11.8'))
    args = parser.parse_args()
    nak = args.scene / 'nak'
    stores = store_sites(nak)
    issues = store_issues(nak, stores)
    library = args.library.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / 'scoreboard'
        subprocess.run(['c++', '-std=c++17', '-DCUDART_VERSION=11080', '-I', ROOT / 'src', '-I', args.cuda / 'include',
                        Path(__file__).with_name('wide_scoreboard.cc'), library, f'-Wl,-rpath,{library.parent}',
                        '-o', probe], check=True)
        result = dict(stores=verify_reads(nak / 'render.log', stores, issues, probe))
    def image_lines(run, pc_by_line):
        files = (run/'mesa/gpgpusimShaders/pipeline_0').glob('MESA_SHADER_RAYGEN_*.ptx')
        shader, = files
        mapping = {}
        for n, source in enumerate(shader.read_text().splitlines(),1):
            if source.lstrip().startswith('image_deref_store '):
                match = re.search(r',\s*([12]);\s*(?://.*)?$',source)
                require(match is not None, 'missing descriptor binding in '+source)
                mapping[n] = (int(match[1]), pc_by_line[n] if pc_by_line else None)
        require(len(mapping)==2 and {b for b,_ in mapping.values()}=={1,2},'invalid image bindings')
        return mapping
    result['images'] = {}
    width,height = image_extent(nak)
    writes = verify_writes(nak, image_lines(nak,{v[1]:pc for pc,v in stores.items()}),issues,width=width,height=height)
    baseline = args.scene/'ptx'
    reference = verify_writes(baseline,image_lines(baseline,None),width=width,height=height)
    require(writes.keys()==reference.keys() and all(writes[k][1:]==reference[k][1:] for k in writes),
            'storage image contents or addresses differ between NAK and PTX')
    for binding in (1, 2):
        pixels = [writes[binding, x, y] for y in range(height) for x in range(width)]
        result['images'][binding] = dict(pixels=len(pixels), first_address=hex(pixels[0][1]),
                                         last_address=hex(pixels[-1][1]), rgba32f=list(struct.unpack('<4f', EXPECTED)),
                                         sha256=hashlib.sha256(b''.join(p[2] for p in pixels)).hexdigest())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
