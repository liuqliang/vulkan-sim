"""Link the frozen Simulator RT functions to post-RA SM75 NAK with source sites."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


# Explicit frontend contract. Unknown PTX suffixes (rounding, width, space,
# cache policy or predicate) must never select an unrelated native operation.
SUPPORTED = set("""
mov.f32 mov.b32 mov.u32 mov.b64 mov.s32 mov.u64 mov.u16
mul.f32 mul.wide.u32 mul.lo.s32 mul.lo.u64 mad.lo.u32 mad.lo.u64
add.f32 add.s32 add.u32 add.u64 sub.u32 sub.f32
xor.b32 and.b32 and.pred or.b32 or.b64 or.pred not.pred
shl.b32 shl.b64 shr.u32 shr.u64 selp.f32 selp.u32 selp.b32
setp.eq.u32 setp.ne.u32 setp.lt.u32 setp.gt.u32 setp.ge.u32 setp.le.u32
setp.eq.s32 setp.ge.s32 setp.ne.s32 setp.ne.u64
setp.eq.f32 setp.ne.f32 setp.lt.f32 setp.gt.f32 setp.ge.f32 setp.le.f32
max.f32 min.f32 neg.f32 abs.f32 rcp.approx.f32 sqrt.approx.f32 rsqrt.approx.f32
lg2.approx.f32 ex2.approx.f32 div.rn.f32
cvt.u32.s32 cvt.u64.u32 cvt.u32.u64 cvt.rn.f32.u32 cvta.local.u64
ld.param.u64 ld.global.u64 ld.global.u32 ld.global.f32 ld.global.b32 ld.global.u8
st.global.b32 st.global.v4.u32 st.global.f32 st.global.u64 st.global.u32
ld.local.b64 ld.local.u64 ld.local.u32 ld.local.b32 ld.local.f32 ld.local.s32
st.local.b64 st.local.u64 st.local.u32 st.local.b32 st.local.f32 st.local.s32
ld.f32 ld.b64 ld.u32 ld.u64 ld.b32 ld.s32 st.b32 st.f32 st.s32
bra call.uni ret exit trap membar.gl membar.cta activemask.b32 vote.sync.ballot.b32
vote.sync.any.pred rt_traverse rt_release image_deref_load image_deref_store txl
""".split())


def verify_stage(stage):
    bundle = stage.parent.with_name(stage.parent.name + '.native') / 'pipeline.nak'
    digest = hashlib.sha256(stage.read_bytes()).hexdigest()
    with bundle.open() as stream:
        if stream.readline().strip() != 'NAK-SM75-RT-v2':
            raise ValueError(f'invalid native bundle for {stage}')
        matches = [line.split()[2] for line in stream if line.startswith('S ' + stage.name + ' ')]
    if matches != [digest]:
        raise ValueError(f'NAK bundle differs from registered shader {stage}')


ADDRESS = re.compile(r'\[([^+\]\s-]+)([+-](?:0x[\da-fA-F]+|\d+))?\]')


def address_parts(text):
    match = ADDRESS.fullmatch(''.join(text.split()))
    if not match:
        raise ValueError(f'unsupported address {text}')
    return match[1], int(match[2] or '0', 0)


def normalize(fn):
    regs = {r: ('p' if ty == 'pred' else 'd' if ty.endswith('64') else 'w')
            for r, ty in fn['regs'].items()}
    params = {}
    for ix, (kind, ty, name) in enumerate(fn['args']):
        if ty not in ('u64', 'b64'):
            raise ValueError(f'unsupported argument type {ty}')
        if kind == 'reg':
            regs[name] = 'd'
        else:
            params[name] = ix
    frame = fn['local_offsets']
    register_id = {name: 'v' + str(i) for i, name in enumerate(regs)}
    builtins = {'%tid.x', '%ctaid.x', '%ctaid.y', '%ctaid.z', '%nctaid.x', '%nctaid.y'}
    def operand(s):
        s = ''.join(s.split())
        if s in register_id:
            return register_id[s]
        if s in builtins:
            return s[1:]
        if s in frame:
            return 'frame:' + str(frame[s])
        if s in params:
            return 'param:' + str(params[s])
        if s.startswith('[') and s.endswith(']'):
            base, offset = address_parts(s)
            return operand(base) + '~' + str(offset)
        if s.startswith('{') and s.endswith('}'):
            return ','.join(operand(token) for token in s[1:-1].split(','))
        if s.startswith('(') and s.endswith(')'):
            return ','.join(operand(token) for token in s[1:-1].split(',') if token) or '-'
        if re.fullmatch(r'0[fF][0-9a-fA-F]{8}', s):
            return 'i' + str(int(s[2:], 16))
        if re.fullmatch(r'-?(0x[\da-fA-F]+|\d+)', s):
            return 'i' + str(int(s, 0) & ((1 << 64) - 1))
        raise ValueError(f'unknown operand {s}')
    rows = ['REG ' + ''.join(regs.values())]
    for _, (kind, _, name) in enumerate(fn['args']):
        if kind == 'reg':
            rows.append('IN ' + register_id[name])
    for pos, inst in enumerate(fn['ops']):
        if inst['op'] not in SUPPORTED:
            raise ValueError(f"unsupported RT operation {inst['op']} at site {inst['site']}")
        args = list(inst['args'])
        if inst['role'] == 'bra':
            args = ['L' + str(fn['labels'][args[0]])]
        elif inst['role'] == 'call':
            args = [args[0], *(operand(a) for a in args[1:])]
        else:
            args = [operand(a) for a in args]
        pred = inst['pred']
        guard = ('!' if pred.startswith('!') else '') + operand(pred.lstrip('!')) if pred else '-'
        rows.append(' '.join(['OP', str(pos), str(inst['site']), inst['op'], guard, *args]))
    return rows


def check_control_flow(functions, groups):
    for name, fn in functions.items():
        nodes = {node: data for (owner, node), data in groups.items() if owner == name}
        def source(node):
            seen = set()
            while node >= 0 and nodes[node][0] < 0:
                if node in seen or nodes[node][2] != -1:
                    raise ValueError(f'invalid allocator edge in {name}')
                seen.add(node)
                node = nodes[node][1]
            return node
        if source(0) != 1:
            raise ValueError(f'wrong native entry for {name}')
        work, seen = [1], set()
        while work:
            node = work.pop()
            if node in seen:
                continue
            seen.add(node)
            inst = fn['ops'][node-1]
            if node not in nodes or nodes[node][0] != inst['site']:
                raise ValueError(f'missing live source site {inst["site"]} in {name}')
            fall = node+1 if node < len(fn['ops']) else -1
            if not inst['pred'] and inst['role'] in ('bra','exit','ret','trap'):
                fall = -1
            taken = fn['labels'][inst['args'][0]]+1 if inst['role']=='bra' else -1
            if [source(k) for k in nodes[node][1:3]] != [fall, taken]:
                raise ValueError(f'native control edges disagree at site {inst["site"]}')
            work.extend(k for k in (fall,taken) if k >= 0)
        if seen != {node for node,data in nodes.items() if data[0] >= 0}:
            raise ValueError(f'native graph contains unreachable source sites in {name}')


def link(program, physical):
    """Resolve post-RA block edges, including split edges with allocator copies."""
    groups = {}
    by_function = {}
    for stage in program['stages']:
        by_function.update(stage['functions'])
    for line in physical.splitlines():
        tag, *args = line.partition("\t")[0].split()
        if tag == 'G':
            name, node, site, fall, taken = args
            key = (name, int(node))
            if key in groups or name not in by_function:
                raise ValueError(f'invalid compiler block {key}')
            groups[key] = (int(site), int(fall), int(taken), [])
        elif tag == 'I':
            groups[key][3].append(args)
        else:
            raise ValueError(f'invalid NAK record {line}')
    check_control_flow(by_function, groups)
    starts, rows = {}, []
    for key, (_, _, _, instructions) in groups.items():
        if instructions:
            starts[key] = len(rows)
            rows.extend(instructions)
    def first(name, node):
        seen = set()
        while node >= 0 and (name, node) not in starts:
            if node in seen:
                raise ValueError(f'cycle without an instruction in {name}')
            seen.add(node)
            _, node, taken, _ = groups[name, node]
            if taken != -1:
                raise ValueError(f'empty branch in {name}')
        return -1 if node < 0 else starts[name, node]
    output = [f'E {name} {first(name, 0)}' for name in by_function]
    special = {'generic_load':'sim.ld.generic', 'generic_store':'sim.st.generic',
               'call':'sim.call', 'ret':'sim.ret', 'trap':'sim.trap', 'bra':'bra', 'exit':'exit',
               'rt_traverse':'sim.rt_traverse','rt_release':'sim.rt_release',
               'image_deref_load':'sim.image_deref_load','image_deref_store':'sim.image_deref_store',
               'txl':'sim.txl', 'vote':'vote.', 'activemask':'vote.', 'membar':'membar.',
               'local_load':'ld.local.', 'local_store':'st.local.', 'global_load':'ld.global.',
               'global_store':'st.global.'}
    out_inst = []
    for (name, node), (site, fall, taken, instrs) in groups.items():
        want = None
        role = None
        if site >= 0:
            inst = by_function[name]['ops'][node-1]
            if inst['site'] != site:
                raise ValueError(f'{name}: block provenance mismatch at {node}')
            role = inst['role']
            output.append(f'A {site} {first(name,node)}')
            want = special.get(role)
            if role == 'bra':
                dest = by_function[name]['ops'][by_function[name]['labels'][inst['args'][0]]]['site']
                output.append(f'T {site} {dest}')
            if role == 'call':
                output.append(f'C {site} {inst["args"][0]}')
        anchors = [i for i,row in enumerate(instrs) if want and
                   (row[0].startswith(want) if want.endswith('.') else row[0] == want)]
        if want and len(anchors) != 1:
            raise ValueError(f'{name} site {site} {role} has {len(anchors)} native anchors')
        for j,row in enumerate(instrs):
            index = starts[name,node]+j
            if j in anchors and row[0].startswith(('ld.', 'st.')):
                operand = inst['args'][1 if row[0].startswith('ld.') else 0]
                base, offset = address_parts(operand)
                frame = by_function[name]['local_offsets']
                mode = 'zero' if base in frame else 'reg'
                if row[-2:] != [mode,str(offset + frame.get(base,0))]:
                    raise ValueError(f'native memory displacement differs at site {site}')
            bind = site if j in anchors or (not want and j+1 == len(instrs)) else -1
            follow = index+1 if j+1<len(instrs) else first(name,fall)
            target = first(name,taken) if j in anchors and role=='bra' else -1
            if role in ('bra','call','ret','exit','trap') and j in anchors and j+1<len(instrs):
                raise ValueError(f'{name}: unexpected instructions after control')
            out_inst.append(f'N {index} {bind} {follow} {target} ' + ' '.join(row))
    return output + out_inst


def compile_program(ir_path, out):
    program = json.loads(ir_path.read_text())
    if program.get('format') != 'vsim-rtir-1':
        raise ValueError('unknown RT lowering format')
    local = Path(__file__).resolve().parents[2] / 'build/nak-sm75/src/nouveau/compiler/nak-vsim-compile'
    tool = os.environ.get('VULKAN_SIM_NAK_BRIDGE') or (str(local) if os.access(local, os.X_OK) else shutil.which('nak-vsim-compile'))
    if not tool:
        raise ValueError('missing nak-vsim-compile (set VULKAN_SIM_NAK_BRIDGE)')
    rows, declarations = [], []
    for stage in program['stages']:
        declarations.append('S ' + stage['file'] + ' ' + stage['sha256'])
        for name, fn in stage['functions'].items():
            rows.append('F ' + name)
            rows.extend(normalize(fn))
            rows.append('END')
            declarations.append('F ' + name + ' ' + str(len(fn['ops'])))
            declarations.append('J ' + str(fn['frame_bytes']))
            for symbol, offset in fn['local_offsets'].items():
                declarations.append(f'H {symbol} {offset} {fn["local"][symbol][1]}')
            publications = {a['after']: a['text'] for a in fn['annotations']}
            for ordinal, inst in enumerate(fn['ops']):
                clean = ''.join(inst['text'].split()).rstrip(';')
                declarations.append(f"P {inst['site']} {inst['role']} {clean}")
                if ordinal in publications:
                    annotation = ''.join(publications[ordinal].split()).rstrip(';')
                    declarations.append(f"M {inst['site']} {annotation}")
    normalized = out / 'pipeline.inputs'
    normalized.write_text('\n'.join(rows) + '\n')
    physical = out / 'physical.nak'
    subprocess.run([tool, str(normalized), str(physical)], check=True)
    full_ir = physical.read_text()
    listings = {name: [] for name in (s['file'] for s in program['stages'])}
    owners = {fn: s['file'] for s in program['stages'] for fn in s['functions']}
    for line in full_ir.splitlines():
        if line.startswith('G '):
            _, function, node, site, fall, taken = line.split()
            listing = listings[owners[function]]
            listing.append(f'{function} L{node}  ; site={site} fall={fall} taken={taken}')
        else:
            record, delimiter, assembly = line.partition('\t')
            if not delimiter or not assembly.strip():
                raise ValueError(f'missing physical NAK assembly for {record}')
            listing.append('    ' + assembly.strip())
    for stage, listing in listings.items():
        (out / Path(stage).with_suffix('.nak')).write_text('\n'.join(listing) + '\n')
    with (out / 'pipeline.nak').open('w') as bundle:
        bundle.write('NAK-SM75-RT-v2\n' + '\n'.join(declarations) + '\n')
        bundle.write('\n'.join(link(program, full_ir)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-stage', type=Path)
    parser.add_argument('rtir', type=Path, nargs='?')
    parser.add_argument('out', type=Path, nargs='?')
    args = parser.parse_args()
    if args.verify_stage and not args.rtir and not args.out:
        verify_stage(args.verify_stage)
    elif args.rtir and args.out and not args.verify_stage:
        compile_program(args.rtir, args.out)
    else:
        parser.error('specify a stage to verify or an RTIR input and output directory')
