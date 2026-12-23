"""Link the frozen Simulator RT functions to post-RA SM120 NAK with source sites."""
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
fma.rn.f32 fma.rn.ftz.f32 fma.rz.f32 fma.rz.ftz.f32
mov.f32 mov.b32 mov.u32 mov.b64 mov.s32 mov.u64 mov.u16
mul.f32 mul.wide.u32 mul.lo.s32 mul.lo.u64 mad.lo.u32 mad.lo.u64
add.f32 add.s32 add.u32 add.u64 sub.u32 sub.f32
xor.b32 and.b32 and.pred or.b32 or.b64 or.pred not.pred
shl.b32 shl.b64 shr.b64 shr.u32 shr.u64 selp.f32 selp.u32 selp.b32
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
ld.f32 ld.b64 ld.u8 ld.u16 ld.u32 ld.u64 ld.b32 ld.s32 st.u8 st.u16 st.u32 st.b32 st.f32 st.s32
bra call.uni ret exit trap membar.gl membar.cta activemask.b32 vote.sync.ballot.b32
vote.sync.any.pred rt_traverse rt_release image_deref_load image_deref_store txl
""".split())


def verify_stage(stage):
    bundle = stage.parent.with_name(stage.parent.name + '.native') / 'pipeline.nak'
    module = stage.read_bytes()
    digest = hashlib.sha256(module).hexdigest()
    with bundle.open() as stream:
        if stream.readline().strip() != 'NAK-SM120-RT-v2':
            raise ValueError(f'invalid native bundle for {stage}')
        matches = [line.split()[2:] for line in stream if line.startswith('S ' + stage.name + ' ')]
    if len(matches) != 1 or not matches[0] or matches[0][0] != digest:
        raise ValueError(f'NAK bundle differs from registered shader {stage}')
    if b'// nvk_machine_frames=1' in module.splitlines():
        frozen = json.loads((bundle.parent / 'pipeline.rtir').read_text())
        if (frozen.get('target_sm') != 120 or
                not module.startswith(b'.version 8.7\n.target sm_120\n.address_size 64\n') or
                any(s.get('sm') != 120 for s in frozen['nvk_sources'].values())):
            raise ValueError(f'incompatible NVK compilation target for {stage}')
        resources = frozen['nak_registers']
        entry = resources['stages'][stage.name]
        counts = [resources['functions'][fn] for fn in entry['reachable']]
        budget = max(max(4, f['allocated_gprs'] + f['reserved_gprs']) for f in counts)
        if (entry['entry'] not in entry['reachable'] or entry['registers'] != budget or
            matches[0] != [digest, str(budget)] or not 4 <= budget <= 255):
            raise ValueError(f'linked register budget differs from NAK allocation for {stage}')


ADDRESS = re.compile(r'\[([^+\]\s-]+)([+-](?:0x[\da-fA-F]+|\d+))?\]')


def address_parts(text):
    match = ADDRESS.fullmatch(''.join(text.split()))
    if not match:
        raise ValueError(f'unsupported address {text}')
    return match[1], int(match[2] or '0', 0)


def normalize(fn, call_frames=False):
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
    ports = {}
    for name in regs:
        match = re.fullmatch(r'%n(\d+)_(u?[rp]\d+|b\d+)', name)
        if match:
            part, physical = match.groups()
            ports[name] = (part, physical)
            if physical.startswith('ur'): regs[name] = 'u'
            elif physical.startswith('up'): regs[name] = 'q'
            elif physical.startswith('b'): regs[name] = 'b'
    rows = ['REG ' + ''.join(regs.values())]
    if call_frames:
        types = dict(fn['regs'])
        types.update({name: ty for kind, ty, name in fn['args'] if kind == 'reg'})
        rows.extend(f'NAME {name} {types[name]}' for name in regs)
        rows.extend(f'LOCAL {name} {size}' for name, (_, size) in fn['local'].items())
    rows.extend(f'PORT {part} {physical} {register_id[name]}' for name,(part,physical) in ports.items())
    for _, (kind, _, name) in enumerate(fn['args']):
        if kind == 'reg':
            rows.append('IN ' + register_id[name])
    for pos, inst in enumerate(fn['ops']):
        if inst.get('nvk_shadow'):
            rows.append(f"OP {pos} {inst['site']} skip -")
            continue
        if 'nvk_object' in inst:
            role = inst['role']
            key = ' '.join(map(str,inst['nvk_object']))
            offset = 0
            if role.startswith('local_'):
                base, _ = address_parts(inst['args'][1 if role=='local_load' else 0])
                offset = frame[base]
            extra = ''
            guard = '-'
            if role == 'bra':
                extra = ' L' + str(fn['labels'][inst['args'][0]])
                if inst['pred']:
                    guard = ('!' if inst['pred'].startswith('!') else '') + operand(inst['pred'].lstrip('!'))
            rows.append(f"OP {pos} {inst['site']} object{'_bra' if role=='bra' else ''} {guard} {key} {offset}{extra}")
            continue
        if inst['op'] not in SUPPORTED:
            raise ValueError(f"unsupported RT operation {inst['op']} at site {inst['site']}")
        args = list(inst['args'])
        if inst['role'] == 'bra':
            label = 'L' + str(fn['labels'][args[0]])
            resume = re.fullmatch(r'nvk_part_(\d+)', args[0])
            if resume:
                if inst['pred']:
                    raise ValueError(f"predicated shader resume at site {inst['site']}")
                # Mark only the transfer emitted by vsim_abi_resume. Native
                # branches to the same block stay inside the current part.
                rows.append(f"OP {pos} {inst['site']} resume - {resume[1]} {label}")
                continue
            args = [label]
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


def link(program, physical, positions=None):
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
               'global_store':'st.global.', 'global_atomic':'atom.'}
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
            if role == 'activemask' and inst.get('nvk_object') is not None:
                want = 'bssy'
            if role == 'bra':
                dest = by_function[name]['ops'][by_function[name]['labels'][inst['args'][0]]]['site']
                output.append(f'T {site} {dest}')
            if role == 'call':
                output.append(f'C {site} {inst["args"][0]}')
        if any((row[0] == 'ldc.b32') != (row[-2] == 'cb0') for row in instrs):
            raise ValueError(f'invalid constant buffer binding at site {site}')
        offsets = [int(row[-1]) for row in instrs if row[-2] == 'cb0']
        if offsets or role == 'param_load':
            expected = {('ld.param.u64', '[__rt_launch_descriptor]'): [0x100, 0x104],
                        ('ld.param.u64', '[__vulkan_descriptor_table]'): [0x108, 0x10c],
                        ('mov.u32', '%nctaid.x'): [0x10], ('mov.u32', '%nctaid.y'): [0x14]}
            if (site < 0 or len(inst['args']) < 2 or
                    expected.get((inst['op'], inst['args'][1])) != offsets):
                raise ValueError(f'constant buffer displacement differs at site {site}')
        anchors = [i for i,row in enumerate(instrs) if want and
                   (row[0].startswith(want) if want.endswith('.') else row[0] == want)]
        if want and len(anchors) != 1:
            raise ValueError(f'{name} site {site} {role} has {len(anchors)} native anchors')
        imported = positions.get(site) if positions else None
        if imported is not None and want and anchors != [imported]:
            raise ValueError(f'NVK effect is not on its linked instruction at {site}')
        for j,row in enumerate(instrs):
            index = starts[name,node]+j
            if j in anchors and row[0].startswith(('ld.', 'st.', 'atom.')):
                operand = inst['args'][0 if row[0].startswith('st.') else 1]
                base, offset = address_parts(operand)
                frame = by_function[name]['local_offsets']
                mode = 'zero' if base in frame else 'reg'
                if row[-2:] != [mode,str(offset + frame.get(base,0))]:
                    raise ValueError(f'native memory displacement differs at site {site}')
            bind = site if (j == imported if imported is not None else (j in anchors or (not want and j+1 == len(instrs)))) else -1
            follow = index+1 if j+1<len(instrs) else first(name,fall)
            target = first(name,taken) if j in anchors and role=='bra' else -1
            if role in ('bra','call','ret','exit','trap') and j in anchors and j+1<len(instrs):
                if not (role == 'trap' and inst['pred'] and fall >= 0 and taken < 0 and
                        all(extra[0] == 'mov' for extra in instrs[j+1:])):
                    raise ValueError(f'{name}: unexpected instructions after control')
            out_inst.append(f'N {index} {bind} {follow} {target} ' + ' '.join(row))
    return output + out_inst


def emit_functional(stage):
    """Materialize this ABI's labels, layout and typed sites for CUDA-Sim."""
    ops = [inst for fn in stage['functions'].values() for inst in fn['ops']]
    layout = stage['ptx_layout']
    if len(layout) != len(ops) + 1:
        raise ValueError(f"invalid instruction layout for {stage['file']}")
    parts = []
    for inst, literal in zip(ops, layout):
        if inst['op'] not in SUPPORTED and not (inst.get('nvk_shadow') or 'nvk_object' in inst):
            raise ValueError(f"unsupported RT operation {inst['op']} at site {inst['site']}")
        guard = '@' + inst['pred'] + ' ' if inst['pred'] else ''
        args = ' ' + ', '.join(inst['args']) if inst['args'] else ''
        text = guard + inst['op'] + args + ';'
        if inst.get('text', text) != text:
            raise ValueError(f"typed RT operation differs from functional binding at site {inst['site']}")
        inst['text'] = text
        parts.extend((literal, text))
    module = (''.join(parts) + layout[-1]).encode()
    digest = hashlib.sha256(module).hexdigest()
    if stage.get('sha256', digest) != digest:
        raise ValueError(f"functional module differs from archived hash for {stage['file']}")
    stage['sha256'] = digest
    return module


def linked_resources(program, physical, allocation):
    """Caller saves release the register window. Charge the largest reachable
    linked function, including callees selected through SBT dispatch and cycles."""
    functions = {name: fn for s in program['stages'] for name, fn in s['functions'].items()}
    if functions.keys() != allocation.keys():
        raise ValueError('incomplete linked NAK register allocation')
    sites = {op['site']: op for fn in functions.values() for op in fn['ops']}
    calls = {name: set() for name in functions}
    for line in physical.splitlines():
        row = line.split('\t', 1)[0].split()
        if row[0] == 'G':
            name, site = row[1], int(row[3])
            if site >= 0 and sites[site]['role'] == 'call':
                calls[name].add(sites[site]['args'][0])
        elif row[0] == 'I':
            for operand in (row[7] + ',' + row[8]).split(','):
                if re.fullmatch(r'r\d+', operand):
                    high = int(operand[1:]) + 1
                    allocation[name]['used_gpr_extent'] = max(allocation[name]['used_gpr_extent'], high)
                    if high > allocation[name]['allocated_gprs']:
                        raise ValueError(f'{name}: physical register exceeds NAK allocation')
    entries = {}
    for s in program['stages']:
        entry, = [name for name, fn in s['functions'].items() if fn['kind'] == 'entry']
        reachable, pending = set(), [entry]
        while pending:
            name = pending.pop()
            if name not in reachable:
                reachable.add(name)
                pending.extend(calls[name])
        entries[s['file']] = dict(entry=entry, reachable=sorted(reachable),
            registers=max(max(4, allocation[n]['allocated_gprs'] + allocation[n]['reserved_gprs'])
                          for n in reachable))
    return dict(functions=allocation, stages=entries)


def compile_program(ir_path, out, functional_only=False, object_link=None):
    program = json.loads(ir_path.read_text())
    if program.get('format') not in ('vsim-rtir-1', 'vsim-rtir-2'):
        raise ValueError('unknown RT lowering format')
    if 'nvk_sources' in program and (program.get('target_sm') != 120 or
            any(s.get('sm') != 120 for s in program['nvk_sources'].values())):
        raise ValueError('expected only SM120 NVK RT stages')
    if object_link and not functional_only:
        # Keep physical allocation in the live compiler process. The native
        # linker consumes that exact stream and the original frozen input.
        frontend = Path(os.environ.get('VULKAN_SIM_NVK_COMPILER',
                        Path(__file__).resolve().parents[2] / 'build/nak-sm120/src/nouveau/vulkan/nvk-vsim-rt'))
        linker = os.environ.get('VULKAN_SIM_NVK_LINKER', frontend.parent / 'vsim/nvk-vsim-link')
        normalized, physical = out / 'pipeline.inputs', out / 'physical.nak'
        with normalized.open('w') as stream:
            for stage in program['stages']:
                for name, fn in stage['functions'].items():
                    print('F', name, file=stream)
                    print(*normalize(fn), sep='\n', file=stream)
                    print('END', file=stream)
        object_link(normalized, physical)
        subprocess.run([linker, ir_path, physical, out], check=True)
        return
    if program['format'] == 'vsim-rtir-2':
        for stage in program['stages']:
            name = stage['file']
            if Path(name).name != name or not name.endswith('.ptx'):
                raise ValueError(f'invalid RT stage filename {name}')
            (out / name).write_bytes(emit_functional(stage))
        if functional_only:
            return
    elif functional_only:
        raise ValueError('standalone functional output requires vsim-rtir-2')
    local = Path(__file__).resolve().parents[2] / 'build/nak-sm120/src/nouveau/compiler/nak-vsim-compile'
    tool = os.environ.get('VULKAN_SIM_NAK_BRIDGE') or (str(local) if os.access(local, os.X_OK) else shutil.which('nak-vsim-compile'))
    if not tool and not object_link:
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
    objects = {i['site']: i['nvk_object'] for stage in program['stages']
               for fn in stage['functions'].values() for i in fn['ops'] if 'nvk_object' in i}
    if object_link:
        if not objects: raise ValueError('NVK pipeline has no native shader instructions')
        object_link(normalized,physical)
    elif objects:
        raise ValueError('NVK objects require their live stage compiler')
    else:
        subprocess.run([tool, str(normalized), str(physical)], check=True)
    header, sep, full_ir = physical.read_text().partition('\n')
    if not sep or header != 'NVK-RT 2 sm=120':
        raise ValueError('expected the NVK compiler with the Simulator RT ABI extension')
    previous = None
    receipts, positions = {}, {}
    group_index = 0
    code = []
    allocation = {}
    for line in full_ir.splitlines():
        if line.startswith('R '):
            _, name, gprs, reserved = line.split()
            if name in allocation or not 0 < int(gprs) <= 255 - int(reserved):
                raise ValueError(f'invalid linked NAK allocation {line}')
            allocation[name] = dict(allocated_gprs=int(gprs), reserved_gprs=int(reserved), used_gpr_extent=0)
            continue
        if line.startswith('G '):
            previous = int(line.split()[3])
            group_index = 0
        if line.startswith('O '):
            _, origin, opcode = line.split()
            site = int(origin)
            if site != previous or site in receipts or site not in objects:
                raise ValueError(f'invalid imported shader instruction {line}')
            sid,part,ordinal = objects[site]
            original = program['nvk_sources'][str(sid)]['parts'][part]['ops'][ordinal]
            expected = 'bra' if original=='exit' else original
            if opcode != expected:
                raise ValueError(f'NVK site {site} selected {original}, linked {opcode}')
            receipts[site] = opcode
            positions[site] = group_index
        else:
            code.append(line)
            if line.startswith('I '): group_index += 1
    live = {int(l.split()[3]) for l in code if l.startswith('G ')} & objects.keys()
    if receipts.keys() != live:
        raise ValueError(f'linked shader lost native instructions {sorted(live-receipts.keys())[:8]}')
    full_ir = '\n'.join(code)
    if object_link:
        resources = linked_resources(program, full_ir, allocation)
        program['nak_registers'] = resources
        declarations = [line + ' ' + str(resources['stages'][line.split()[1]]['registers'])
                        if line.startswith('S ') else line for line in declarations]
    if objects:
        for stage in program['stages']:
            for fn in stage['functions'].values():
                for inst in fn['ops']:
                    if 'nvk_image' not in inst: continue
                    sid,part,ordinal = inst['nvk_image']
                    origin = program['nvk_sources'][str(sid)]['parts'][part]['ops'][ordinal]
                    service = {'image_deref_store':'vsim_image_store', 'image_deref_load':'vsim_image_load',
                               'txl':'vsim_texture_lod'}[inst['role']]
                    if origin.split('.')[:2] != ['sim',service]:
                        raise ValueError(f'NVK image source differs at {sid}/{part}/{ordinal}')
        program['nvk_link'] = [[site,*objects[site],op] for site,op in sorted(receipts.items())]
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
    declarations.extend('V ' + ' '.join(map(str,row)) for row in program.get('nvk_link',[]))
    with (out / 'pipeline.nak').open('w') as bundle:
        bundle.write('NAK-SM120-RT-v2\n' + '\n'.join(declarations) + '\n')
        bundle.write('\n'.join(link(program, full_ir, positions)) + '\n')
    if program['format'] == 'vsim-rtir-2':
        (out / 'pipeline.rtir').write_text(json.dumps(program, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-stage', type=Path)
    parser.add_argument('--functional-only', action='store_true', help='emit functional RT PTX only')
    parser.add_argument('rtir', type=Path, nargs='?')
    parser.add_argument('out', type=Path, nargs='?')
    args = parser.parse_args()
    if args.verify_stage and not args.rtir and not args.out and not args.functional_only:
        verify_stage(args.verify_stage)
    elif args.rtir and args.out and not args.verify_stage:
        compile_program(args.rtir, args.out, args.functional_only)
    else:
        parser.error('specify a stage to verify or an RTIR input and output directory')
