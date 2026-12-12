"""Check linked register admission and paired Local CALL traffic in an RT capture."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from rt_scene import require

AREA = '__rt_call_save_area'
PRED = '%__rt_call_save_pred'


def transfers(ops, call, step):
    """Return slot -> (register, width, site) in the contiguous CALL sequence."""
    result = {}
    i = call + step
    while 0 <= i < len(ops):
        op = ops[i]
        kind = 'local_store' if step < 0 else 'local_load'
        if op['role'] != kind:
            break
        if step < 0:
            addr, reg = op['args']
        else:
            reg, addr = op['args']
        slot = re.fullmatch(r'\[__rt_call_save_area\+(\d+)\]', addr)
        if not slot:
            break
        offset = int(slot[1])
        width = int(re.search(r'(\d+)$', op['op'])[1]) // 8
        i += step
        if reg == PRED:
            convert = ops[i]
            if step < 0:
                require(convert['op'] == 'selp.u32' and convert['args'][:3] == [PRED, '1', '0'],
                        'invalid predicate save')
                reg = convert['args'][3]
            else:
                require(convert['op'] == 'setp.ne.u32' and convert['args'][1:] == [PRED, '0'],
                        'invalid predicate restore')
                reg = convert['args'][0]
            i += step
        require(offset not in result and offset % width == 0, 'aliased or misaligned save slot')
        result[offset] = reg, width, op['site']
    return result


def check(run):
    require(json.loads((run/'run.json').read_text())['exit_code'] == 0, 'render failed')
    directory = run/'mesa/gpgpusimShaders/pipeline_0.native'
    program = json.loads((directory/'pipeline.rtir').read_text())
    save_pairs, covered = [], set()
    static_calls = 0
    for stage in program['stages']:
        for name, fn in stage['functions'].items():
            if fn['kind'] == 'func':
                require(fn['args'] == [['reg', 'b64', '%__rt_param_block']], f'{name}: CALL signature')
            ops = fn['ops']
            area = fn['local'].get(AREA, (0, 0))[1]
            for i, op in enumerate(ops):
                if op['role'] != 'call':
                    continue
                static_calls += 1
                before, after = transfers(ops, i, -1), transfers(ops, i, 1)
                require(before.keys() == after.keys(), f'{name}: unmatched CALL slots')
                end = 0
                for offset in sorted(before):
                    reg, width, store = before[offset]
                    require(end <= offset and offset + width <= area and
                            after[offset][:2] == (reg, width), f'{name}: broken save/restore {reg}')
                    end = offset + width
                    load = after[offset][2]
                    save_pairs.append((store, load, width))
                    covered.update((store, load))
            for op in ops:
                if any(AREA in arg for arg in op['args']):
                    require(op['site'] in covered, f'{name}: orphan save or restore')
    issued, lanes = Counter(), Counter()
    moves = 0
    with (run/'issue').open('rb') as trace:
        for line in trace:
            if not line.startswith(b'NAK_ISSUE '):
                continue
            if b' op=bmov.' in line:
                moves += 1
            if b' op=st.local.' not in line and b' op=ld.local.' not in line:
                continue
            fields = dict(token.split(b'=', 1) for token in line.split()[1:])
            site = int(fields[b'site'])
            if site in covered:
                issued[site] += 1
                lanes[site] += int(fields[b'effect_mask'], 16).bit_count()
    for store, load, _ in save_pairs:
        require(lanes[store] == lanes[load], f'CALL sites {store}/{load}: unequal lane transfers')
    budgets, metrics, admission_sources = {}, {}, set()
    with (run/'render.log').open('rb') as log:
        for line in log:
            if line.startswith((b'RT_NAK_ADMISSION ', b'RT_PTXAS_ADMISSION ')):
                tag, *fields = line.decode().split()
                fields = dict(v.split('=', 1) for v in fields)
                require(fields['entry'] not in budgets, 'duplicate admission record')
                budgets[fields['entry']] = int(fields['registers'])
                admission_sources.add(tag)
            elif line.startswith(b'GPGPU-Sim uArch: CTA/core = '):
                metrics['cta_limit_per_sm'] = int(line.split(b' = ', 1)[1].split(b',', 1)[0])
            elif line.startswith(b'gpu_sim_cycle = '):
                metrics['cycles'] = int(line.split()[2])
            elif line.startswith(b'gpu_occupancy = '):
                metrics['achieved_occupancy_percent'] = float(line.split()[2].rstrip(b'%'))
    require(len(admission_sources) == 1, 'missing or mixed admission sources')
    metrics['source'], = admission_sources
    resources = program.get('nak_registers')
    if resources:
        require(metrics['source'] == 'RT_NAK_ADMISSION', 'strict admission used PTXAS')
        stage_budgets = {}
        with (directory/'pipeline.nak').open() as bundle:
            for line in bundle:
                if line.startswith('S '):
                    _, name, _, count = line.split()
                    stage_budgets[name] = int(count)
        for name, entry in resources['stages'].items():
            counts = [resources['functions'][f] for f in entry['reachable']]
            require(all(r['used_gpr_extent'] <= r['allocated_gprs'] for r in counts), 'GPR out of range')
            budget = max(max(4, r['allocated_gprs'] + r['reserved_gprs']) for r in counts)
            require(budget == budgets[entry['entry']] == stage_budgets[name] == entry['registers'],
                    f'{name}: runtime register budget differs from linked functions')
        require(len(budgets) == len(stage_budgets) == len(resources['stages']), 'missing admission records')
    raygen, = (v for k, v in budgets.items() if k.startswith('MESA_SHADER_RAYGEN_'))
    return dict(**metrics, raygen_registers=raygen, static_calls=static_calls, bmov_warp_issues=moves,
                warp_save_stores=sum(issued[s] for s, _, _ in save_pairs),
                warp_restore_loads=sum(issued[l] for _, l, _ in save_pairs),
                saved_lane_bytes=sum(lanes[s] * w for s, _, w in save_pairs),
                restored_lane_bytes=sum(lanes[l] * w for _, l, w in save_pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.run), indent=2))
