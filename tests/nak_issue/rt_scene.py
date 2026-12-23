"""Verify Scene 0 RT timing in strict NAK mode, optionally comparing PTX functional results."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple

SIM = Path(__file__).resolve().parents[2]


def require(test, message):
    if not test:
        raise ValueError(message)


def pixels(path):
    tokens = re.sub(r'#[^\n]*', '', path.read_text()).split()
    require(tokens[:4] == ['P3', '4', '4', '255'], f'wrong PPM header in {path}')
    channels = list(map(int, tokens[4:]))
    require(len(channels) == 48 and all(0 <= v <= 255 for v in channels), 'incomplete PPM')
    return [channels[i:i+3] for i in range(0, 48, 3)]


def events(path):
    rows = defaultdict(list)
    bindings = []
    for line in path.read_text().splitlines():
        lane, kind, line_no, pc, next_pc, before, after, address, size, uid, bit = line.split()
        if kind == 'ret' and next_pc == '0':
            kind = 'entry_return'
        rows[lane].append((kind, line_no, pc, next_pc, before, after, address, size))
        bindings.append((int(uid), int(bit), kind, line_no))
    return rows, bindings


class NativeOp(NamedTuple):
    site: int
    opcode: str
    sources: list
    destinations: list


class Issue(NamedTuple):
    uid: int
    pc: int
    cycle: int
    mask: int
    trace_line: int


def first_result_consumers(submit, result_reg, following_issues, statics, complete, complete_line):
    remaining = submit.mask
    consumers = []
    for following in following_issues:
        mask = remaining & following.mask
        if not mask:
            continue
        native = statics[following.pc]
        if result_reg in native.sources:
            require(complete <= following.cycle and complete_line < following.trace_line,
                    f'UID {following.uid} reads {result_reg} before RT UID {submit.uid} completes')
            consumers.append(dict(uid=following.uid, pc=hex(following.pc), opcode=native.opcode,
                                  lane_mask=hex(mask), issue_cycle=following.cycle))
            remaining &= ~mask
            if not remaining:
                break
        elif result_reg in native.destinations:
            raise ValueError(f'UID {following.uid} overwrites {result_reg} before consuming RT UID {submit.uid}')
    require(not remaining, f'UID {submit.uid} RT result has no consumer for lane mask {remaining:#x}')
    return consumers


def verify_rt_timing(log, warps, statics, retired, bindings):
    wait_tag = 'RTCORE_RESIDENT_WARP_WAITING_RTCORE'
    write_tag = 'RTCORE_SCOREBOARD_V_RESULT_WRITEBACK'
    wake_tag = 'RTCORE_RESIDENT_WARP_WAKEUP'
    records = defaultdict(lambda: defaultdict(list))
    for line_no, line in enumerate(log.splitlines() if isinstance(log, str) else log, 1):
        if not line.startswith('GPGPU-Sim RTCORE_'):
            continue
        _, tag, *fields = line.split()
        if tag in (wait_tag, write_tag, wake_tag):
            row = dict(field.split('=', 1) for field in fields)
            row['trace_line'] = line_no
            records[int(row['warp_uid'])][tag].append(row)

    submissions = []
    writebacks = Counter()
    for (sm, warp), stream in warps.items():
        for index, submit in enumerate(stream):
            op = statics[submit.pc]
            if op.opcode != 'sim.rt_traverse':
                continue
            uid = submit.uid
            rt = records.pop(uid, {})
            require(len(rt.get(wait_tag, [])) == len(rt.get(wake_tag, [])) == 1,
                    f'UID {uid} needs one RT enqueue and one wakeup')
            wait, wake = rt[wait_tag][0], rt[wake_tag][0]
            require(all(int(row['owner_hw_sid']) == sm and row['warp_id'] == wait['warp_id']
                        for rows in rt.values() for row in rows), f'UID {uid} RT owner changed')
            require(wait['scoreboard_pending_ownership'] == wake['scoreboard_packet_acquired'] == '1'
                    and submit.mask == int(wait['active_mask'], 16) == int(wake['active_mask'], 16)
                    == int(wake['completion_valid_mask'], 16), f'UID {uid} RT scoreboard/mask mismatch')

            enqueue, wakeup = int(wait['enqueue_cycle']), int(wake['wakeup_cycle'])
            _, complete, complete_line = retired[uid]
            require(submit.cycle <= enqueue < wakeup <= complete and
                    wakeup - enqueue == int(wake['waiting_rtcore_cycles']), f'UID {uid} RT wait ordering')
            lane_cycles = {}
            lanes = {lane for lane in range(32) if submit.mask & (1 << lane)}
            for row in rt.get(write_tag, []):
                lane, cycle = int(row['lane_id']), int(row['writeback_cycle'])
                require(lane not in lane_cycles and row['scoreboard_result_producer'] == 'rtcore_completion_packet'
                        and enqueue <= cycle <= wakeup and wait['trace_line'] < row['trace_line'] < wake['trace_line'],
                        f'UID {uid} lane {lane} RT writeback')
                lane_cycles[lane] = cycle
                writebacks[uid, lane] += 1
            require(lanes and lane_cycles.keys() == lanes, f'UID {uid} missing or extra RT lane writeback')

            require(len(op.destinations) == 1 and re.fullmatch(r'r[0-9]+', op.destinations[0]),
                    f'UID {uid} has no single physical RT result')
            result_reg = op.destinations[0]
            consumers = first_result_consumers(submit, result_reg, stream[index+1:], statics, complete, complete_line)
            submissions.append(dict(uid=uid, sm=sm, dynamic_warp=warp, pc=hex(submit.pc),
                                    result_register=result_reg, lane_mask=hex(submit.mask),
                                    issue_cycle=submit.cycle, enqueue_cycle=enqueue, lane_writeback_cycles=lane_cycles,
                                    wakeup_cycle=wakeup, complete_cycle=complete, first_consumers=consumers))
    require(submissions and not records, 'unmatched NAK traverse or RT timing record')
    require(writebacks == Counter((uid, lane) for uid, lane, kind, _ in bindings if kind == 'traverse'),
            'RT result writebacks differ from bound NAK traverse lane events')
    return dict(warp_submits=len(submissions), lane_writebacks=sum(writebacks.values()), submissions=submissions)


def native_execution(bundle, trace):
    statics = {}
    for line in bundle.read_text().splitlines():
        if line.startswith('N '):
            _, ix, site, _, _, op, _, _, _, _, _, src, dst, _, _ = line.split()
            statics[int(ix)*16] = NativeOp(int(site), op, src.split(','), dst.split(','))
    issued, retired, roles = {}, {}, Counter()
    warps = defaultdict(list)
    for line_no, line in enumerate(trace.open(), 1):
        tag, *fields = line.split()
        data = dict(v.split('=',1) for v in fields)
        uid, pc, cycle = int(data['uid']), int(data['pc'],16), int(data['cycle'])
        if tag == 'NAK_COMPLETE':
            # Multiple LSU transactions can complete a single warp instruction.
            require(uid not in retired or (retired[uid][0] == pc and statics[pc].opcode != 'sim.rt_traverse'),
                    f'duplicate RT completion or changed PC for UID {uid}')
            retired[uid] = (pc, cycle, line_no)
        else:
            require(tag=='NAK_ISSUE' and uid not in issued, 'duplicate issue or unknown record')
            op = statics[pc]
            require((op.site, op.opcode) == (int(data['site']), data['op']), 'dynamic/native identity mismatch')
            issued[uid] = Issue(uid, pc, cycle, int(data['effect_mask'],16), line_no)
            warps[int(data['sm']), int(data['warp'])].append(issued[uid])
            roles[op.opcode] += 1
    require(issued.keys() == retired.keys() and all(retired[uid][0] == issue.pc and retired[uid][1] >= issue.cycle
            for uid, issue in issued.items()), 'incomplete native issue/retirement')
    return statics, issued, retired, roles, warps


def verify(root, nak_only=False):
    result = {}
    buffers, journals = {}, {}
    for mode in (('nak',) if nak_only else ('ptx', 'nak')):
        directory = root / mode
        image, = (directory / 'out').glob('*.ppm')
        buffers[mode] = pixels(image)
        result[mode+'_ppm_sha256'] = hashlib.sha256(image.read_bytes()).hexdigest()
        journals[mode] = events(directory / 'events')
        log = (directory / 'raytracer.log').read_text()
        require('quiescent=1 lifecycle_conserved=1' in log and 'PPM_CHECK complete' in log,
                f'incomplete RT drain or image in {mode}')
        require(('NAK_RT_PROGRAM' in log) == (mode == 'nak'), f'wrong frontend in {mode}')
        if mode == 'nak':
            nak_log = log
    nak = journals['nak'][0]
    require(len(nak) == 16, 'missing NAK logical invocations')
    if not nak_only:
        result['pixels_compared'] = 16
        result['different_pixels'] = sum(x != y for x, y in zip(buffers['ptx'], buffers['nak']))
        result['max_channel_error'] = max(abs(a-b) for x,y in zip(buffers['ptx'],buffers['nak']) for a,b in zip(x,y))
        require(result['different_pixels'] == 0, f'pixel differences: {result}')
        ptx = journals['ptx'][0]
        require(set(nak) == set(ptx), 'different logical invocations')
        for lane in nak:
            if nak[lane] != ptx[lane]:
                at = next((i for i,(a,b) in enumerate(zip(ptx[lane],nak[lane])) if a != b),
                          min(len(nak[lane]),len(ptx[lane])))
                raise ValueError(f'event difference at {lane} ordinal {at}: {ptx[lane][at:at+1]} {nak[lane][at:at+1]}')
    result['lane_events'] = dict(Counter(e[0] for seq in nak.values() for e in seq))
    required = {'call','ret','local_load','local_store','traverse','release','image_store','publication'}
    require(required <= result['lane_events'].keys(), 'the real RT event families did not all execute')
    require(result['lane_events']['call'] == result['lane_events']['ret'], 'unbalanced frames')
    bundle = root / 'compiled' / 'pipeline.nak'
    program = json.loads((bundle.parent / 'pipeline.rtir').read_text())
    sites = {i['site']:i for stage in program['stages'] for fn in stage['functions'].values() for i in fn['ops']}
    require(all((bundle.parent / Path(s['file']).with_suffix('.nak')).stat().st_size > 0
                for s in program['stages']), 'missing physical NAK listing')
    statics, issued, retired, roles, warps = native_execution(bundle, root / 'nak' / 'issue')
    for uid, bit, event, line_no in journals['nak'][1]:
        issue = issued[uid]
        site = statics[issue.pc].site
        require(issue.mask & (1<<bit) and site>=0 and sites[site]['line']==int(line_no),
                f'{event} at {line_no} not owned by issued native UID {uid} lane {bit}')
    result['rt_timing'] = verify_rt_timing(nak_log, warps, statics, retired, journals['nak'][1])
    result.update(stages=len(program['stages']), functions=sum(len(s['functions']) for s in program['stages']),
                  static_nak=len(statics), lowered_sites=len(sites), native_warp_issues=len(issued),
                  simulator_op_issues=sum(v for k,v in roles.items() if k.startswith('sim.')),
                  issue_by_opcode=dict(roles))
    return result


def negative_checks(mesa, bridge, root):
    sys.path.insert(0, str(SIM / 'src/gpgpu-sim'))
    from compile_rt_nak import emit_functional, link, normalize, verify_stage
    program = json.loads((root/'compiled'/'pipeline.rtir').read_text())
    def rejected(fn, diagnostic):
        try:
            fn()
        except ValueError as exc:
            require(diagnostic in str(exc), f'wrong rejection: {exc}')
        else:
            raise ValueError(f'missing rejection for {diagnostic}')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        d = Path(tmp)
        stage = program['stages'][0]['file']
        binary = d/'pipeline_0.native'/'pipeline.nak'
        binary.parent.mkdir()
        shutil.copyfile(root/'compiled'/'pipeline.nak', binary)
        shader = d/'pipeline_0'/stage
        shader.parent.mkdir()
        shutil.copyfile(mesa/'gpgpusimShaders'/'pipeline_0'/stage, shader)
        verify_stage(shader)
        with shader.open('a') as out:
            out.write('// stale generation\n')
        rejected(lambda: verify_stage(shader), 'differs from registered shader')

        rows = []
        for module in program['stages']:
            for name,fn in module['functions'].items():
                rows.extend(['F '+name,*normalize(fn),'END'])
        inputs, outputs = d/'inputs', d/'physical'
        inputs.write_text('\n'.join(rows)+'\n')
        subprocess.run([bridge,inputs,outputs],check=True)
        header, _, good = outputs.read_text().partition('\n')
        require(header == 'NVK-RT 2 sm=120', 'unexpected physical NAK target')
        link(program,good)
        lost = good.replace('I sim.rt_traverse ', 'I nop ', 1)
        rejected(lambda: link(program,lost), '0 native anchors')
        disconnected = good.replace(' 0 -1 1 -1\n', ' 0 -1 -1 -1\n', 1)
        rejected(lambda: link(program,disconnected), 'wrong native entry')
        physical = good.splitlines()
        i = next(i for i,line in enumerate(physical) if line.startswith('I st.local.'))
        record, assembly = physical[i].split('\t',1)
        left, offset = record.rsplit(' ',1)
        physical[i] = f'{left} {int(offset)+4}\t{assembly}'
        rejected(lambda: link(program,'\n'.join(physical)), 'native memory displacement differs')
        first = next(iter(program['stages'][0]['functions'].values()))
        first_inst = first['ops'][0]
        text = first_inst['text']
        first_inst['text'] = text + ' stale'
        rejected(lambda: emit_functional(program['stages'][0]), 'differs from functional binding')
        first_inst['text'] = text
        first['ops'][0]['op'] = 'ld.unsupported.u64'
        rejected(lambda: normalize(first), 'unsupported RT operation')
    return ['stale_stage_content','missing_traverse_binding','missing_entry_edge','wrong_native_local_displacement',
            'stale_functional_binding','unknown_opcode']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--launcher',type=Path,required=True)
    p.add_argument('--mesa',type=Path,required=True)
    p.add_argument('--bridge',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--nak-only', action='store_true', help='run strict NAK and verify RT timing independently')
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    library, = (SIM/'lib').glob('gcc-*/cuda-11080/release/lavapipe/libcudart.so')
    stage_root = args.mesa.resolve()/'gpgpusimShaders'/'pipeline_0'
    for mode in (('nak',) if args.nak_only else ('ptx','nak')):
        d = root/mode
        d.mkdir()
        env = dict(os.environ)
        for key in ('VULKAN_SIM_NAK_BRIDGE','VULKAN_SIM_NAK_PROGRAM','VULKAN_SIM_NAK_TRACE','VULKAN_SIM_NAK_TRACE_FILE'):
            env.pop(key,None)
        env.update(MODE='sim', SIM_RUNTIME='source', SIM_BACKEND='lavapipe-' + mode,
                   VULKAN_SIM_LAVAPIPE_LIBRARY=str(library), GPGPUSIM_ROOT=str(SIM),
                   RAYTRACER_MESA_ROOT=str(args.mesa.resolve()),
                   GPGPUSIM_RUN_WORK_DIR=str(d/'build/linux/bin'),OUTPUT_DIR=str(d/'out'),
                   SIM_PROCESS_LD_PRELOAD=str(library),WIDTH='4',HEIGHT='4',SCENE='0',SAMPLES='1',MAX_SAMPLES='1',
                   VULKAN_SIM_RT_COMPILER='nvk', VULKAN_SIM_RT_EVENT_TRACE=str(d/'events'),VULKAN_SIM_NAK_MODE='off' if mode=='ptx' else 'timing')
        # This comparison measures the original shared PTX lowering.
        env.setdefault('VULKAN_SIM_RT_FRONTEND', 'legacy')
        if mode=='nak':
            if args.bridge:
                env['VULKAN_SIM_NAK_BRIDGE'] = str(args.bridge.resolve())
            env.update(VULKAN_SIM_NAK_TRACE='1', SIM_SUPPRESS_PROCESS_STDOUT='0',
                       VULKAN_SIM_NAK_TRACE_FILE=str(d/'issue'))
        with (d/'raytracer.log').open('w') as log:
            subprocess.run(['bash',str(args.launcher.resolve())],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if mode == 'ptx':
            reference_hashes = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in stage_root.glob('*.ptx')}
    generated = stage_root.with_name('pipeline_0.native')
    shutil.copytree(generated, root/'compiled')
    result = verify(root, args.nak_only)
    report = root/'nak_timing.json' if args.nak_only else root/'comparison.json'
    if not args.nak_only:
        program = json.loads((root/'compiled'/'pipeline.rtir').read_text())
        require(reference_hashes == {s['file']:s['sha256'] for s in program['stages']},
                'shared lowering emitted different PTX modules')
        result['identical_lowered_modules'] = len(reference_hashes)
        bridge = args.bridge or SIM/'build/nak-sm120/src/nouveau/compiler/nak-vsim-compile'
        result['negative_checks'] = negative_checks(args.mesa.resolve(),bridge.resolve(strict=True),root)
    report.write_text(json.dumps(result,indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
