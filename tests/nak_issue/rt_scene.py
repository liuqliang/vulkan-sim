"""Run the existing RayTracer Scene 0 through both backends and compare per-lane events."""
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


def verify(root):
    result = {}
    buffers, journals = {}, {}
    for mode in ('ptx', 'nak'):
        directory = root / mode
        image, = (directory / 'out').glob('*.ppm')
        buffers[mode] = pixels(image)
        result[mode+'_ppm_sha256'] = hashlib.sha256(image.read_bytes()).hexdigest()
        journals[mode] = events(directory / 'events')
        log = (directory / 'raytracer.log').read_text()
        require('quiescent=1 lifecycle_conserved=1' in log and 'PPM_CHECK complete' in log,
                f'incomplete RT drain or image in {mode}')
        require(('NAK_RT_PROGRAM' in log) == (mode == 'nak'), f'wrong frontend in {mode}')
    result['pixels_compared'] = 16
    result['different_pixels'] = sum(x != y for x, y in zip(buffers['ptx'], buffers['nak']))
    result['max_channel_error'] = max(abs(a-b) for x,y in zip(buffers['ptx'],buffers['nak']) for a,b in zip(x,y))
    require(result['different_pixels'] == 0, f'pixel differences: {result}')
    ptx, nak = (journals[mode][0] for mode in ('ptx', 'nak'))
    require(len(nak) == 16 and set(nak) == set(ptx), 'different logical invocations')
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
    statics = {}
    for line in bundle.read_text().splitlines():
        if line.startswith('N '):
            _, ix, site, _, _, op, *_ = line.split()
            statics[int(ix)*16] = (int(site),op)
    issued, retired, roles = {}, {}, Counter()
    for line in (root/'nak'/'issue').read_text().splitlines():
        tag, *fields = line.split()
        data = dict(v.split('=',1) for v in fields)
        uid, pc, cycle = int(data['uid']), int(data['pc'],16), int(data['cycle'])
        if tag == 'NAK_COMPLETE':
            # Multiple LSU transactions can complete a single warp instruction.
            require(uid not in retired or retired[uid][0] == pc, 'changed PC for one UID')
            retired[uid] = (pc,cycle)
        else:
            require(tag=='NAK_ISSUE' and uid not in issued, 'duplicate issue or unknown record')
            site, op = statics[pc]
            require((site,op) == (int(data['site']),data['op']), 'dynamic/native identity mismatch')
            issued[uid] = (pc,cycle,site,int(data['effect_mask'],16))
            roles[op] += 1
    require(issued.keys()==retired.keys() and all(retired[k][0]==pc and retired[k][1]>=cycle
            for k,(pc,cycle,_,_) in issued.items()), 'incomplete native issue/retirement')
    for uid, bit, event, line_no in journals['nak'][1]:
        _,_,site,mask = issued[uid]
        require(mask & (1<<bit) and site>=0 and sites[site]['line']==int(line_no),
                f'{event} at {line_no} not owned by issued native UID {uid} lane {bit}')
    result.update(stages=len(program['stages']), functions=sum(len(s['functions']) for s in program['stages']),
                  static_nak=len(statics), lowered_sites=len(sites), native_warp_issues=len(issued),
                  simulator_op_issues=sum(v for k,v in roles.items() if k.startswith('sim.')),
                  issue_by_opcode=dict(roles))
    return result


def negative_checks(mesa, bridge, root):
    sys.path.insert(0, str(SIM / 'src/gpgpu-sim'))
    from compile_rt_nak import link, normalize, verify_stage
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
        good = outputs.read_text()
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
        first['ops'][0]['op'] = 'ld.unsupported.u64'
        rejected(lambda: normalize(first), 'unsupported RT operation')
    return ['stale_stage_content','missing_traverse_binding','missing_entry_edge','wrong_native_local_displacement','unknown_opcode']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--launcher',type=Path,required=True)
    p.add_argument('--mesa',type=Path,required=True)
    p.add_argument('--bridge',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    library, = (SIM/'lib').glob('gcc-*/cuda-11080/release/libcudart.so')
    stage_root = args.mesa.resolve()/'gpgpusimShaders'/'pipeline_0'
    for mode in ('ptx','nak'):
        d = root/mode
        d.mkdir()
        env = dict(os.environ)
        for key in ('VULKAN_SIM_NAK_BRIDGE','VULKAN_SIM_NAK_PROGRAM','VULKAN_SIM_NAK_TRACE','VULKAN_SIM_NAK_TRACE_FILE'):
            env.pop(key,None)
        env.update(SIM_RUNTIME='source',GPGPUSIM_ROOT=str(SIM),RAYTRACER_MESA_ROOT=str(args.mesa.resolve()),
                   GPGPUSIM_RUN_WORK_DIR=str(d/'build/linux/bin'),OUTPUT_DIR=str(d/'out'),
                   SIM_PROCESS_LD_PRELOAD=str(library),WIDTH='4',HEIGHT='4',SCENE='0',SAMPLES='1',MAX_SAMPLES='1',
                   VULKAN_SIM_RT_EVENT_TRACE=str(d/'events'),VULKAN_SIM_NAK_MODE='off' if mode=='ptx' else 'timing')
        if mode=='nak':
            if args.bridge:
                env['VULKAN_SIM_NAK_BRIDGE'] = str(args.bridge.resolve())
            env.update(VULKAN_SIM_NAK_TRACE='1',
                       VULKAN_SIM_NAK_TRACE_FILE=str(d/'issue'))
        with (d/'raytracer.log').open('w') as log:
            subprocess.run(['bash',str(args.launcher.resolve())],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if mode == 'ptx':
            reference_hashes = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in stage_root.glob('*.ptx')}
    generated = stage_root.with_name('pipeline_0.native')
    shutil.copytree(generated, root/'compiled')
    result = verify(root)
    program = json.loads((root/'compiled'/'pipeline.rtir').read_text())
    require(reference_hashes == {s['file']:s['sha256'] for s in program['stages']},
            'shared lowering emitted different PTX modules')
    result['identical_lowered_modules'] = len(reference_hashes)
    bridge = args.bridge or SIM/'build/nak-sm75/src/nouveau/compiler/nak-vsim-compile'
    result['negative_checks'] = negative_checks(args.mesa.resolve(),bridge.resolve(strict=True),root)
    (root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(root/'comparison.json')


if __name__ == '__main__':
    main()
