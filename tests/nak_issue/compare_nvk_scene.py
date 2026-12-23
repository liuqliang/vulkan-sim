"""Verify one strict NVK-RT Scene capture against original PTX and the RTX 5060."""
import argparse
from collections import Counter, defaultdict
import shutil
import hashlib
import json
import math
import struct
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from PIL import Image
from rt_scene import SIM, native_execution, require, verify_rt_timing

PAIRS = [('nak', 'ptx'), ('nak', '5060'), ('ptx', '5060')]


def pipeline(run):
    rows = defaultdict(list)
    with (run / 'render.log').open() as log:
        for line in log:
            prefix = line.find('RT_INPUT_')
            if prefix >= 0:
                tag, *fields = line[prefix:].split()
                if tag in ('RT_INPUT_PIPELINE', 'RT_INPUT_STAGE', 'RT_INPUT_GROUP'):
                    rows[tag].append(dict(field.split('=', 1) for field in fields))
    desc, = rows['RT_INPUT_PIPELINE']
    stages, groups = rows['RT_INPUT_STAGE'], rows['RT_INPUT_GROUP']
    require(len(stages) == int(desc['stages']) and len(groups) == int(desc['groups']), 'incomplete pipeline')
    for index, stage in enumerate(stages):
        require(int(stage['index']) == index, 'stage order mismatch')
        module = run / 'modules' / f"module-{int(stage.pop('module')):03}.spv"
        stage['sha256'] = hashlib.sha256(module.read_bytes()).hexdigest()
    return dict(state=desc, stages=stages, groups=groups)


def storage_images(scene, hardware, width, height, require_icd_readback=False):
    size = width * height * 16
    images = {mode: {} for mode in ('5060', 'ptx', 'nak')}
    hw_log = (hardware / 'render.log').read_text()
    for binding in (1, 2):
        row = f'RT_IMAGE_READBACK binding={binding} format=RGBA32F width={width} height={height} bytes={size}'
        require(hw_log.splitlines().count(row) == 1, f'missing hardware readback for binding {binding}')
        data = (hardware / f'binding-{binding}.rgba32f').read_bytes()
        require(len(data) == size, f'truncated hardware binding {binding}')
        images['5060'][binding] = data
    for mode in ('ptx', 'nak'):
        writes = {1: {}, 2: {}}
        proof = Counter()
        staging = {b: scene / mode / f'binding-{b}.rgba32f' for b in writes}
        check_staging = (require_icd_readback and mode == 'nak') or any(p.exists() for p in staging.values())
        with (scene / mode / 'render.log').open() as log:
            for line in log:
                if check_staging:
                    for marker in ('NVK_SIM_DEVICE ', 'NVK_SIM_TRACE ', 'RT_IMAGE_READBACK completion=fence'):
                        if line.startswith(marker):
                            proof[marker] += 1
                if not line.startswith('STORAGE_IMAGE_WRITE '):
                    continue
                row = dict(v.split('=', 1) for v in line.split()[1:])
                binding, x, y = (int(row[k]) for k in ('binding', 'x', 'y'))
                data = bytes.fromhex(row['data'])
                require(binding in writes and 0 <= x < width and 0 <= y < height and len(data) == 16,
                        f'invalid {mode} image write at binding {binding} ({x}, {y})')
                index = width * y + x
                require(index not in writes[binding], f'duplicate {mode} write at binding {binding} ({x}, {y})')
                writes[binding][index] = data
        if check_staging:
            require(proof['RT_IMAGE_READBACK completion=fence'] == 1 and all(p.is_file() for p in staging.values()),
                    f'{mode} lacks a completed Vulkan fence or a staging image')
        if require_icd_readback and mode == 'nak':
            require(proof['NVK_SIM_DEVICE '] == proof['NVK_SIM_TRACE '] == 1,
                    'expected one NVK simulator device and one RT dispatch')
        for binding, plane in writes.items():
            require(len(plane) == width * height, f'incomplete {mode} storage image {binding}')
            from_stores = b''.join(plane[i] for i in range(width * height))
            if check_staging:
                raw = staging[binding].read_bytes()
                require(raw == from_stores, f'{mode} staging bytes differ from shader writes at binding {binding}')
                images[mode][binding] = raw
            else:
                images[mode][binding] = from_stores
    results = {}
    for binding in (1, 2):
        mismatches, words, details = {}, {}, {}
        for first, second in PAIRS:
            a, b = images[first][binding], images[second][binding]
            name = f'{first}_vs_{second}'
            changed_pixels = set()
            channels = Counter()
            max_ulp = max_abs = one_ulp = nonfinite = 0
            first_diffs = []
            for offset in range(0, size, 4):
                word_a, word_b = struct.unpack_from('<I', a, offset)[0], struct.unpack_from('<I', b, offset)[0]
                if word_a == word_b:
                    continue
                pixel, channel = divmod(offset // 4, 4)
                changed_pixels.add(pixel)
                channels['RGBA'[channel]] += 1
                if len(first_diffs) < 4:
                    first_diffs.append(dict(x=pixel % width, y=pixel // width, channel='RGBA'[channel],
                                            first=f'{word_a:08x}', second=f'{word_b:08x}'))
                value_a, value_b = struct.unpack_from('<f', a, offset)[0], struct.unpack_from('<f', b, offset)[0]
                if math.isfinite(value_a) and math.isfinite(value_b):
                    # Map both signed zeros to the same numeric point. Their bits still differ above.
                    ordered_a = 0x80000000 - (word_a & 0x7fffffff) if word_a >> 31 else 0x80000000 + word_a
                    ordered_b = 0x80000000 - (word_b & 0x7fffffff) if word_b >> 31 else 0x80000000 + word_b
                    distance = abs(ordered_a - ordered_b)
                    max_ulp = max(max_ulp, distance)
                    one_ulp += distance == 1
                    max_abs = max(max_abs, abs(value_a - value_b))
                else:
                    nonfinite += 1
            mismatches[name] = len(changed_pixels)
            words[name] = sum(channels.values())
            details[name] = dict(changed_channels=dict(channels), exactly_one_ulp=one_ulp, max_finite_ulp=max_ulp,
                                 max_finite_abs_error=max_abs, nonfinite_words=nonfinite, first_differences=first_diffs)
        results[binding] = dict(format='RGBA32F', pixels=width * height,
                                different_pixels=mismatches, different_u32_words=words, diagnostics=details,
                                sha256={k: hashlib.sha256(v[binding]).hexdigest() for k, v in images.items()})
    return results


def resident_abi(sources):
    """Check that the frozen NAK program contains the lowered cross-stage ABI."""
    if not any(s.get('abi_version') for s in sources.values()):
        return {}
    target_stage = {1: 2048, 2: 1024, 3: 512, 4: 4096, 5: 512, 6: 8192}
    counts = Counter()
    residual = {'vsim_rt_trace', 'vsim_rt_callable', 'vsim_rt_report', 'vsim_payload_base',
                'vsim_incoming_payload', 'vsim_hit_attr_base', 'vsim_report_result',
                'ignore_ray_intersection', 'terminate_ray'}
    null_helpers = 0
    for stage in sources.values():
        require(stage.get('abi_version') == 1, 'mixed resident ABI generations')
        null_helpers += len(stage['parts']) - stage['shader_parts']
        for part in stage['parts']:
            for opcode in part['ops']:
                if not opcode.startswith('sim.'):
                    continue
                _, name, *indices = opcode.split('.')
                require(name not in residual, f'unlowered RT operation {opcode}')
                if not name.startswith('vsim_abi_'):
                    continue
                counts[name] += 1
                if name == 'vsim_abi_call':
                    role, sid = map(int, indices)
                    require(role in target_stage and
                            ((sid == -1 and role in (1, 2, 3, 4)) or
                             (sid in sources and sources[sid]['stage'] == target_stage[role])),
                            f'invalid resident call target {opcode}')
    required = {'vsim_abi_publish', 'vsim_abi_traverse', 'vsim_abi_selection',
                'vsim_abi_call', 'vsim_abi_frame', 'vsim_abi_resume', 'vsim_abi_release'}
    require(null_helpers == 2 and required <= counts.keys(), 'incomplete resident RT ABI')
    return dict(abi_version=1, native_null_helpers=null_helpers, leaf_instructions=dict(counts))


def scene34_dispatch(run, sites, sources, width, height, mixed):
    from wide_image import logical_pixel
    stage_names = {512: 'any_hit', 1024: 'closest_hit', 2048: 'miss'}
    calls, returns = defaultdict(list), defaultdict(list)
    issued, mask_counts = {}, Counter()
    with (run / 'issue').open() as issue:
        for line in issue:
            if not line.startswith('NAK_ISSUE ') or ' role=call ' not in line:
                continue
            row = dict(f.split('=', 1) for f in line.split()[1:])
            match = re.fullmatch(r'__rt_sm_terminal_(\d+)', sites[int(row['site'])]['args'][0])
            require(match and row['op'] == 'sim.call', 'unexpected Scene 34 CALL')
            sid = int(match[1])
            stage = stage_names[sources[sid]['stage']]
            mask = int(row['effect_mask'], 16)
            issued[int(row['uid'])] = (mask, (stage, sid))
            mask_counts[stage, mask] += 1
    with (run/'events').open() as stream:
        for line in stream:
            if ' call ' not in line: continue
            lane, _, _, _, _, _, _, _, _, uid, bit = line.split()
            uid, bit = int(uid), int(bit)
            mask, target = issued[uid]
            require(mask & (1 << bit), f'unbound or duplicate CALL lane {uid}/{bit}')
            issued[uid] = (mask ^ (1 << bit), target)
            calls[logical_pixel(lane,bit,width,height)].append(target)
    require(not any(mask for mask,_ in issued.values()), 'missing lane CALL events')
    contexts, completions, frames = {}, {}, []
    with (run/'render.log').open() as log:
        for line in log:
            if not line.startswith(('GPGPU-Sim RTCORE_BOUNDARY_CANDIDATE_EVIDENCE ',
                                    'GPGPU-Sim RTCORE_V04_COMPLETION_BOUNDARY ',
                                    'GPGPU-Sim RTCORE_RESIDENT_DISPATCH_FRAME_RETURN ')): continue
            _, tag, *fields = line.split()
            row = dict(f.split('=',1) for f in fields)
            if tag == 'RTCORE_BOUNDARY_CANDIDATE_EVIDENCE':
                xy = tuple(map(int,row['launch'].strip('()').split(',')))
                require(contexts.setdefault(row['context_ptr'],xy)==xy, 'aliased Context')
            elif tag == 'RTCORE_V04_COMPLETION_BOUNDARY':
                key = (row['warp_uid'],int(row['lane_id']))
                require(key not in completions,'duplicate RT boundary')
                completions[key] = row['context_ptr']
            else:
                require(row['validated']=='1','RT runtime rejected the return frame')
                frames.append((row['warp_uid'],int(row['cohort_lane_mask'],16),
                               (row['stage'],int(row['entry_id']))))
    for uid,mask,target in frames:
        for lane in range(32):
            if mask & (1 << lane):
                returns[contexts[completions.pop((uid,lane))]].append(target)
    pixels = {(x,y) for y in range(height) for x in range(width)}
    require(not completions and set(calls)==pixels and calls==returns, 'CALL and RT frame returns disagree')
    require(all([n for n,_ in seq] == (['miss'] if mixed and x % 2 else ['any_hit','any_hit','closest_hit'])
                for (x,_),seq in calls.items()), 'wrong per-pixel cross-stage order')
    expected_masks = Counter()
    for start in range(0, width, 32):
        live = (1 << min(32, width - start)) - 1
        hit = live & (0x55555555 if mixed else 0xffffffff)
        miss = live ^ hit
        if hit:
            expected_masks['any_hit', hit] += 2 * height
            expected_masks['closest_hit', hit] += height
        if miss:
            expected_masks['miss', miss] += height
    require(mask_counts == expected_masks, f'unexpected warp CALL masks {mask_counts}')
    return [dict(stage=stage, shader_id=sid, lane_calls=n, validated_lane_returns=n,
                 warp_call_masks={f'{mask:08x}': count for (kind, mask), count in mask_counts.items() if kind==stage})
            for (stage, sid), n in Counter(v for seq in calls.values() for v in seq).items()]


def referenced_stages(info):
    """Use the application's group declarations, including groups never hit."""
    ids = {int(g[k]) for g in info['groups'] for k in ('general', 'chit', 'ahit', 'intersection')}
    ids.discard(0xffffffff)
    require(ids and ids <= set(range(len(info['stages']))), 'invalid hardware shader group')
    return ids


def whole_nvk(run, program, lowering, pipeline_info, raw_storage, width, height, pattern):
    sys.path.insert(0,str(SIM/'tools/nak_rt'))
    from rt_stage import sources
    functional = program.with_suffix('')
    sources_by_id = sources(functional)
    require(sources_by_id == {int(k):v for k,v in lowering['nvk_sources'].items()},
            'compiler objects differ from frozen pipeline')
    abi = resident_abi(sources_by_id)
    stages = pipeline_info['stages']
    # Older captures compile the entire declaration. Modern ones must match
    # every referenced stage at its original index, including holes in the IDs.
    full = set(range(len(stages)))
    require(set(sources_by_id) in (full, referenced_stages(pipeline_info)) and all(
        (int(v['stage']), v['entry'], v['spirv_sha256']) ==
        (int(stages[k]['stage']), stages[k]['entry'], stages[k]['sha256'])
        for k, v in sources_by_id.items()),
        'compiled shader or entry point differs from the hardware reference')
    objects = {site:(sid,part,ix,op) for site,sid,part,ix,op in lowering['nvk_link']}
    require(len(objects)==len(lowering['nvk_link']) and objects,'missing or duplicate native object')
    for sid,part,ix,op in objects.values():
        src = sources_by_id[sid]['parts'][part]['ops'][ix]
        require(op == ('bra' if src=='exit' else src),'linked opcode differs from whole NAK')
    functions = [f for stage in lowering['stages'] for f in stage['functions'].values()]
    sites = {i['site']:i for fn in functions for i in fn['ops']}
    reg_counts, image_issues, image_sites, native, rows = Counter(),Counter(),{},Counter(),0
    for site,inst in sites.items():
        if inst['role'] == 'image_deref_store':
            sid,part,ix = inst['nvk_image']
            src = sources_by_id[sid]['parts'][part]['ops'][ix].split('.')
            require(src[:2]==['sim','vsim_image_store'],'image write is missing its NIR origin')
            image_sites[site] = (int(src[3]),inst['line'])
    issued_lines = Counter()
    for line in (run/'issue').open():
        tag,*fields = line.split()
        if tag!='NAK_ISSUE': continue
        f = dict(v.split('=',1) for v in fields)
        site = int(f['site'])
        rows += 1
        if site in objects:
            sid,part,ix,op=objects[site]
            require(f['object']==f'{sid}/{part}/{ix}' and f['op']==op,'issued wrong shader object')
            native[op]+=1
        else: require(f['object']=='-','unbound object in NAK issue')
        if site in image_sites:
            require(f['op']=='sim.image_deref_store','image write issued as another opcode')
            binding,_=image_sites[site]
            lanes = int(f['effect_mask'],16).bit_count()
            image_issues[binding] += lanes
            issued_lines[image_sites[site]] += lanes
    for line in (program/'pipeline.nak').open():
        row=line.split()
        if row[:1] == ['N'] and int(row[2]) in image_sites:
            binding,_=image_sites[int(row[2])]
            reg_counts[binding]=len(row[11].split(','))
    require(native and image_issues,'missing linked shader body or image writes')
    dispatch = {}
    if raw_storage:
        if abi and pattern:
            dispatch['cross_stage'] = scene34_dispatch(run, sites, sources_by_id, width, height, pattern=='mixed')
        require(image_issues=={1:width*height,2:width*height},'missing per-binding NAK image write')
        counts=Counter()
        for line in (run/'render.log').open():
            if line.startswith('STORAGE_IMAGE_WRITE '):
                r=dict(v.split('=',1) for v in line.split()[1:])
                counts[int(r['binding']),int(r['line'])]+=1
        require(counts==issued_lines,'wrong storage image binding')
    return dict(stages=len(sources_by_id), parts=sum(len(v['parts']) for v in sources_by_id.values()),
                scratch_bytes={k:v['scratch'] for k,v in sources_by_id.items() if v['scratch']},
                linked_shader_instructions=len(objects), issued_shader_instructions=sum(native.values()),
                abi_and_linker_warp_issues=rows-sum(native.values()),shader_opcodes=dict(native),
                image_write_lanes=dict(image_issues),image_physical_sources=dict(reg_counts),
                **({'resident_abi': abi} if abi else {}), **dispatch)


def replay(program, functional_dir, stages, whole=False):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        if whole:
            from rt_stage import compile_stage, sources
            dst = out/'pipeline_0'
            dst.mkdir()
            capture = Path(str(dst)+'.nvk')
            capture.mkdir()
            for req_path in (functional_dir.with_suffix('.nvk')).glob('stage-*.request.json'):
                req=json.loads(req_path.read_text())
                module=capture/f"stage-{req['shader_id']}.spv"
                shutil.copyfile(req_path.with_suffix('').with_suffix('.spv'),module)
                compile_stage(req['stage'],req['entry'],module,req['shader_id'],dst/Path(req['output']).name)
            mesa = functional_dir.parents[1]
            # Expose only serialization, storage policy and retirement checks.
            # In particular, the historical parameter and caller-save passes
            # are absent from this independent compilation.
            stripped = out/'mesa'
            helpers = stripped/'src/compiler/ptx'
            helpers.mkdir(parents=True)
            for name in ('rt_program', 'rtcore_sm_retire', 'rtcore_storage', 'ptx_parser'):
                shutil.copyfile(mesa/'src/compiler/ptx'/f'{name}.py',helpers/f'{name}.py')
            launcher = SIM/'tools/nak_rt/link_rt.py'
            settings = json.loads((program/'pipeline.rtir').read_text())
            env = dict(os.environ, GPGPUSIM_ROOT=str(SIM), MESA_ROOT=str(stripped)+'/',
                       VULKAN_SIM_RT_FRONTEND='nvk', VULKAN_SIM_NAK_MODE='timing')
            with (out/'recompile.log').open('w+') as log:
                rc = subprocess.run([sys.executable,'-B',launcher,dst,'--pipeline-trace-depth',
                                     str(settings['trace_depth']),'--execution-mode',settings['execution_mode']],
                                    env=env,stdout=log,stderr=log).returncode
                if rc:
                    log.seek(0)
                    raise ValueError('NVK pipeline rebuild failed: '+log.read()[-3000:])
            require(sources(dst)==sources(functional_dir),'recompiling SPIR-V changed the shader objects')
            linked = dst.with_suffix('.native')
        else:
            subprocess.run([sys.executable, '-B', SIM / 'src/gpgpu-sim/compile_rt_nak.py',
                            program / 'pipeline.rtir', out], check=True)
            dst = linked = out
        for stage in stages:
            require((dst / stage).read_bytes() == (functional_dir / stage).read_bytes(),
                    f'standalone ABI compilation changed functional module {stage}')
            name = Path(stage).with_suffix('.nak')
            require((linked / name).read_bytes() == (program / name).read_bytes(),
                    f'standalone ABI compilation changed NAK module {name}')
        require((linked / 'pipeline.nak').read_bytes() == (program / 'pipeline.nak').read_bytes(),
                'standalone ABI compilation changed linked timing program')
        if whole and 'nak_registers' in settings:
            require(json.loads((linked / 'pipeline.rtir').read_text()) == settings,
                    'standalone compilation changed the linked ABI or register allocation')
    return dict(identical_ptx=len(stages), identical_nak=len(stages), identical_linked_program=True,
                **({'identical_linked_rtir': True} if whole and 'nak_registers' in settings else {}),
                **({'rebuilt_without_legacy_lowering':True} if whole else {}))


def compare(scene, hardware, raw_storage=False, original_hardware=None, recompile=False, original_ptx=None, require_whole=False, mixed=False, require_icd_readback=False):
    hw_info = json.loads((hardware / 'run.json').read_text())
    require(hw_info['exit_code'] == 0 and 'RTX 5060' in hw_info['gpu'], 'invalid hardware reference')
    image, = (hardware / 'bin').glob('*.png')
    with Image.open(image) as ref:
        require(ref.mode == 'RGBA' and ref.getchannel('A').getextrema() == (255, 255), 'invalid native image')
        width, height = ref.size
        pixels = {'5060': ref.convert('RGB').tobytes()}
    options = hw_info['args']
    for flag, n in [('--width', width), ('--height', height)]:
        require(int(options[options.index(flag)+1]) == n, f'hardware launch and image disagree on {flag}')
    manifest = pipeline(hardware)
    if original_hardware:
        original_info = json.loads((original_hardware / 'run.json').read_text())
        require(all(hw_info[k] == original_info[k] for k in ('renderer_sha256', 'args', 'gpu', 'exit_code')),
                'readback used a different executable, invocation or hardware')
        require(pipeline(original_hardware) == manifest, 'readback pipeline differs from original')
        png, = (original_hardware / 'bin').glob('*.png')
        with Image.open(png) as ref:
            require(ref.size == (width, height) and ref.mode == 'RGBA' and ref.getchannel('A').getextrema() == (255, 255)
                    and ref.convert('RGB').tobytes() == pixels['5060'], 'readback changed native pixels')
    for mode in ('ptx', 'nak'):
        run = scene / mode
        require(pipeline(run) == manifest, f'{mode} SPIR-V or RT pipeline state differs')
        require(json.loads((run / 'run.json').read_text())['exit_code'] == 0, f'{mode} failed')
        quiescent = 'quiescent=1 lifecycle_conserved=1'
        fence = 'RT_IMAGE_READBACK completion=fence'
        markers = [quiescent, 'PPM_CHECK complete', 'NAK_RT_PROGRAM', fence]
        found = set()
        with (run / 'render.log').open() as log:
            for line in log:
                found.update(m for m in markers if m in line)
        # The original PTX driver can return through its Vulkan fence when the
        # single-kernel process-exit limit is disabled for actual readback.
        ptx_fence = (mode == 'ptx' and raw_storage and fence in found and
                     all((run / f'binding-{b}.rgba32f').is_file() for b in (1, 2)))
        require('PPM_CHECK complete' in found and (quiescent in found or ptx_fence), 'incomplete render')
        require(('NAK_RT_PROGRAM' in found) == (mode == 'nak'), 'wrong timing frontend')
        path, = (run / 'out').glob('*.ppm')
        tokens = re.sub(r'#[^\n]*', '', path.read_text()).split()
        require(tokens[:4] == ['P3', str(width), str(height), '255'], 'invalid simulator PPM')
        pixels[mode] = bytes(map(int, tokens[4:]))
        require(len(pixels[mode]) == width * height * 3, 'incomplete RGB buffer')
    program = scene / 'nak/mesa/gpgpusimShaders/pipeline_0.native'
    lowering = json.loads((program / 'pipeline.rtir').read_text())
    require(lowering['format'] == 'vsim-rtir-2', 'wrong RT lowering')
    digests = {mode: hashlib.sha256(rgb).hexdigest() for mode, rgb in pixels.items()}
    pairs = {}
    for a, b in PAIRS:
        delta = [abs(x - y) for x, y in zip(pixels[a], pixels[b])]
        changed = sum(any(delta[i:i+3]) for i in range(0, len(delta), 3))
        pairs[f'{a}_vs_{b}'] = dict(different_pixels=changed, max_channel_error=max(delta))
    statics, issued, retired, rows, warps = native_execution(program / 'pipeline.nak', scene / 'nak/issue')
    require(rows['sim.rt_traverse'] and rows['sim.image_deref_store'], 'missing strict traversal or storage-image issue')
    result = dict(width=width, height=height, hardware=hw_info['gpu'], pipeline=manifest,
                  rgb_sha256=digests, pairs=pairs, warp_issues=dict(rows), total_warp_issues=len(issued),
                  completed_warp_instructions=len(retired), static_nak=len(statics),
                  lowered_sites=sum(len(fn['ops']) for s in lowering['stages'] for fn in s['functions'].values()),
                  functions=sum(len(s['functions']) for s in lowering['stages']))
    if original_hardware:
        result['original_hardware_match'] = dict(renderer_sha256=hw_info['renderer_sha256'],
                                                  args=hw_info['args'], pipeline=True, pixels=True)
    if raw_storage:
        result['storage_images'] = storage_images(scene, hardware, width, height, require_icd_readback)
        if require_icd_readback:
            result['simulator_readback'] = 'NVK queue, Vulkan fence, staging bytes verified against per-pixel NAK writes'
    whole = 'nvk_sources' in lowering
    if require_whole: require(whole,'expected the whole-SPIR-V NVK frontend')
    options = hw_info['args']
    is_scene34 = options[options.index('--scene')+1] == '34' and options[options.index('--shader-type')+1]=='29'
    require(not mixed or (raw_storage and is_scene34), 'mixed-warp proof requires Scene 34 storage readback')
    pattern = ('mixed' if mixed else 'instance') if is_scene34 else None
    if whole: result['whole_nvk'] = whole_nvk(scene/'nak',program,lowering,manifest,raw_storage,width,height,pattern)
    if whole and raw_storage and pattern:
        from wide_image import verify_writes
        stores = {int(inst['site']):inst for stage in lowering['stages'] for fn in stage['functions'].values()
                  for inst in fn['ops'] if inst['role']=='image_deref_store'}
        image_lines = {}
        for pc, native_op in statics.items():
            if native_op.opcode == 'sim.image_deref_store':
                inst = stores[native_op.site]
                sid, part, ix = inst['nvk_image']
                original = lowering['nvk_sources'][str(sid)]['parts'][part]['ops'][ix]
                image_lines[inst['line']] = int(original.split('.')[3]),pc
        image_issues = {uid:dict(mask=inst.mask,pc=inst.pc) for uid,inst in issued.items()
                        if statics[inst.pc].opcode == 'sim.image_deref_store'}
        verified = verify_writes(scene/'nak',image_lines,image_issues,width=width,height=height,mixed=mixed)
        traversals = []
        for line in (scene/'nak/events').open():
            lane,kind,src,_,_,_,_,_,_,uid,bit = line.split()
            if kind == 'traverse': traversals.append((int(uid),int(bit),kind,src))
        with (scene/'nak/render.log').open() as log:
            rt = verify_rt_timing(log,warps,statics,retired,traversals)
        result['rt_unit'] = dict(warp_submits=rt['warp_submits'],lane_writebacks=rt['lane_writebacks'],
                                 ordered_image_writes=len(verified),image_warp_issues=len(image_issues))
    if recompile:
        result['recompiled_from_spirv' if whole else 'recompiled_from_rtir'] = replay(program, program.with_suffix(''),
                                                [stage['file'] for stage in lowering['stages']], whole)
    if original_ptx:
        baseline = scene / 'ptx/mesa/gpgpusimShaders/pipeline_0'
        names = {p.name for p in baseline.glob('*.ptx')}
        require(names and names == {p.name for p in original_ptx.glob('*.ptx')}, 'baseline PTX module set changed')
        require(all((baseline / n).read_bytes() == (original_ptx / n).read_bytes() for n in names),
                'original PTX modules differ from historical reference')
        result['identical_archived_ptx_modules'] = len(names)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('hardware', type=Path)
    parser.add_argument('--raw-storage', action='store_true', help='require both native RGBA32F readbacks')
    parser.add_argument('--original-hardware', type=Path, help='cross-check the original run without readback')
    parser.add_argument('--recompile', action='store_true', help='regenerate both shader outputs from the captured SPIR-V or legacy RTIR')
    parser.add_argument('--original-ptx', type=Path, help='independent original PTX module directory')
    parser.add_argument('--whole-nvk', action='store_true', help='require whole SPIR-V objects and verify dynamic provenance')
    parser.add_argument('--mixed-warp', action='store_true', help='verify the alternating hit/miss raygen and coordinate-tagged accumulation')
    parser.add_argument('--nvk-icd', action='store_true', help='require genuine NVK simulator dispatch and both fence-completed staging readbacks')
    args = parser.parse_args()
    result = compare(args.scene, args.hardware, args.raw_storage or args.nvk_icd, args.original_hardware, args.recompile, args.original_ptx, args.whole_nvk or args.nvk_icd, args.mixed_warp, args.nvk_icd)
    print(json.dumps(result, indent=2))
    if (any(pair['different_pixels'] for pair in result['pairs'].values()) or
            any(any(image['different_pixels'].values()) for image in result.get('storage_images', {}).values())):
        raise SystemExit(1)
