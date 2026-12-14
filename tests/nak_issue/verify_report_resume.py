"""Check both ReportIntersection return values after Any-Hit and a real Local spill."""
import argparse
import json
import re
from pathlib import Path
import struct

from rt_scene import require


def check(run, expected):
    root = run / 'mesa/gpgpusimShaders'
    program = json.loads((root / 'pipeline_0.native/pipeline.rtir').read_text())
    require(json.loads((run / 'run.json').read_text())['exit_code'] == 0, 'renderer failed')
    stages = {int(i): v for i, v in program['nvk_sources'].items()
              if v['stage'] == 4096 and v.get('shader_parts', len(v['parts'])) == 3}
    require(stages, 'missing two-report intersection shader')
    for sid, stage in stages.items():
        require(stage['scratch'] >= 16, 'suspended Report frame is too small')
        ops = [p['ops'] for p in stage['parts']]
        result_op = 'sim.vsim_report_result'
        if stage.get('abi_version') == 1:
            slots = (Path(__file__).resolve().parents[2] / 'tools/nak_rt/abi_slots.def').read_text()
            slot = re.findall(r'^VSIM_ABI_SLOT\((\w+)\)$', slots, re.M).index('REPORT_RESULT')
            result_op = f'sim.vsim_abi_input.{slot}'
        require(any(op.startswith('st.local.') for op in ops[0]) and
                any(op.startswith('ld.local.') for op in ops[1]) and
                result_op in ops[1], f'missing Report spill/result in stage {sid}')
    seen, local = set(), set()
    with (run / 'issue').open() as trace:
        for line in trace:
            if not line.startswith('NAK_ISSUE '):
                continue
            f = dict(word.split('=', 1) for word in line.split()[1:])
            if f['object'] == '-':
                continue
            sid, part, _ = map(int, f['object'].split('/'))
            if sid in stages and f['op'].startswith(('ld.local.', 'st.local.')):
                local.add((part, f['op'].split('.')[0]))
    require({(0, 'st'), (1, 'ld')} <= local, 'Local save and resume were not issued')
    pixel = struct.pack('<4f', expected, expected, expected, 1)
    with (run / 'render.log').open() as log:
        for line in log:
            if not line.startswith('STORAGE_IMAGE_WRITE '):
                continue
            f = dict(word.split('=', 1) for word in line.split()[1:])
            key = tuple(int(f[k]) for k in ('binding', 'x', 'y'))
            require(key not in seen and bytes.fromhex(f['data']) == pixel, f'bad resumed result {key}')
            seen.add(key)
    require(seen == {(b,x,y) for b in (1,2) for x in range(4) for y in range(4)}, 'incomplete writeback')
    return dict(pixels_per_binding=16, rgba32f_hex=pixel.hex(), saved_and_restored=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('accepted', type=Path)
    parser.add_argument('ignored', type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(accepted=check(args.accepted, 1), ignored=check(args.ignored, -1)), indent=2))
