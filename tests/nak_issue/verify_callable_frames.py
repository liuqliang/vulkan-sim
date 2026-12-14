"""Verify nested ExecuteCallableKHR through the caller's Local CallableData."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from rt_scene import require


def fields(line):
    return dict(token.split('=', 1) for token in line.split()[1:])


def check(scene):
    expected = struct.pack('<4f', 0.75, 0.25, 0.5, 0.0)
    keys = {(binding, x, y) for binding in (1, 2) for x in range(4) for y in range(4)}
    for mode in ('ptx', 'nak'):
        run = scene / mode
        require(json.loads((run / 'run.json').read_text())['exit_code'] == 0, f'{mode} failed')
        seen = set()
        with (run / 'render.log').open() as log:
            for line in log:
                if line.startswith('STORAGE_IMAGE_WRITE '):
                    row = fields(line)
                    key = tuple(int(row[k]) for k in ('binding', 'x', 'y'))
                    require(key not in seen and bytes.fromhex(row['data']) == expected,
                            f'{mode} did not preserve both Local objects at {key}')
                    seen.add(key)
        require(seen == keys, f'{mode} missed a storage-image write')

    root = scene / 'nak/mesa/gpgpusimShaders/pipeline_0.native'
    program = json.loads((root / 'pipeline.rtir').read_text())
    targets = {inst['site']: (fn_name, inst['args'][0])
               for stage in program['stages'] for fn_name, fn in stage['functions'].items()
               for inst in fn['ops'] if inst['role'] == 'call' and
               inst['args'][0].startswith('__rt_sm_callable_entry_')}
    calls = Counter()
    with (scene / 'nak/issue').open() as issue:
        for line in issue:
            if line.startswith('NAK_ISSUE '):
                row = fields(line)
                edge = targets.get(int(row['site']))
                if edge and row['op'] == 'sim.call':
                    calls[edge] += int(row['effect_mask'], 16).bit_count()
    require(len(calls) == 2 and all(lanes == 16 for lanes in calls.values()),
            f'incomplete nested Callable dispatch {calls}')
    require(any((callee, child) in calls and child != callee
                for caller, callee in calls if 'RAYGEN' in caller
                for _, child in calls), 'second CALL did not originate from the first callee')
    return dict(pixels_per_binding=16, rgba32f_hex=expected.hex(),
                call_edges=[dict(caller=a, callee=b, lanes=n) for (a, b), n in calls.items()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path, help='directory containing the ptx/ and nak/ captures')
    print(json.dumps(check(parser.parse_args().scene), indent=2))
