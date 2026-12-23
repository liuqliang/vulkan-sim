"""Relocate the NAK call-frame pass's output into paired functional modules."""
from pathlib import Path
import os
import sys
import tempfile

from rt_program import parse_stage


def apply_machine_frames(shaders, directory, compile_nak):
    sys.path.insert(0, str(Path(os.environ['GPGPUSIM_ROOT']) / 'src/gpgpu-sim'))
    from compile_rt_nak import normalize

    rows = ['CALL_FRAMES']
    functions = {}
    modules = {}
    for shader in shaders:
        body = shader.lines[0].fullLine
        modules[shader.filePath] = body.splitlines(keepends=True)
        for name, fn in parse_stage(shader.filePath, body, source_map=True).items():
            if name in functions:
                raise ValueError(f'duplicate NAK function {name}')
            # Only SSA dataflow matters during planning. NAK returns final
            # offsets for every Local symbol after inserting caller saves.
            fn['local_offsets'] = dict.fromkeys(fn['local'], 0)
            for ordinal, op in enumerate(fn['ops']):
                op['site'] = ordinal
            rows.extend(['F ' + name, *normalize(fn, call_frames=True), 'END'])
            functions[name] = shader.filePath, fn
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        request, result = Path(tmp)/'functions', Path(tmp)/'frames'
        request.write_text('\n'.join(rows) + '\n')
        compile_nak(request, result)
        records = iter(result.read_text().splitlines())
    if next(records) != 'NAK-CALL-FRAMES 2 sm=120':
        raise ValueError('missing NAK machine frames')
    layouts = {}
    before, after = {}, {}
    for row in records:
        tag, data = row.split(' ', 1)
        if tag == 'F':
            name = data
            path, fn = functions[name]
            placed = {}
        elif tag == 'D':
            after.setdefault((path, fn['header_line']), []).append(data)
        elif tag in ('B', 'A'):
            pc, instruction = data.split(' ', 1)
            call = fn['ops'][int(pc)]
            if call['role'] != 'call':
                raise ValueError(f'{name}: NAK frame record outside CALL')
            edits = before if tag == 'B' else after
            edits.setdefault((path, call['line']), []).append(instruction)
        elif tag == 'H':
            symbol, offset, size = data.split()
            if symbol in placed:
                raise ValueError(f'{name}: duplicate Local symbol {symbol}')
            placed[symbol] = int(offset), int(size)
        elif tag == 'J' and name not in layouts:
            layouts[name] = int(data), placed
        else:
            raise ValueError(f'invalid NAK frame record {row}')
    if layouts.keys() != functions.keys():
        raise ValueError('incomplete NAK call-frame layout')
    for shader in shaders:
        output = []
        for n, line in enumerate(modules[shader.filePath], 1):
            key = shader.filePath, n
            output.extend(inst + '\n' for inst in before.get(key, ()))
            output.append(line)
            output.extend(inst + '\n' for inst in after.get(key, ()))
        shader.lines[0].fullLine = ''.join(output)
    return layouts
