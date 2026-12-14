"""Emit CUDA-Sim PTX and strict SM75 timing from one full NVK compute compilation."""
import argparse
import hashlib
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/gpgpu-sim'))
from export_nak_program import export, ptx_body

ROOT_SIZE = 64  # one NVK root argument, including the push range of fma.comp
SSA = r'%(?:u?r)\d+'
CBUF = r'c\[0x0\]\[(0x[0-9a-f]+)\]'


def instructions(ir):
    return [s.strip().split('//')[0].strip() for s in ir.splitlines()
            if s.strip() and not s.lstrip().startswith(('block', '}'))]


def emit_compute(ir):
    if len(re.findall(r'^block', ir, re.M)) != 1:
        raise ValueError('compute PTX exporter requires a single basic block')
    regs, code, effects = {}, [], {}

    def reg():
        return f'%w{len(regs)}'

    def operand(src):
        if src in regs:
            return regs[src]
        cb = re.fullmatch(CBUF, src)
        if cb:
            offset = int(cb[1], 16)
            if offset % 4 or offset + 4 > ROOT_SIZE:
                raise ValueError(f'constant outside the launch root: {src}')
            key = ('root', offset)
            if key not in regs:
                regs[key] = reg()
                code.append(f'ld.param.b32 {regs[key]}, [root+{offset}];')
            return regs[key]
        raise ValueError(f'unsupported or undefined compute operand {src}')

    for site, line in enumerate(instructions(ir)):
        dest, sep, body = line.partition('=')
        op, *args = (body if sep else dest).split()
        if sep:
            dest = dest.strip()
            if not re.fullmatch(SSA, dest) or dest in regs:
                raise ValueError(f'invalid SSA definition {line}')
            src = [operand(arg) for arg in args]
            if op == 'copy' and len(src) == 1:
                inst = 'mov.b32'
            elif op.split('.')[0] in ('ffma', 'fmul', 'fadd') and op.split('.')[1:] in ([], ['ftz']):
                name = {'ffma': 'fma', 'fmul': 'mul', 'fadd': 'add'}[op.split('.')[0]]
                if len(src) != (3 if name == 'fma' else 2):
                    raise ValueError(f'invalid floating-point operation {line}')
                inst = name + '.rn' + ('.ftz' if op.endswith('.ftz') else '') + '.f32'
            else:
                raise ValueError(f'unsupported compute operation {line}')
            regs[dest] = reg()
            code.append(f'{inst} ' + ', '.join([regs[dest], *src]) + ';')
        elif op == 'st.global.a64.strong.gpu.b32':
            mem = re.fullmatch(r'\[\{(' + SSA + r') (' + SSA + r')\}\] (' + SSA + ')', ' '.join(args))
            if not mem:
                raise ValueError(f'unsupported global store {line}')
            lo, hi, val = map(operand, mem.groups())
            code.extend([f'cvt.u64.u32 %lo, {lo};', f'cvt.u64.u32 %hi, {hi};',
                         'shl.b64 %hi, %hi, 32;', 'or.b64 %addr, %lo, %hi;',
                         f'st.global.b32 [%addr], {val};'])
            effects[site] = code[-1]
        elif op == 'exit' and not args:
            effects[site] = 'ret;'
            code.append('ret;')
        else:
            raise ValueError(f'unsupported compute effect {line}')
    prefix = ['.version 7.5', '.target sm_75', '.address_size 64',
              f'.visible .entry nvk_compute(.param .align 8 .b8 root[{ROOT_SIZE}])',
              '{', f'  .reg .b32 %w<{len(regs)}>;', '  .reg .b64 %lo, %hi, %addr;']
    return '\n'.join([*prefix, *('  ' + op for op in code), '}', '']), effects


def dual(directory):
    if (directory / 'sm').read_text().strip() != '75':
        raise ValueError('strict timing requires SM75')
    legal = (directory / 'legal.nak').read_text()
    scheduled = (directory / 'scheduled.nak').read_text()
    sites = (directory / 'sites').read_text().splitlines()
    if len(sites) != len(instructions(scheduled)):
        raise ValueError('incomplete scheduled origin table')
    ptx, effects = emit_compute(legal)
    bindings = {}
    for i, site in enumerate(sites):
        if site != '-' and int(site) in effects:
            bindings[hex(i * 16)] = effects.pop(int(site))
    if effects:
        raise ValueError(f'lost effects during register allocation: {effects}')
    digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
    kernel = 'nvk_compute'
    mapping = dict(kernel=kernel, sites=bindings, ir_sha256=digest(scheduled),
                   ptx_sha256=digest('\n'.join(ptx_body(ptx, kernel)) + '\n'))
    return ptx, export(scheduled, ptx, mapping)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    path = parser.parse_args().directory
    ptx, native = dual(path)
    (path / 'functional.ptx').write_text(ptx)
    (path / 'timing.nak').write_text(native)
