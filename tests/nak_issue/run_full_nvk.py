"""Compile the FMA and NoContraction programs on two independent NVK ICDs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess

from verify_nvk_compute import HERE, SIM, run, stock_compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('stock-icd', 'nvk-icd', 'shim', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--chipset', required=True, help='hexadecimal Nouveau chipset')
    parser.add_argument('--device', required=True, help='expected hexadecimal PCI device ID')
    parser.add_argument('--sm', choices=('75', '120'), required=True)
    parser.add_argument('--cuda', type=Path, default=Path('/usr/local/cuda-11.8'))
    parser.add_argument('--library', type=Path)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    probe = out / 'capture'
    subprocess.run(['cc', '-std=gnu11', '-O2', '-Wall', '-Werror', HERE / 'nvk_capture.c',
                    '-lvulkan', '-o', probe], check=True)
    results = {}
    for name in ('fused', 'split'):
        case = out / name
        case.mkdir()
        spirv = case / 'input.spv'
        flags = ['-DSPLIT'] if name == 'split' else []
        subprocess.run(['glslangValidator', *flags, '--target-env', 'vulkan1.2', '-V',
                        HERE / 'fma.comp', '-o', spirv], check=True)
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', spirv], check=True)
        for mode, icd in [('stock', args.stock_icd), ('dual', args.nvk_icd)]:
            env = dict(os.environ, VK_DRIVER_FILES=str(icd.resolve(strict=True)), MESA_SHADER_CACHE_DISABLE='true',
                       LD_PRELOAD=str(args.shim.resolve(strict=True)), NOUVEAU_CHIPSET=args.chipset, NAK_DEBUG='print')
            env.pop('VSIM_NVK_EXPORT', None)
            export = [case / 'export'] if mode == 'dual' else []
            with (case / (mode + '.log')).open('w') as log:
                subprocess.run([probe, spirv, args.device, *export], env=env, stdout=log, stderr=log, check=True)
        directory = case / 'export'
        if (directory / 'sm').read_text().strip() != args.sm:
            raise ValueError('compiler shader model differs from the requested comparison')
        result = stock_compare(directory, case / 'stock.log')
        if args.sm == '75':
            lib = args.library or next((SIM / 'lib').glob('gcc-*/cuda-11080/release/nvk/libcudart.so'))
            run(case / 'execution', directory, case / 'stock.log', args.cuda, lib.resolve(), split=name == 'split')
            result['simulation'] = json.loads((case / 'execution/results.json').read_text())
        result['spirv_sha256'] = hashlib.sha256(spirv.read_bytes()).hexdigest()
        results[name] = result
    (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
