"""Run the full-NVK compute pair and compare with an independently captured stock ICD."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM / 'tools/nak_rt'))
from nvk_dual import dual, instructions


def stock_compare(directory, log):
    text = log.read_text().split('BEGIN_PIPELINE\n')[1].split('END_PIPELINE')[0]
    schedule = text.split('NAK IR after calc_instr_deps:\n')[1].split('\n\n')[0]
    if schedule.strip() != (directory / 'scheduled.nak').read_text().strip():
        raise ValueError('scheduled instructions, registers or dependencies differ from stock NVK')
    hexwords = text.split('Encoded shader:\n')[1].strip().split()
    encoded = b''.join(struct.pack('<I', int(word, 16)) for word in hexwords)
    if encoded != (directory / 'native.bin').read_bytes() or len(encoded) != len(instructions(schedule)) * 16:
        raise ValueError('machine code differs from stock NVK')
    return dict(instructions=len(encoded) // 16, bytes=len(encoded), sha256=hashlib.sha256(encoded).hexdigest())


def run(out, directory, stock, cuda, lib, split=False):
    reference = stock_compare(directory, stock)
    ptx, timing = dual(directory)
    out.mkdir(parents=True, exist_ok=False)
    ptx_path = out / 'functional.ptx'
    ptx_path.write_text(ptx)
    native = out / 'timing.nak'
    native.write_text(timing)
    binary = out / 'nvk_compute'
    fixture = out / 'fixture.o'
    cubin, fatbin = out / 'functional.cubin', out / 'functional.fatbin'
    subprocess.run([cuda / 'bin/ptxas', '-arch=sm_75', ptx_path, '-o', cubin], check=True)
    subprocess.run([cuda / 'bin/fatbinary', '--64', '--create=' + str(fatbin),
                    '--image=profile=sm_75,file=' + str(cubin),
                    '--image=profile=compute_75,file=' + str(ptx_path)], check=True)
    subprocess.run([cuda / 'bin/nvcc', '-ccbin', 'g++-11', '-gencode', 'arch=compute_75,code=sm_75',
                    '-gencode', 'arch=compute_75,code=compute_75', '--cudart', 'shared',
                    '-c', HERE / 'nvk_compute.cu', '-o', fixture], check=True)
    subprocess.run(['objcopy', '--update-section', '.nv_fatbin=' + str(fatbin), fixture], check=True)
    subprocess.run([cuda / 'bin/nvcc', '-ccbin', 'g++-11', '--cudart', 'shared', fixture,
                    '-o', binary], check=True)
    embedded = subprocess.check_output([cuda / 'bin/cuobjdump', '--dump-ptx', binary], text=True)
    if ''.join(ptx.split()) not in ''.join(embedded.split()):
        raise ValueError('test executable did not embed the emitted PTX')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('PTX_', 'GPGPUSIM_', 'VULKAN_SIM_', 'CUOBJDUMP_'))}
    env.update(json.loads((SIM / 'tests/ordinary_lsu/runtime_env.json').read_text())['sram'])
    env.update(CUDA_INSTALL_PATH=str(cuda), PTXAS_CUDA_INSTALL_PATH=str(cuda),
               PATH=str(cuda / 'bin') + ':' + env['PATH'], GPGPUSIM_ROOT=str(SIM),
               LD_LIBRARY_PATH=str(lib.parent), CUOBJDUMP_SIM_FILE='jj',
               VULKAN_SIM_NAK_PROGRAM=str(native))
    cfg = SIM / 'configs/tested-cfgs/SM75_RTX2060'
    expected = [(16*i, line.split()[1]) for i, line in enumerate(
                line for line in timing.splitlines() if line.startswith('I '))]
    ops = {op.split('.')[0] for _, op in expected}
    if split and (not {'fadd', 'fmul'} <= ops or 'ffma' in ops):
        raise ValueError('NoContraction violated')
    if not split and 'ffma' not in ops:
        raise ValueError('missing FFMA')
    results = {}
    for mode in ['off', 'timing']:
        work = out / mode
        work.mkdir()
        (work / 'gpgpusim.config').write_text((cfg / 'gpgpusim.config').read_text() +
                                              '\n-gpgpu_max_simulated_rt_kernels 0\n')
        shutil.copy2(cfg / 'config_turing_islip.icnt', work)
        trace = work / 'issue'
        sim_env = dict(env, VULKAN_SIM_NAK_MODE=mode, VULKAN_SIM_NAK_TRACE='1', VULKAN_SIM_NAK_TRACE_FILE=str(trace))
        with (work / 'run.log').open('w') as f:
            proc = subprocess.run([binary, *(['split'] if split else [])], cwd=work, env=sim_env,
                                  stdout=f, stderr=subprocess.STDOUT, timeout=90)
        log = (work / 'run.log').read_text(errors='replace')
        bits = re.findall(r'^NVK_BITS (\w+ \w+ \w+) -> (\w+) expected (\w+)$', log, re.M)
        if proc.returncode or len(bits) != 5 or any(actual != wanted for _, actual, wanted in bits):
            raise ValueError(f'{mode} functional test failed: see {work}/run.log')
        results[mode] = [actual for _, actual, _ in bits]
        if mode == 'timing':
            issues = [(int(pc, 16), op) for pc, op in re.findall(
                r'NAK_ISSUE .*?pc=(\w+) op=(\S+) mask=00000001', trace.read_text())]
            if issues != expected * len(bits):
                raise ValueError('strict issue sequence differs from stock NAK')
            reference['warp_issues'] = len(issues)
    if results['off'] != results['timing']:
        raise ValueError('PTX and strict NAK produced different bits')
    report = dict(stock=reference, result_bits=results)
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['export', 'stock_log', 'out']:
        p.add_argument(key, type=Path)
    p.add_argument('--cuda', type=Path, default=Path('/usr/local/cuda-11.8'))
    p.add_argument('--library', type=Path)
    p.add_argument('--split', action='store_true')
    args = p.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    lib = args.library or next((SIM / 'lib').glob('gcc-*/cuda-11080/release/nvk/libcudart.so'))
    run(args.out.resolve(), args.export.resolve(), args.stock_log, args.cuda, lib.resolve(), args.split)
