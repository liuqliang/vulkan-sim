#!/usr/bin/env python3
"""Exercise the actual Private array, bank timing and Instance post carrier."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    names = ['private_state_139_codec', 'private139_atomic_sram', 'private139_field_contract',
             'short_stack_replay', 'typed_node_kernel', 'instance_timing_driver']
    src = ROOT / 'src/cuda-sim'
    sources = [src / ('rtcore_v05_' + n + '.cc') for n in names]
    test = ROOT / 'tests/rtcore_custom_compute/private_lifetime_test.cc'
    commands = []
    for mode in ['O0', 'O3']:
        command = ['g++', '-std=c++14', '-' + mode, '-g', '-Wall', '-Wextra', '-Werror',
                   '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                   '-fno-omit-frame-pointer', '-no-pie', '-ffunction-sections',
                   '-fdata-sections', '-Wl,--gc-sections', '-I' + str(src),
                   str(test), *map(str, sources), '-o', str(out / mode)]
        commands.append(command)
        with (out / ('build-' + mode + '.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        with (out / (mode + '.log')).open('w') as log:
            subprocess.run([str(out / mode)], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    assert (out / 'O0.log').read_bytes() == (out / 'O3.log').read_bytes()
    files = [test, *sources, Path(__file__), src / 'rtcore_v05_private_state_139_codec.h',
             src / 'rtcore_v05_instance_timing_driver.h', src / 'vulkan_ray_tracing.cc']
    report = dict(passed=True, commands=commands, output=(out / 'O0.log').read_text(),
                  scope='actual storage/bank/post APIs; not rendered Custom integration',
                  hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['output'], end='')

if __name__ == '__main__':
    main()
