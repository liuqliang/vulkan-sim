#!/usr/bin/env python3
"""Build and verify the opt-in C++ compute backend against its pinned dependency.

No renderer/default selection or synthesized RTcore module is changed. Generated
C++ stays in --output; the dependency is supplied explicitly, never auto-fetched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verilator', default=shutil.which('verilator') or '/opt/verilator/v5.050/bin/verilator')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    dep, out = args.dependency.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    qualified_manifests = {
        '0a8f278973998f2332e1f634dc146ae08041083e23f6e0224eca36a3a3fccd0c',
        '3e781d15f5522a121610c056154f28517b907dd973ac7846e65b836db08a7ee9',
        'c51aae8b3a150d1820af0b5070f6d208cc506d60ff101c68f718991877c68ea5',
    }
    manifest = hashlib.sha256((dep / 'manifest.json').read_bytes()).hexdigest()
    if manifest not in qualified_manifests:
        raise SystemExit('compute manifest is not a qualified Custom RTL snapshot')
    commands = []
    # Bounded host use before subprocesses or runtime threads are created.
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

    def run(name, command, cwd=ROOT, env=None):
        commands.append(dict(name=name, command=list(map(str, command)), cwd=str(cwd)))
        with (out / (name + '.log')).open('w') as log:
            subprocess.run(list(map(str, command)), cwd=cwd, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=1200, env=env)

    run('hashes', ['python3', dep / 'tools/verify.py', '--hash-only'], dep)
    flags = ['-O1', '-g', '-fPIC', '-std=c++14']
    if args.sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    includes, libraries = [], []
    for suffix, top in [('Aabb', 'RtAabbCompute'), ('Triangle', 'RtTriangleCompute'),
                        ('Instance', 'RtInstancePreparedCompute')]:
        build = out / suffix
        prefix = 'Vrtc' + suffix
        run('build-' + suffix, [args.verilator, '--cc', '--build', '-j', '2',
            '--top-module', top, '--prefix', prefix, '--Mdir', build,
            '-Wno-fatal', '-DSYNTHESIS', '-f', 'rtl/files.f',
            '-CFLAGS', ' '.join(flags)], dep)
        includes += ['-I' + str(build)]
        libraries.append(build / (prefix + '__ALL.a'))
    config = subprocess.check_output([args.verilator, '-V'], text=True)
    (out / 'verilator-version.txt').write_text(config)
    vr = subprocess.check_output([args.verilator, '--getenv', 'VERILATOR_ROOT'], text=True).strip()
    inc = Path(vr) / 'include'
    source = ROOT / 'src/cuda-sim'
    run('link', ['g++', *flags, '-pthread', '-I' + str(source), '-I' + str(inc),
        '-I' + str(inc / 'vltstd'), *includes,
        ROOT / 'tests/rtcore_custom_compute/test.cc', source / 'rtcore_custom_compute.cc', source / 'rtcore_simplified_numeric.cc',
        source / 'rtcore_custom_ray_codec.cc', *libraries,
        inc / 'verilated.cpp', inc / 'verilated_threads.cpp', '-o', out / 'test'])
    env = os.environ.copy()
    env.update(VULKAN_SIM_RTCORE_NUMERIC_BACKEND='rtl', VULKAN_SIM_RTCORE_COMPUTE_TIMING='rtl')
    if args.sanitize:
        env['LSAN_OPTIONS'] = 'suppressions=' + str(ROOT / 'tests/rtcore_custom_compute/lsan.supp')
    run('test', [out / 'test', dep / 'tests/vectors/input.txt', dep / 'tests/vectors/expected.txt'], env=env)
    text = (out / 'test.log').read_text()
    if 'CUSTOM_CPP_PASS' not in text:
        raise SystemExit('missing completion marker')
    files = list((ROOT / 'tests/rtcore_custom_compute').glob('*'))
    files += list(source.glob('rtcore_custom_*'))
    files += [dep / 'manifest.json', dep / 'tests/vectors/input.txt', dep / 'tests/vectors/expected.txt']
    report = dict(passed=True, scope='C++ component model checked against the frozen RTL trace',
                  compute_manifest_sha256=manifest,
                  sanitizers=args.sanitize, commands=commands, result=text.strip(),
                  lsan_exclusion='Verilator::catName thread-local naming buffer only' if args.sanitize else None,
                  hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()})
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(text, end='')


if __name__ == '__main__':
    main()
