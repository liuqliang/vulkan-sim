#!/usr/bin/env python3
"""Exercise Custom through the existing Node and Triangle consumers.

--models is a successful sanitized run.py output, reused to avoid regenerating
the unchanged numerical component. This does not select a renderer backend.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--graphics', type=Path, help='Optional six-box RTL cycle calibration workspace')
    args = parser.parse_args()
    models, out = args.models.resolve(), args.output.resolve()
    manifest = json.loads((models / 'summary.json').read_text())
    assert manifest['passed'] and manifest['sanitizers']
    out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    src = ROOT / 'src/cuda-sim'
    names = ['typed_primitive_kernel', 'typed_instance_kernel', 'typed_blas_decode_context', 'typed_node_kernel',
             'typed_stack_kernel', 'private_frontier_layout', 'short_stack_replay',
             'short_stack_shared_codec', 'private_state_352_codec', 'private_state_352_live_bridge',
             'private_state_384_codec', 'fetch_target_queue', 'request_owner_binding',
             'timing_driver', 'instance_timing_driver', 'stall_attribution', 'private_state_139_codec']
    sources = [src / ('rtcore_v05_' + n + '.cc') for n in names]
    sources += [src / (n + '.cc') for n in ['rtcore_custom_compute', 'rtcore_simplified_numeric', 'rtcore_custom_ray_codec', 'rtcore_custom_instance', 'rtcore_custom_node', 'rtcore_custom_triangle']]
    test = ROOT / 'tests/rtcore_custom_compute/consumer_test.cc'
    verilator = '/opt/verilator/v5.050/bin/verilator'
    inc = Path(subprocess.check_output([verilator, '--getenv', 'VERILATOR_ROOT'], text=True).strip()) / 'include'
    libs = [models / k / ('Vrtc' + k + '__ALL.a') for k in ['Aabb', 'Triangle', 'Instance']]
    command = ['g++', '-std=c++14', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
               '-Wno-unused-parameter', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
               '-fno-omit-frame-pointer', '-no-pie', '-ffp-contract=off', '-fno-fast-math',
               '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections', '-pthread',
               '-I' + str(src), '-isystem', str(inc), '-isystem', str(inc / 'vltstd')]
    command += ['-I' + str(models / k) for k in ['Aabb', 'Triangle', 'Instance']]
    runtime_objects = []
    commands = []
    for name in ['verilated', 'verilated_threads']:
        obj = out / (name + '.o')
        runtime_command = ['g++', '-std=c++14', '-O1', '-g', '-pthread',
                           '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                           '-I' + str(inc), '-I' + str(inc / 'vltstd'), '-c',
                           str(inc / (name + '.cpp')), '-o', str(obj)]
        with (out / (name + '.log')).open('w') as log:
            subprocess.run(runtime_command, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=300)
        commands.append(runtime_command)
        runtime_objects.append(obj)
    command += list(map(str, [test, *sources, *libs, *runtime_objects]))
    command += ['-o', str(out / 'test')]
    with (out / 'build.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    env = os.environ.copy()
    env['LSAN_OPTIONS'] = 'suppressions=' + str(ROOT / 'tests/rtcore_custom_compute/lsan.supp')
    results = {}
    for mode in ['off', 'shadow', 'on']:
        env['VULKAN_SIM_RTCORE_BACKEND_EVENTS'] = mode
        with (out / ('test-' + mode + '.log')).open('w') as log:
            subprocess.run([str(out / 'test')], stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=120, env=env)
        results[mode] = (out / ('test-' + mode + '.log')).read_text()
        assert 'CUSTOM_CONSUMER_PASS' in results[mode]
    assert len(set(results.values())) == 1
    result = results['off']
    if args.graphics:
        graphics = args.graphics.resolve()
        rtl = graphics / 'code/rtl'
        if not rtl.is_dir():
            rtl = graphics / 'rtl'
        dep = rtl / 'rt-compute'
        if not dep.is_dir():
            dep = rtl / 'deps/rt-compute'
        if hashlib.sha256((dep / 'manifest.json').read_bytes()).hexdigest() != manifest['compute_manifest_sha256']:
            raise SystemExit('The supplied C++ models and RTL checkout use different compute manifests')
        tb = ROOT / 'tests/rtcore_custom_compute/node_cycle_tb.sv'
        rtl_command = ['iverilog', '-g2012', '-s', 'custom_node_cycle_tb', '-f', 'rtl/files.f']
        import sys
        sys.path.insert(0, str(rtl / 'rt_producer'))
        from source_layout import source_files
        rtl_command += [str(p) for p in source_files([
            'RtBackendV1NodeTypes.sv', 'RtSimulatorFp32Add.sv', 'RtSimulatorNodeCandidateSort.sv',
            'RtBackendV1CustomOperandAdapters.sv', 'RtBackendV1NodeCustomNumericWork.sv'])]
        rtl_command += [str(tb), '-o', str(out / 'node.vvp')]
        with (out / 'node-rtl-build.log').open('w') as log:
            subprocess.run(rtl_command, cwd=dep,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
        rtl_output = subprocess.check_output(['vvp', str(out / 'node.vvp')], text=True, timeout=120)
        (out / 'node-rtl.log').write_text(rtl_output)
        assert re.findall(r'NODE_DONE (\d+) (\d+)', result) == re.findall(r'NODE_DONE (\d+) (\d+)', rtl_output)
        commands += [rtl_command, ['vvp', str(out / 'node.vvp')]]
    files = [test, *sources, *libs, Path(__file__), models / 'summary.json']
    files += [src / ('rtcore_v05_' + n + '.h') for n in names]
    files += [src / ('rtcore_custom_' + n + '.h') for n in ['instance', 'node', 'triangle']]
    if args.graphics:
        files += [tb] + [Path(p) for p in rtl_command if p.endswith('.sv')]
    report = dict(passed=True, scope='Custom Node/Triangle consumers; runtime acceptance is a separate render suite',
                  commands=commands + [command, [str(out / 'test')]], output=result,
                  backend_event_modes=results,
                  hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(result, end='')

if __name__ == '__main__':
    main()
