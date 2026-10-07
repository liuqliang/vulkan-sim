#!/usr/bin/env python3
"""Run bounded observer checks; this does not sanitize the whole simulator."""
from pathlib import Path
import argparse
import json
import os
import resource
import signal
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
args = p.parse_args()
out = Path(args.output).resolve()
out.mkdir(parents=True, exist_ok=True)
here = Path(__file__).resolve().parent
sim = here.parents[1]
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
results = []


def execute(command, name, env=None):
    result = subprocess.run(list(map(str, command)), env=env, capture_output=True, text=True, timeout=120)
    (out / (name + '.log')).write_text(result.stdout + result.stderr)
    return result


for name, flags in [('o0', ['-O0']), ('o3', ['-O3']),
                    ('san', ['-O1', '-g', '-fsanitize=address,undefined', '-fno-omit-frame-pointer'])]:
    binary = out / ('helper-' + name)
    command = ['g++', '-std=c++14', '-Wall', '-Wextra', '-Werror', *flags, here / 'test.cc', '-o', binary]
    assert execute(command, name + '-build').returncode == 0
    assert execute([binary], name).returncode == 0
    negative = execute([binary, 'bad-beat'], name + '-negative')
    assert negative.returncode == -signal.SIGABRT and 'Assertion' in negative.stderr
    results.append(dict(test=name, command=list(map(str, command)), exit=0, negative_exit=negative.returncode))

binary = out / 'gate-test'
command = ['g++', '-std=c++14', '-O3', '-Wall', '-Wextra', '-Werror', here / 'gate.cc',
           sim / 'src/gpgpu-sim/host_dram_event_profile.cc', '-o', binary]
assert execute(command, 'gate-build').returncode == 0
for mode in ('unset', '', '0', 'off', 'FALSE', 'no', '1', 'on'):
    env = os.environ.copy()
    env.pop('VULKAN_SIM_HOST_DRAM_EVENT_PROFILE', None)
    if mode != 'unset':
        env['VULKAN_SIM_HOST_DRAM_EVENT_PROFILE'] = mode
    output = out / ('gate-' + (mode or 'empty') + '.txt')
    output.unlink(missing_ok=True)
    env['VULKAN_SIM_HOST_DRAM_EVENT_PROFILE_OUTPUT'] = str(output)
    assert execute([binary], 'gate-' + (mode or 'empty'), env).returncode == 0
    active = mode in ('1', 'on')
    assert output.exists() == active
    if active:
        assert output.read_text() == 'gate probe\n'
    results.append(dict(test='gate', mode=mode, exit=0, file_created=active))
env['VULKAN_SIM_HOST_DRAM_EVENT_PROFILE_OUTPUT'] = str(out / 'missing-parent/report.log')
negative = execute([binary], 'gate-invalid-output', env)
assert negative.returncode == -signal.SIGABRT and 'output cannot open' in negative.stderr
results.append(dict(test='invalid-output', negative_exit=negative.returncode))
env.pop('VULKAN_SIM_HOST_DRAM_EVENT_PROFILE_OUTPUT')
fallback = execute([binary], 'gate-fallback', env)
assert fallback.returncode == 0 and fallback.stdout == 'gate probe\n'
results.append(dict(test='fallback', exit=0))
assert execute([sys.executable, here / 'check_analyzer.py'], 'analyzer').returncode == 0
results.append(dict(test='analyzer', exit=0, corruption_controls_rejected=11))
(out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
print('observer helper checks passed; full-simulator sanitizer coverage is not claimed')
