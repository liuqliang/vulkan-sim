#!/usr/bin/env python3
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('activity', root/'scripts/parse_replay_activity.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with tempfile.TemporaryDirectory(prefix='rt-replay-activity-') as tmp:
    tmp = Path(tmp)
    for mode, flags in [('O0', ['-O0']), ('O3', ['-O3']),
                        ('san', ['-O1', '-g', '-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-no-pie'])]:
        exe = tmp/mode
        subprocess.run(['g++', '-std=c++11', '-pthread', *flags,
                        '-I'+str(root/'src/cuda-sim'),
                        str(root/'tests/rtcore_replay_activity/fixture.cc'),
                        str(root/'tests/rtcore_replay_activity/cross_tu.cc'),
                        '-o', str(exe)], check=True)
        env = os.environ.copy()
        env.pop('VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_OUTPUT', None)
        env.pop('VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_PERIOD', None)
        subprocess.run([str(exe)], env=env, check=True, timeout=30)
        output = tmp/(mode+'.log')
        env.update(VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_OUTPUT=str(output),
                   VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_PERIOD='2', ASAN_OPTIONS='detect_leaks=0')
        subprocess.run([str(exe)], env=env, check=True, timeout=30)
        result = module.parse(output)
        assert len(result['owners']) == 2
        for rows in result['owners'].values():
            assert rows['node']['issued'] == 4
            assert rows['node']['slot_checks'] == 12
            assert rows['result_commit']['reservation_retry'] == 4
        if mode == 'O3':
            for invalid in ['', '0', '-1', 'x', '1048577']:
                broken = dict(env, VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_PERIOD=invalid)
                p = subprocess.run([str(exe)], env=broken, capture_output=True, timeout=30)
                assert p.returncode != 0 and b'reason=period' in p.stderr
            broken = dict(env, VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_OUTPUT=str(tmp/'missing'/'log'))
            p = subprocess.run([str(exe)], env=broken, capture_output=True, timeout=30)
            assert p.returncode != 0 and b'reason=output_open' in p.stderr
        lines = output.read_text().splitlines()
        for bad in ['\n'.join(lines[:-1]), '\n'.join(lines+[lines[0]]),
                    '\n'.join(lines).replace('slot_checks=12', 'slot_checks=13')]:
            corrupt = tmp/'corrupt.log'
            corrupt.write_text(bad+'\n')
            try:
                module.parse(corrupt)
            except ValueError:
                pass
            else:
                raise AssertionError('invalid report accepted')
        print(mode, 'pass')
