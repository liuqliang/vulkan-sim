#!/usr/bin/env python3
"""Bounded differential tests of the built production DRAM implementation."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import resource
import signal
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--library-dir', required=True)
args = p.parse_args()
out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
library = Path(args.library_dir).resolve()
sim = Path(__file__).resolve().parents[2]
embree = Path(os.environ.get('EMBREE_DIR', sim.parent / 'embree-3.13.4.x86_64.linux'))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
env = os.environ.copy()
for k in ('VULKAN_SIM_HOST_DRAM_EVENT_PROFILE','VULKAN_SIM_HOST_DRAM_EVENT_PROFILE_OUTPUT',
          'VULKAN_SIM_HOST_DRAM_QUIET_OUTPUT'):
    env.pop(k, None)
env.update(VULKAN_SIM_HOST_DRAM_QUIET_FASTPATH='on', VULKAN_SIM_HOST_DRAM_QUIET_CHECK='1')
records = []


def run(command, name, environment=env):
    result = subprocess.run(list(map(str, command)), cwd=sim, env=environment,
                            capture_output=True, text=True, timeout=120)
    (out / (name + '.log')).write_text(result.stdout + result.stderr)
    return result


for optimization in ('O0','O3'):
    binary = out / ('native-' + optimization)
    # Project headers have preexisting warnings; preserve them in the build log.
    command = ['g++','-std=c++14','-'+optimization,'-Wall','-Wextra','-Isrc',
               '-I/usr/local/cuda-11.8/include',
               '-I' + str(embree / 'include'),
               sim/'tests/host_dram_quiet/differential.cc','-L'+str(library),
               '-Wl,-rpath,'+str(library),'-Wl,--allow-shlib-undefined',
               '-lcudart','-lz','-o',binary]
    assert run(command, optimization+'-build').returncode == 0
    result = run(['taskset','-c','136-159',binary], optimization)
    assert result.returncode == 0 and '48 configurations pass' in result.stdout
    records.append(dict(test=optimization, configurations=48, exit=0, command=list(map(str, command))))
    for name in ('bad-timer','bad-payload','bad-return'):
        result = run([binary,name],optimization+'-'+name)
        assert result.returncode == -signal.SIGABRT and 'host_quiet_can_enter(true)' in result.stderr
        records.append(dict(test=optimization+'-'+name, expected_abort=True))
for mode in ('unset','','off','0','shadow','on','1'):
    e = env.copy(); e.pop('VULKAN_SIM_HOST_DRAM_QUIET_FASTPATH',None)
    if mode != 'unset': e['VULKAN_SIM_HOST_DRAM_QUIET_FASTPATH'] = mode
    file = out / ('gate-'+(mode or 'empty')+'.txt'); file.unlink(missing_ok=True)
    e['VULKAN_SIM_HOST_DRAM_QUIET_OUTPUT'] = str(file)
    assert run([binary,'gate'],'gate-'+(mode or 'empty'),e).returncode == 0
    assert file.exists() == (mode in ('shadow','on','1'))
    records.append(dict(test='gate',mode=mode,exit=0,file_created=file.exists()))
for argument in ('unsupported-simple','unsupported-write'):
    result = run([binary,argument],argument)
    assert result.returncode == -signal.SIGABRT and 'requires detailed DRAM' in result.stderr
    records.append(dict(test=argument,expected_abort=True))
for mode, check, output, diagnostic in (
        ('invalid','0',None,'invalid mode'),('on','invalid',None,'invalid check mode'),
        ('on','0',str(out/'missing-parent/report.log'),'output cannot open')):
    e=env.copy();e.update(VULKAN_SIM_HOST_DRAM_QUIET_FASTPATH=mode,VULKAN_SIM_HOST_DRAM_QUIET_CHECK=check)
    if output: e['VULKAN_SIM_HOST_DRAM_QUIET_OUTPUT']=output
    result=run([binary,'gate'],'invalid-'+diagnostic.replace(' ','-'),e)
    assert result.returncode == -signal.SIGABRT and diagnostic in result.stderr
    records.append(dict(test=diagnostic,expected_abort=True))
result={'schema':1,'scope':'native actual production DRAM, not full-simulator sanitizer',
        'library':str(library/'libcudart.so'),
        'library_sha256':hashlib.sha256((library/'libcudart.so').read_bytes()).hexdigest(),
        'checks':records}
(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print('Actual DRAM differential O0/O3: 48 configurations each and all negative gates pass')
