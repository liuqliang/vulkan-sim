#!/usr/bin/env python3
"""Prove the owner tests reject seven independently weakened matchers.

Run run_simplified.py --models first. Reuses its explicit build recipe and model
libraries; mutates only copies in a fresh output directory, never production.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--unit-results', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
out = a.output.resolve()
out.mkdir(parents=True, exist_ok=False)
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
summary = json.loads((a.unit_results / 'summary.json').read_text())
assert summary['passed']
base = next(c['command'] for c in summary['commands'] if c['name'] == 'build-triangle-driver')
source = ROOT / 'src/cuda-sim/rtcore_v05_primitive_timing_driver.cc'
assert str(source) in base
original = source.read_text()
fields = {
    'sm': 'p.owner.owner_hw_sid == owner.owner_hw_sid',
    'request': 'p.owner.request_identity == owner.request_identity',
    'generation': 'p.owner.generation == owner.generation',
    'resident_warp': 'p.owner.resident_warp_id == owner.resident_warp_id',
    'private_slot': 'p.owner.private_slot_id == owner.private_slot_id',
    'lane': 'p.owner.lane_id == owner.lane_id',
    'operation': 'p.target_operation_seq == seq',
}
results = []
for field, predicate in fields.items():
    assert original.count(predicate) == 1, predicate
    mutated = out / (field + '.cc')
    mutated.write_text(original.replace(predicate, 'true /* deliberate missing match */'))
    binary = out / field
    command = [str(mutated) if x == str(source) else x for x in base]
    command[command.index('-o') + 1] = str(binary)
    with (out / (field + '-build.log')).open('w') as f:
        subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=600)
    env = dict(os.environ, VULKAN_SIM_RTCORE_BACKEND_EVENTS='off',
               LSAN_OPTIONS='suppressions=' + str(ROOT/'tests/rtcore_custom_compute/lsan.supp'))
    with (out / (field + '.log')).open('w') as f:
        r = subprocess.run([str(binary)], cwd=ROOT, env=env, stdout=f,
                           stderr=subprocess.STDOUT, timeout=60)
    log = (out / (field + '.log')).read_text()
    # Compiler failures, unrelated crashes and sanitizer errors do not count.
    assert r.returncode == -6 and '!p::private_result' in log and 'Assertion' in log, (field, r.returncode, log[-1000:])
    results.append(dict(field=field, rejected=True, returncode=r.returncode, command=command))
    print('OWNER_MUTATION_REJECTED', field, flush=True)
(out/'summary.json').write_text(json.dumps(dict(passed=True, mutations=results,
    production_changed=False), indent=2)+'\n')
