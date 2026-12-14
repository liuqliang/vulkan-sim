"""Bounded real hierarchy tests. Each fixture runs in a fresh process."""
import os
import contextlib
import hashlib
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile

binary = sys.argv[1]
base_env = dict(os.environ)
for key in ('CACHE_HIERARCHY_DRAM_LATENCY', 'CACHE_HIERARCHY_L2_BYPASS',
            'CACHE_HIERARCHY_REPLY_HOLD_UNTIL', 'CACHE_HIERARCHY_NOC'):
    base_env.pop(key, None)


def r(cycle, addr, expected=bytes(32), mask=0xffffffff, delay=1):
    return f'{cycle} R {addr:#x} {mask:#x} {expected.hex()} {delay}'


def w(cycle, addr, value, mask=0xffffffff, delay=1):
    return f'{cycle} W {addr:#x} {mask:#x} {value} {delay}'


evidence_dir = os.environ.get('CACHE_HIERARCHY_EVIDENCE_DIR')
manifest = None
if evidence_dir:
    evidence_path = pathlib.Path(evidence_dir).resolve()
    evidence_path.mkdir(parents=True, exist_ok=False)
    trace_context = contextlib.nullcontext(str(evidence_path))
    manifest = {'status': 'running', 'binary_sha256': hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),
                'generator_sha256': hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), 'cases': []}
else:
    trace_context = tempfile.TemporaryDirectory(prefix='hierarchy-traces-')

with trace_context as tmp:
    def save_manifest():
        if manifest is not None:
            (pathlib.Path(tmp) / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    save_manifest()
    def run(name, rows, env=None, negative=False):
        path = pathlib.Path(tmp) / (name + '.trace')
        path.write_text('\n'.join(rows) + '\n')
        result = subprocess.run([binary, str(path)], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env={**base_env, **(env or {})}, timeout=60)
        if manifest is not None:
            log = pathlib.Path(tmp) / (name + '.log')
            log.write_text(result.stdout)
            manifest['cases'].append({'name': name, 'trace_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'log_sha256': hashlib.sha256(log.read_bytes()).hexdigest(), 'exit': result.returncode,
                'command': [binary, str(path)], 'environment_overrides': env or {}, 'expected_negative': negative})
            save_manifest()
        if negative:
            assert result.returncode != 0 and 'FAIL: read value mismatch' in result.stdout, result.stdout
            print(f'PASS {name}: incorrect read oracle rejected', flush=True)
            return
        if result.returncode:
            raise AssertionError(f'{name}: exit {result.returncode}\n{result.stdout}')
        summary = next(x for x in result.stdout.splitlines() if x.startswith('HIERARCHY '))
        stats = {k: float(v) for k, v in re.findall(r'(\w+)=([0-9.]+)', summary)}
        stats['dram_writeback_commands'] = sum(int(x) for x in re.findall(r'n_wr_bk=(\d+)', result.stdout))
        summary += f" dram_writeback_commands={stats['dram_writeback_commands']}"
        assert stats['sent'] == stats['returned']
        assert stats['external_drained'] == 1
        print(f'PASS {name}: {summary}', flush=True)
        return stats

    cold = [r(0, 0x1000)]
    a = run('cold-dram', cold)
    assert a['dram_rd'] > 0 and a['dram_act'] > 0
    noc = {'CACHE_HIERARCHY_NOC': '1'}
    b = run('noc-cold', cold, noc)
    assert b['last_completion'] - a['last_completion'] == 17
    assert a['max_noc_horizon'] == 1 and b['max_noc_horizon'] == 17
    writes = [w(0, 0x1000, 42)]
    assert run('noc-store', writes, noc) == run('plain-store', writes)
    b = run('cold-dram-slower', cold, {'CACHE_HIERARCHY_DRAM_LATENCY': '100'})
    assert b['last_completion'] - a['last_completion'] == 80
    d = run('trace-delay-is-not-a-timer', [r(0, 0x1000, delay=999)])
    assert a == d
    a = run('l1-hit', [r(0, 0x1000), r(200, 0x1000)])
    assert a['sent'] == 1 and a['dram_req'] == 1
    rows = [r(i * 200, 0x1000 + i * 128) for i in range(5)] + [r(1000, 0x1000)]
    a = run('l1-evict-l2-hit', rows)
    assert a['l2_read_hit'] > 0 and a['dram_req'] == 5
    b = run('noc-l2-hit', rows, noc)
    assert b['last_completion'] - a['last_completion'] == 17
    assert b['max_noc_horizon'] == 17
    assert b['l2_read_hit'] == a['l2_read_hit'] and b['dram_req'] == a['dram_req']
    b = run('l2-bypass', rows, {'CACHE_HIERARCHY_L2_BYPASS': '1'})
    assert b['dram_req'] == 6 and b['last_completion'] > a['last_completion']
    a = run('sector-miss', [r(0, 0x1000), r(200, 0x1020)])
    assert a['l2_sector_miss'] > 0
    # Same set and different DRAM rows: exceeds both caches; dirty victims
    # must generate real writeback traffic/DRAM WR, not only L2 write ACKs.
    rows = [w(i, 0x2000 + i * 0x2000, i + 1) for i in range(64)]
    rows += [r(1000 + i, 0x2000 + i * 0x2000, bytes([i + 1]) * 32) for i in range(64)]
    a = run('dirty-eviction-and-pressure', rows)
    assert a['dram_writeback_commands'] > 0 and a['dram_pre'] > 0 and a['ingress_stalls'] > 0
    a = run('return-path-backpressure', [w(i, 0x1000 + i * 32, i) for i in range(64)],
            {'CACHE_HIERARCHY_REPLY_HOLD_UNTIL': '200'})
    assert a['egress_stalls'] > 0 and a['last_completion'] >= 200
    run('noc-read-backpressure', [r(i, 0x1000 + i * 32) for i in range(64)],
        {**noc, 'CACHE_HIERARCHY_REPLY_HOLD_UNTIL': '400'})
    for seed in range(10):
        rng = random.Random(seed)
        expected = bytearray(32)
        rows = []
        for i in range(100):
            mask = rng.getrandbits(32) | 1
            if rng.randrange(2):
                val = rng.randrange(256)
                rows.append(w(i, 0x1000, val, mask))
                for j in range(32):
                    if mask >> j & 1:
                        expected[j] = val
            else:
                rows.append(r(i, 0x1000, expected, mask))
        run(f'masked-RAW-{seed}', rows)
    run('negative-oracle', [r(0, 0x1000, bytes([255]) * 32)], negative=True)
    if manifest is not None:
        manifest['status'] = 'passed_real_hierarchy_suite'
        save_manifest()
