#!/usr/bin/env python3
"""Actual ordinary CUDA LSU, independent functional oracle, gate/O parity."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_hash():
    h = 1469598103934665603
    inp = [(i * 12347 + 0x76543210) & 0xffffffff for i in range(512)]
    for stride in (1, 9, 65):
        for i in range(512):
            j = i * stride % 512
            stored = ((inp[j] ^ (i * 17)) + 0x1020304) & 0xffffffff
            result = stored ^ inp[(j + 7) % 512] ^ (j % 32 + 1)
            for value in (result, stored):
                h = ((h ^ value) * 1099511628211) & 0xffffffffffffffff
    return h


def check_events(lines):
    grouped = collections.defaultdict(dict)
    for line in lines:
        row = dict(re.findall(r'(\w+)=([^ ]+)', line))
        phases = grouped[row['uid']]
        assert row['phase'] not in phases, ('duplicate real handshake', row)
        phases[row['phase']] = row
    cached = {uid: phases for uid, phases in grouped.items() if 'cache' in phases}
    writes = reads_returned = merged_waiters = 0
    for phases in cached.values():
        start = phases['cache']
        for row in phases.values():
            assert all(row[k] == start[k] for k in ('sid', 'address', 'bytes', 'write', 'kind'))
            assert int(row['cycle']) >= int(start['cycle'])
        if start['write'] == '1':
            assert 'ack' in phases and 'writeback_l1' not in phases
            writes += 1
        elif 'writeback_l1' in phases:
            assert 'ack' not in phases
            # The unchanged MSHR may merge multiple logical Cache requests
            # into one physical response. Every waiter still consumes the
            # real L1 writeback port with its original UID. Do not invent a
            # separate FIFO response for each merged waiter.
            if 'fifo' in phases:
                assert int(phases['writeback_l1']['cycle']) >= int(phases['fifo']['cycle'])
            else:
                merged_waiters += 1
            reads_returned += 1
        else:
            # HIT releases the load in the existing cache service point; no
            # physical miss reply/writeback may be fabricated for this UID.
            assert start['status'] == '0' and set(phases) == {'cache'}
    assert writes == 576 and reads_returned == 1536
    return {'cache_accepts': len(cached), 'write_acks': writes,
            'miss_read_writebacks': reads_returned,
            'logical_waiters_without_physical_FIFO': merged_waiters,
            'other_FIFO_UIDs': len(grouped) - len(cached)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', required=True, type=Path)
    ap.add_argument('--cuda', type=Path, default=Path('/usr/local/cuda-11.8'))
    ap.add_argument('--library-dir', type=Path, default=SIM / 'lib/gcc-13.3.0/cuda-11080/release')
    args = ap.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)  # never overwrite failed evidence
    lib = args.library_dir.resolve() / 'libcudart.so'
    sources = [*sorted(p for p in HERE.iterdir() if p.is_file()),
               SIM / 'libcuda/cuda_runtime_api.cc', SIM / 'src/gpgpu-sim/shader.cc']
    manifest = {'status': 'running', 'simulator_commit': subprocess.check_output(
        ['git', '-C', str(SIM), 'rev-parse', 'HEAD'], text=True).strip(),
        'source_hashes': {str(p): sha(p) for p in sources}, 'library': str(lib),
        'library_sha256': sha(lib), 'oracle': expected_hash(), 'runs': [],
        'boundaries': ['standalone ordinary CUDA, no RT operations',
                       'functional backing is existing M model, not Cache payload forwarding',
                       'SM75_RTX2060 resources unchanged, kernel-count exit disabled for host oracle',
                       'ideal instruction/constant mode is a directed test variable',
                       'test event trace is default-off O only',
                       'not full Simulator/PMU S00-S11 acceptance']}
    manifest_path = root / 'manifest.json'
    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(('VULKAN_SIM_', 'GPGPUSIM_', 'PTX_', 'CUOBJDUMP_'))}
    binary = root / 'ordinary'
    compile_command = [str(args.cuda / 'bin/nvcc'), '-ccbin', '/usr/bin/g++-11',
        '-std=c++14', '-arch=compute_52', '-code=sm_52,compute_52', '--cudart', 'shared',
        str(HERE / 'ordinary.cu'), '-o', str(binary)]
    manifest['compile_command'] = compile_command
    with (root / 'compile.log').open('w') as f:
        subprocess.run(compile_command, env=clean, stdout=f, stderr=subprocess.STDOUT, check=True)
    manifest['host_binary_sha256'] = sha(binary)
    base_env = {**clean, 'GPGPUSIM_ROOT': str(SIM), 'CUDA_INSTALL_PATH': str(args.cuda),
        'PATH': str(args.cuda / 'bin') + ':' + clean.get('PATH', ''),
        'LD_LIBRARY_PATH': str(args.library_dir.resolve()) + ':' + clean.get('LD_LIBRARY_PATH', ''),
        'CUOBJDUMP_SIM_FILE': 'jj'}  # existing modern-PTX extraction setup
    ldd = subprocess.check_output(['ldd', str(binary)], env=base_env, text=True)
    (root / 'ldd.log').write_text(ldd)
    assert str(lib.parent / 'libcudart.so.11.0') in ldd, ldd
    configs = json.loads((HERE / 'runtime_env.json').read_text())
    observed = {}
    try:
        for profile in ('sram', 'shared'):
            for ideal in (0, 1):
                for enabled, trace in ((0, 1), (1, 1), (1, 0)):
                    name = f'{profile}-ideal{ideal}-common{enabled}-trace{trace}'
                    run = root / name; run.mkdir()
                    for p in (SIM / 'configs/tested-cfgs/SM75_RTX2060').iterdir():
                        if p.is_file(): shutil.copyfile(p, run / p.name)
                    with (run / 'gpgpusim.config').open('a') as f:
                        f.write(f'\n-gpgpu_max_simulated_rt_kernels 0\n-gpgpu_perfect_inst_const_cache {ideal}\n')
                    env = {**base_env, **configs[profile],
                        'VULKAN_SIM_RTCORE_BACKEND_V1_LSU_RESPONSES': str(enabled),
                        'VULKAN_SIM_TEST_ORDINARY_LSU_ORDER': str(trace)}
                    command = ['taskset', '-c', '0-15', str(binary)]
                    request = {'command': command, 'cwd': str(run),
                        'environment': {k: v for k, v in env.items() if k not in clean},
                        'config_hashes': {p.name: sha(p) for p in run.iterdir() if p.is_file()}}
                    (run / 'command.json').write_text(json.dumps(request, indent=2) + '\n')
                    with (run / 'run.log').open('w') as f:
                        result = subprocess.run(command, cwd=run, env=env, stdout=f,
                                                stderr=subprocess.STDOUT, timeout=120)
                    text = (run / 'run.log').read_text()
                    assert result.returncode == 0, (name, result.returncode)
                    assert text.count('LSU_ORACLE_PASS ') == 3, name
                    final = re.findall(r'LSU_FINAL_PASS kernels=3 threads=1536 output_hash=(\d+)', text)
                    assert final == [str(expected_hash())], (name, final)
                    cycles = re.findall(r'^gpu_sim_cycle = (\d+)$', text, re.M)
                    assert len(cycles) == 3 and all(int(c) > 0 for c in cycles), (name, cycles)
                    events = [x for x in text.splitlines() if ' ORDINARY_LSU_ORDER ' in x]
                    assert bool(events) == bool(trace), name
                    counts = collections.Counter(re.search(r'phase=(\w+)', x)[1] for x in events)
                    if trace: assert all(counts[p] for p in ('cache', 'fifo', 'ack', 'writeback_l1')), counts
                    event_inventory = check_events(events) if trace else None
                    # No traverse occurred, so the RT final-inventory reporter
                    # was never registered. Do not invent three RT inventories.
                    # Ordinary kernels must finish all CTAs and store ACKs for
                    # the real DeviceSynchronize and host result copies to run.
                    issued_ctas = re.findall(r'^gpu_tot_issued_cta = (\d+)$', text, re.M)
                    assert issued_ctas == ['8', '16', '24'], (name, issued_ctas)
                    assert re.findall(r'^ctas_completed (\d+),', text, re.M) == issued_ctas, name
                    assert not re.search(r' (?:NODE_SCHEDULE|LEAF_COMPUTE_FIRE|COMPLEX_COMPUTE|B_CAPTURE) ', text), name
                    key = (profile, ideal)
                    if key in observed:
                        previous_cycles, previous_events = observed[key]
                        assert cycles == previous_cycles, (name, 'gate/trace changed cycles')
                        if trace: assert events == previous_events, (name, 'gate changed actual request order')
                    else: observed[key] = (cycles, events)
                    record = {'name': name, 'exit': result.returncode, 'cycles': list(map(int, cycles)),
                        'output_hash': int(final[0]), 'event_count': len(events), 'event_phases': dict(counts),
                        'events_sha256': hashlib.sha256('\n'.join(events).encode()).hexdigest(),
                        'log_sha256': sha(run / 'run.log'), 'command_sha256': sha(run / 'command.json'),
                        'completed_synchronized_kernels': 3, 'issued_ctas': [8, 16, 24],
                        'actual_event_inventory': event_inventory,
                        'rt_final_inventory': 'not_registered_no_RT_operation'}
                    manifest['runs'].append(record); save()
                    print('PASS ' + name, flush=True)
        # Prove a completed timing run with incorrect functional expectations
        # is rejected. A zero exit or early process shutdown cannot pass.
        neg = root / 'negative'; neg.mkdir()
        source = root / 'sram-ideal1-common1-trace1'
        for p in source.iterdir():
            if p.suffix in ('.config', '.icnt'): shutil.copyfile(p, neg / p.name)
        env = {**base_env, **configs['sram'], 'VULKAN_SIM_RTCORE_BACKEND_V1_LSU_RESPONSES': '1'}
        command = ['taskset', '-c', '0-15', str(binary), 'x']
        with (neg / 'run.log').open('w') as f:
            result = subprocess.run(command, cwd=neg, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=120)
        assert result.returncode == 3 and 'LSU_ORACLE_FAIL' in (neg / 'run.log').read_text()
        manifest['negative'] = {'command': command, 'exit': result.returncode, 'log_sha256': sha(neg / 'run.log')}
        assert manifest['library_sha256'] == sha(lib)
        assert all(sha(p) == manifest['source_hashes'][str(p)] for p in sources)
        manifest['status'] = 'passed_actual_ordinary_LSU_only'; save()
        print('PASS negative functional oracle and exact gate/observation parity', flush=True)
    except Exception as e:
        manifest['status'] = 'failed'; manifest['error'] = repr(e); save(); raise


if __name__ == '__main__':
    main()
