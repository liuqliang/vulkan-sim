"""Compile and check every original SPIR-V pipeline stage with the offline NVK RT target."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess


def compile_pipeline(compiler, shim, pipeline, modules, directory):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools/nak_rt'))
    from rt_ptx import export_stage
    directory.mkdir(parents=True)
    source = {hashlib.sha256(f.read_bytes()).hexdigest(): f for f in modules.glob('*.spv')}
    env = dict(os.environ, LD_PRELOAD=str(shim.resolve(strict=True)), NOUVEAU_CHIPSET='1b6',
               MESA_SHADER_CACHE_DISABLE='true')
    for key in ('NAK_DEBUG', 'NVK_DEBUG', 'VSIM_NVK_EXPORT'):
        env.pop(key, None)
    stages = []
    for stage in pipeline['stages']:
        index = int(stage['index'])
        output = directory / f'stage-{index:02}'
        spv = source[stage['sha256']]
        if int(stage['flags']) or stage.get('specialization'):
            raise ValueError('unsupported pipeline stage configuration')
        with output.with_suffix('.log').open('x') as log:
            proc = subprocess.run([compiler, stage['stage'], stage['entry'], spv, output],
                                  stdout=log, stderr=subprocess.STDOUT, env=env)
        record = dict(index=index, stage=stage['stage'], sha256=stage['sha256'],
                      source=spv.name, entry=stage['entry'], exit_code=proc.returncode)
        if not proc.returncode:
            meta = dict(row.split() for row in (output / 'stage').read_text().splitlines())
            if int(meta['stage']) != int(stage['stage']) or meta['sm'] != '120':
                raise ValueError('stage or target changed')
            export_stage(output,index)
            parts = []
            for i in range(int(meta['parts'])):
                part = output / f'part-{i}'
                legal = (part / 'legal.nak').read_bytes()
                schedule = (part / 'scheduled.nak').read_bytes()
                sites = (part / 'sites').read_text().splitlines()
                ptx = (part/'shader.ptx').read_bytes()
                binding = json.loads((part/'bindings.json').read_text())
                if len(binding['sites']) != len(sites) or not ptx:
                    raise ValueError('incomplete native/functional bindings')
                if not legal or not schedule or not sites:
                    raise ValueError('incomplete compiler export')
                parts.append(dict(index=i, scheduled=len(sites),
                                  ptx_sha256=hashlib.sha256(ptx).hexdigest(),
                                  legal_sha256=hashlib.sha256(legal).hexdigest(),
                                  scheduled_sha256=hashlib.sha256(schedule).hexdigest()))
            record.update(parts=parts)
        stages.append(record)
    report = dict(pipeline=pipeline, stages=stages)
    (directory / 'compilation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'{directory.name}: {sum(s["exit_code"] == 0 for s in stages)}/{len(stages)} stages compiled')
    return all(s['exit_code'] == 0 for s in stages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compiler', 'shim', 'report', 'modules', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ok = compile_pipeline(args.compiler.resolve(), args.shim, json.loads(args.report.read_text())['pipeline'],
                          args.modules, args.output)
    raise SystemExit(0 if ok else 1)
