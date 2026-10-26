"""Join resource-only shader translations; never write Simulator PTXINFO.

Supports the compiler's one-line function declarations. Reject unsupported or
conflicting module structures instead of silently omitting reachable functions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

FUNCTION = re.compile(r'^\.(?:extern|visible)\s+\.func\s+(?:\([^)]*\)\s+)?(\w+)\s*\(')


def merge_modules(modules, sm=52):
    declarations, definitions, bodies = {}, set(), []
    for name, text in modules:
        body, depth = [], 0
        for line in text.splitlines():
            clean = line.split('//', 1)[0].strip()
            if not depth:
                if clean.startswith(('.version ', '.target ', '.address_size ')):
                    continue
                if clean == '.global .align 8 .b8 __rt_resource_io[8];':
                    continue
                match = FUNCTION.match(clean)
                if match:
                    symbol = match[1]
                    signature = clean.rstrip(';{ ').replace('.extern ', '.visible ', 1)
                    if symbol in declarations and declarations[symbol] != signature:
                        raise ValueError('conflicting function signature: ' + symbol)
                    declarations[symbol] = signature
                    if clean.endswith(';'):
                        continue
                    if not clean.endswith('{') or symbol in definitions:
                        raise ValueError('unsupported/duplicate definition: ' + symbol)
                    definitions.add(symbol)
                elif clean.startswith(('.global ', '.const ', '.shared ', '.extern ', '.visible ')):
                    raise ValueError('unreviewed module declaration: ' + clean)
            body.append(line)
            depth += clean.count('{') - clean.count('}')
            if depth < 0:
                raise ValueError('unbalanced module ' + name)
        if depth:
            raise ValueError('unbalanced module ' + name)
        bodies.append('\n'.join(body))
    missing = set(declarations) - definitions
    if missing:
        raise ValueError('unresolved functions: ' + ', '.join(sorted(missing)))
    return ('// Diagnostic only; never execute or load as runtime resource data.\n'
            '.version 6.2\n.target sm_'+str(sm)+'\n.address_size 32\n'
            '.global .align 8 .b8 __rt_resource_io[8];\n' +
            '\n'.join(declarations[k]+';' for k in sorted(declarations)) + '\n' +
            '\n'.join(bodies)), sorted(definitions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('shaders', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cuda', type=Path, default=Path('/usr/local/cuda-11.8'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = sorted(args.shaders.glob('*.ptx'))
    if not sources:
        raise ValueError('no shader sources')
    env = dict(os.environ, PATH=str(args.cuda/'bin')+':'+os.environ['PATH'])
    modules, records = [], []
    with tempfile.TemporaryDirectory(prefix='rt-pipeline-resource-') as tmp:
        for source in sources:
            path = Path(tmp)/source.name
            path.write_bytes(source.read_bytes())
            result = subprocess.run(['python3', str(Path(__file__).with_name('generate_rt_ptxinfo.py')),
                                     str(path), '--dependency-audit'], cwd=tmp, env=env,
                                    capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError(source.name+'\n'+result.stdout+result.stderr)
            modules.append((source.name, Path(str(path)+'.dependency-audit.ptx').read_text()))
            records.append(dict(name=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                separate_report=Path(str(path)+'.dependency-auditinfo').read_text(),
                                custom_ops=json.loads(Path(str(path)+'.dependency-ops.json').read_text())))
    merged, functions = merge_modules(modules)
    target = args.output/'pipeline-audit.ptx'
    target.write_text(merged)
    command = [str(args.cuda/'bin/ptxas'), '-arch=sm_52', '-m32', '-v',
               str(target.resolve()), '-o', str((args.output/'pipeline-audit.cubin').resolve())]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    report = dict(mode='diagnostic_only_not_runtime_calibration', modules=records,
                  unreviewed_operations=sorted({op['opcode'] for module in records for op in module['custom_ops'] if not op['reviewed']}),
                  ready_for_runtime_admission=False,
                  defined_functions=functions, merged_sha256=hashlib.sha256(merged.encode()).hexdigest(),
                  command=command, exit=result.returncode, stdout=result.stdout, stderr=result.stderr)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    if result.returncode:
        raise RuntimeError(result.stderr)
    sass = subprocess.check_output([str(args.cuda/'bin/cuobjdump'), '--dump-sass',
                                    str((args.output/'pipeline-audit.cubin').resolve())], text=True)
    (args.output/'pipeline-audit.sass').write_text(sass)
    report['sass_sha256'] = hashlib.sha256(sass.encode()).hexdigest()
    report['ordinary_call_instructions'] = len(re.findall(r'\b(?:CAL|JCAL)\b', sass))
    if not report['ordinary_call_instructions']:
        raise ValueError('no ordinary calls retained; inspect assembly')
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('PASS', len(sources), 'modules,', len(functions), 'resolved function definitions')


if __name__ == '__main__':
    main()
