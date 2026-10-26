"""Source-bound, whole-pipeline PTXAS register budget estimate.

Only register counts feed the default-off Simulator candidate. Witness memory,
PTXAS implicit spills, frame sizes and compiled SASS are never executed. This
is an idealized resource model, not physical register allocation conformance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from rt_ptxinfo_dependencies import ESTIMATE_OPS, emit_dependency_witness
from rt_ptxinfo_pipeline_audit import merge_modules

VERSION = 1
REG = r'%[\w.$]+'
ENTRY = re.compile(r'(?m)^\s*(?:\.visible\s+)?\.entry\s+(\w+)\s*\(')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def translate(text):
    """Preserve real custom-op def/use, including predication and aliasing.

    Ordinary PTX is left for PTXAS to validate. Unknown custom ops fail assembly;
    there is deliberately no guess based on an unknown opcode's operand order.
    """
    symbols, lines, operations = {}, [], []
    model_publication = '// rtcore_sm_publication_model=store_v1' in text.splitlines()
    for number, line in enumerate(text.splitlines(), 1):
        clean = line.split('//', 1)[0].strip()
        if clean.startswith('.rt_model_publish '):
            if not model_publication: raise ValueError('missing publication model contract')
            lines.append('// Simulator-only publication annotation')
            operations.append(dict(line=number, opcode='.rt_model_publish', role='M/V',
                                   excluded_from_hardware_budget=True))
            continue

        decl = re.fullmatch(r'\.reg\s+(\.[busf](?:8|16|32|64)|\.pred)\s+(.+);', clean)
        if decl:
            for item in decl[2].split(','):
                reg = re.fullmatch(r'\s*('+REG+r')(?:<(\d+)>)?\s*', item)
                if not reg:
                    raise ValueError('unsupported register declaration: '+clean)
                for name in ([reg[1]+str(i) for i in range(int(reg[2]))] if reg[2] else [reg[1]]):
                    symbols[name] = decl[1]
        inst = re.fullmatch(r'(?:(@!?'+REG+r')\s+)?([\w.]+)\s*([^;]*);', clean)
        if not inst or inst[2].split('.')[0] not in ESTIMATE_OPS:
            lines.append(line)
            continue
        pred, op = inst[1], inst[2].split('.')[0]
        operands = [word.strip() for word in inst[3].split(',')] if inst[3].strip() else []
        if op == 'rt_publish_trace_context' and model_publication:
            lines.append('// Simulator-only publication annotation')
            operations.append(dict(line=number, opcode=op, role='M/V',
                                   excluded_from_hardware_budget=True))
            continue
        witness = emit_dependency_witness(op, operands, symbols, estimate=True)
        if pred:
            # Predicate each generated instruction; keep declarations unpredicated.
            witness = '\n'.join((pred+' '+row if row.endswith(';') and
                                  not row.startswith('.') else row)
                                 for row in witness.splitlines())+'\n'
        lines.append(witness)
        operations.append(dict(line=number, opcode=op, predicate=pred, operands=operands))
    return '\n'.join(lines)+'\n', operations


def register_report(log):
    result = {}
    current = None
    for line in log.splitlines():
        match = re.search(r"Compiling entry function '([^']+)' for '(sm_\d+)'", line)
        if match:
            current = match[1]
        used = re.search(r'Used (\d+) registers', line)
        if used and current:
            if current in result:
                raise ValueError('duplicate register report: '+current)
            result[current] = int(used[1])
            current = None
    return result


def estimate(directory, sm, cache=True):
    if os.environ.get('VULKAN_SIM_LAUNCHER_WORKLOAD') == 'raytracing_extended':
        raise ValueError('unmapped implicit txl input in raytracing_extended')
    if not 10 <= sm <= 999:
        raise ValueError('invalid configured occupancy SM')
    paths = sorted(p for p in directory.glob('*.ptx')
                   if not p.name.endswith('.dependency-audit.ptx') and
                   p.name != 'pipeline-audit.ptx')
    if not paths:
        raise ValueError('empty shader pipeline')
    sources = [(p.name, p.read_bytes()) for p in paths]
    ptxas = shutil.which('ptxas')
    if not ptxas:
        raise ValueError('ptxas not found')
    version = subprocess.check_output([ptxas, '--version'], text=True)
    scripts = [Path(__file__), Path(__file__).with_name('rt_ptxinfo_dependencies.py'),
               Path(__file__).with_name('rt_ptxinfo_pipeline_audit.py')]
    identity = dict(version=VERSION, sm=sm, ptxas=str(Path(ptxas).resolve()),
                    ptxas_version=version,
                    ptxas_sha256=sha(Path(ptxas).read_bytes()),
                    sources={name: sha(data) for name, data in sources},
                    scripts={p.name: sha(p.read_bytes()) for p in scripts})
    key = sha(json.dumps(identity, sort_keys=True).encode())
    report_path = directory/'.rt-ptxas-resource-estimate.json'
    if cache and report_path.exists():
        report = json.loads(report_path.read_text())
        if report.get('identity') == identity and report.get('cache_key') == key:
            return report
    modules, custom_ops, entries = [], {}, []
    for name, data in sources:
        text = data.decode()
        entries += ENTRY.findall(text)
        transformed, custom_ops[name] = translate(text)
        modules.append((name, transformed))
    if not entries or len(entries) != len(set(entries)):
        raise ValueError('missing or duplicate pipeline entries')
    merged, functions = merge_modules(modules, sm)
    # CUDA 11.8 resource compiler: actual target may require newer PTX than the
    # emitter's minimum 6.2. No executable Simulator source is rewritten.
    merged = merged.replace('.version 6.2\n', '.version 7.8\n', 1)
    with tempfile.TemporaryDirectory(prefix='rt-ptxas-estimate-') as tmp:
        source, binary = Path(tmp)/'pipeline.ptx', Path(tmp)/'pipeline.cubin'
        source.write_text(merged)
        command = [ptxas, '--gpu-name=sm_'+str(sm), '-m32', '-v',
                   str(source), '-o', str(binary)]
        compiled = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if compiled.returncode:
            raise RuntimeError('whole-pipeline PTXAS estimate failed:\n'+compiled.stderr)
        registers = register_report(compiled.stderr)
        if set(registers) != set(entries) or any(n <= 0 for n in registers.values()):
            raise ValueError('incomplete whole-pipeline entry register report')
        report = dict(identity=identity, cache_key=key,
                      mode='ptxas_register_budget_idealized_mapping_v1',
                      registers=registers, defined_functions=functions,
                      custom_operations=custom_ops, merged_sha256=sha(merged.encode()),
                      command=command, ptxas_log=compiled.stderr,
                      cubin_sha256=sha(binary.read_bytes()),
                      implicit_spill_modeled=False, physical_mapping_modeled=False,
                      executable_ptx_changed=False)
    # Atomic cache replacement; reject stale sources or script/tool/target changes.
    with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as out:
        json.dump(report, out, indent=2)
        out.write('\n')
        temporary = out.name
    os.replace(temporary, report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shader', type=Path)
    parser.add_argument('--sm', type=int, required=True)
    parser.add_argument('--entry', required=True)
    args = parser.parse_args()
    text = args.shader.read_text()
    if args.entry not in ENTRY.findall(text):
        raise ValueError('entry not defined by requested shader')
    report = estimate(args.shader.resolve().parent, args.sm)
    regs = report['registers'][args.entry]
    # Only regs is consumed. Existing per-entry metadata supplies other fields.
    Path(str(args.shader)+'.register-budget').write_text(str(regs)+'\n')
    print('RT_PTXAS_RESOURCE_ESTIMATE entry='+args.entry+' sm='+str(args.sm)+
          ' registers='+str(regs)+' implicit_spills=unmodeled physical_mapping=idealized'+
          ' source_key='+report['cache_key'])


if __name__ == '__main__':
    main()
