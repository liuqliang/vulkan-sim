"""Resource-only RT def/use witness; NEVER execute the emitted PTX.

Volatile memory prevents dead-input and constant-output elimination. This is
not a calibrated allocation model: memory instructions and predicate adapters
can affect scheduling and allocation, and other custom ops remain unaudited.
"""

# Contracts from instructions.cc. Retired/unknown operations fail closed.
OUTPUT_FIRST = {'rt_traverse', 'rt_report_active', 'rt_report_terminate', 'rt_alloc_mem'}
INPUT_ONLY = {'rt_publish_trace_context', 'rt_release'}
AUDIT_OPS = OUTPUT_FIRST | INPUT_ONLY
SCALARS = {'.b16', '.b32', '.b64', '.u16', '.u32', '.u64',
           '.s16', '.s32', '.s64', '.f32', '.f64', '.pred'}


def emit_dependency_witness(operation, operands, symbols):
    if operation not in OUTPUT_FIRST | INPUT_ONLY:
        raise ValueError('unreviewed RT resource contract: ' + operation)
    if operation in OUTPUT_FIRST and not operands:
        raise ValueError('missing RT output: ' + operation)
    code = ['// resource-only witness; not executable RT semantics', '{',
            '.reg .b32 %__rt_resource_predicate;']
    inputs = operands[1:] if operation in OUTPUT_FIRST else operands
    # Preserve input consumption before assigning the output (including alias).
    for operand in inputs:
        if not operand.startswith('%'):
            continue
        kind = symbols.get(operand)
        if kind not in SCALARS:
            raise ValueError('unmapped RT input type: ' + operand)
        if kind == '.pred':
            code += ['selp.b32 %__rt_resource_predicate, 1, 0, ' + operand + ';',
                     'st.volatile.global.b32 [__rt_resource_io], %__rt_resource_predicate;']
        else:
            code += ['st.volatile.global' + kind + ' [__rt_resource_io], ' + operand + ';']
    if operation in OUTPUT_FIRST:
        operand = operands[0]
        kind = symbols.get(operand)
        if kind not in SCALARS:
            raise ValueError('unmapped RT output type: ' + operand)
        if kind == '.pred':
            code += ['ld.volatile.global.b32 %__rt_resource_predicate, [__rt_resource_io];',
                     'setp.ne.b32 ' + operand + ', %__rt_resource_predicate, 0;']
        else:
            code += ['ld.volatile.global' + kind + ' ' + operand + ', [__rt_resource_io];']
    return '\n'.join(code + ['}']) + '\n'
