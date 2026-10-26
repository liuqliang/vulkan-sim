"""Resource-only RT def/use witness; NEVER execute the emitted PTX.

Volatile memory prevents dead-input and constant-output elimination. This is
not a calibrated allocation model: memory instructions and predicate adapters
can affect scheduling and allocation, and other custom ops remain unaudited.
"""

# Contracts from instructions.cc. Retired/unknown operations fail closed.
OUTPUT_FIRST = {'rt_traverse', 'rt_report_active', 'rt_report_terminate', 'rt_alloc_mem',
                'report_ray_intersection'}
INPUT_ONLY = {'rt_publish_trace_context', 'rt_release',
              'ignore_ray_intersection', 'terminate_ray', 'rt_terminate_ray'}
SM_CONTRACTS = {
    'load_ray_launch_id': ((), (0, 1, 2)),
    'load_ray_launch_size': ((), (0, 1, 2)),
    'load_vulkan_descriptor': ((1, 2), (0,)),
    'image_deref_store': ((0, 1, 2, 3, 4, 6, 7, 8, 9), ()),
    'copysignf': ((0, 1), (0,)),
    'image_deref_load': ((0, 5, 6), (1, 2, 3, 4)),
}
AUDIT_OPS = OUTPUT_FIRST | INPUT_ONLY | set(SM_CONTRACTS)
# Only the estimator checks/rejects raytracing_extended's implicit named input.
# Keep general diagnostic callers from treating txl as unconditionally mapped.
ESTIMATE_CONTRACTS = {'txl': ((0, 1, 6, 7, 8), (2, 3, 4, 5)),
                      'end_trace_ray': ((), ())}
ESTIMATE_OPS = AUDIT_OPS | set(ESTIMATE_CONTRACTS)
SCALARS = {'.b16', '.b32', '.b64', '.u16', '.u32', '.u64',
           '.s16', '.s32', '.s64', '.f32', '.f64', '.pred'}


def emit_dependency_witness(operation, operands, symbols, estimate=False):
    if operation not in (ESTIMATE_OPS if estimate else AUDIT_OPS):
        raise ValueError('unreviewed RT resource contract: ' + operation)
    if operation in OUTPUT_FIRST and not operands:
        raise ValueError('missing RT output: ' + operation)
    code = ['// resource-only witness; not executable RT semantics', '{',
            '.reg .b32 %__rt_resource_predicate;']
    contracts = dict(SM_CONTRACTS, **(ESTIMATE_CONTRACTS if estimate else {}))
    if operation in contracts:
        reads, writes = contracts[operation]
        if max(reads + writes, default=-1) >= len(operands):
            raise ValueError('missing custom-operation operand: ' + operation)
        if ((operation in ('image_deref_load','image_deref_store') and len(operands) in (18,21)) or
            (operation=='txl' and len(operands)==14)):
            reads=tuple(reads)+tuple(range(len(operands)-5,len(operands)))
        inputs = [operands[i] for i in reads]
        outputs = [operands[i] for i in writes]
    else:
        inputs = operands[1:] if operation in OUTPUT_FIRST else operands
        outputs = operands[:1] if operation in OUTPUT_FIRST else []
    if not inputs and not outputs:
        code += ['st.volatile.global.b32 [__rt_resource_io], 0;']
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
    for operand in outputs:
        kind = symbols.get(operand)
        if kind not in SCALARS:
            raise ValueError('unmapped RT output type: ' + operand)
        if kind == '.pred':
            code += ['ld.volatile.global.b32 %__rt_resource_predicate, [__rt_resource_io];',
                     'setp.ne.b32 ' + operand + ', %__rt_resource_predicate, 0;']
        else:
            code += ['ld.volatile.global' + kind + ' ' + operand + ', [__rt_resource_io];']
    return '\n'.join(code + ['}']) + '\n'
