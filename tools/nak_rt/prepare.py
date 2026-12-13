"""Configure an unpacked, private Mesa 25.2.8 source tree for the Simulator target."""
import argparse
from pathlib import Path
import shutil


def copy_changed(src, dst):
    if not dst.exists() or src.read_bytes() != dst.read_bytes():
        shutil.copyfile(src, dst)


def prepare(src):
    if (src / 'VERSION').read_text().strip() != '25.2.8':
        raise ValueError('expected Mesa 25.2.8')
    here = Path(__file__).resolve().parent
    def change(file, old, new):
        path = src / file
        text = path.read_text()
        if new in text:
            return
        if text.count(old) != 1:
            raise ValueError(f'unsupported Mesa source at {path}: {old}')
        path.write_text(text.replace(old, new))
    def append(file, extra):
        p = src / file
        if extra.strip() not in p.read_text():
            with p.open('a') as f:
                f.write('\n' + extra + '\n')
    append('meson.options', "option('vsim-nak', type: 'boolean', value: false)")
    append('meson.options', """option('vsim-icd', type: 'boolean', value: false)
option('vsim-library', type: 'string', value: '')
option('vsim-embree', type: 'string', value: '')""")
    change('meson.build', 'with_any_nouveau = with_gallium_nouveau or with_nouveau_vk',
           "with_vsim_nak = get_option('vsim-nak')\nwith_any_nouveau = with_gallium_nouveau or with_nouveau_vk or with_vsim_nak")
    change('meson.build','if with_gallium_rusticl or with_nouveau_vk or with_tools',
           'if with_gallium_rusticl or with_nouveau_vk or with_vsim_nak or with_tools')
    change('src/nouveau/meson.build', "if with_nouveau_vk\n  subdir('rust')",
           "if with_nouveau_vk or with_vsim_nak\n  subdir('rust')")
    for file in ('src/compiler/meson.build','src/nouveau/headers/meson.build'):
        change(file,'if with_nouveau_vk','if with_nouveau_vk or with_vsim_nak')
    nir = Path('src/compiler/nir')
    # Report has a result. Split a void call followed by a result read so the
    # generic liveness pass never saves the pre-call value of its own result.
    intrinsics = src / nir / 'nir_intrinsics.py'
    marker = '# Simulator target intrinsics for Mesa 25.2.8.'
    upstream = intrinsics.read_text().partition(marker)[0]
    updated = upstream.rstrip() + '\n\n' + (here/'nir_rt_intrinsics.py').read_text()
    if updated != intrinsics.read_text():
        intrinsics.write_text(updated)
    change(nir/'nir_lower_shader_calls.c',
           'return intrin->intrinsic == nir_intrinsic_trace_ray ||',
           'return intrin->intrinsic == nir_intrinsic_vsim_report ||\n'
           '          intrin->intrinsic == nir_intrinsic_trace_ray ||')
    change(nir/'nir_lower_shader_calls.c',
           '         case nir_intrinsic_report_ray_intersection:',
           '         case nir_intrinsic_vsim_report:\n'
           '            nir_vsim_rt_report(b, call->src[0].ssa, call->src[1].ssa,\n'
           '                               .call_idx = call_idx, .stack_size = offset);\n'
           '            break;\n\n         case nir_intrinsic_report_ray_intersection:')
    change(nir/'nir_lower_shader_calls.c', '            case nir_intrinsic_rt_trace_ray:',
           '            case nir_intrinsic_vsim_rt_report:\n            case nir_intrinsic_rt_trace_ray:')
    change(nir/'nir_divergence_analysis.c', '   case nir_intrinsic_report_ray_intersection:',
           ''.join('   case nir_intrinsic_vsim_' + name + ':\n' for name in
                   ('payload_base', 'incoming_payload', 'hit_attr_base', 'report_result',
                    'resource', 'texture_lod', 'image_load', 'primitive_id')) +
           '   case nir_intrinsic_report_ray_intersection:')
    change(nir/'nir_divergence_analysis.c', '   case nir_intrinsic_vsim_payload_base:',
           '   case nir_intrinsic_vsim_abi_input:\n   case nir_intrinsic_vsim_abi_traverse:\n   case nir_intrinsic_vsim_payload_base:')
    change(nir/'nir_divergence_analysis.c', '   case nir_intrinsic_vsim_abi_input:',
           '   case nir_intrinsic_vsim_abi_callable_base:\n   case nir_intrinsic_vsim_abi_callable_load:\n   case nir_intrinsic_vsim_abi_input:')
    p = Path('src/nouveau/compiler')
    for file, dest in [('sim_op.rs', 'nak/vsim_op.rs'), ('compiler.rs','nak/vsim.rs'),
                       ('native_object.rs','nak/vsim_native_object.rs'), ('call_frames.rs','nak/vsim_call_frames.rs'),
                       ('entry.c','vsim_entry.c'), ('nir_alu.c','vsim_nir_alu.c'),
                       ('nir_alu.rs','nak/vsim_nir_alu.rs'), ('nir_rt.rs','nak/vsim_nir_rt.rs'), ('nvk_export.rs','nak/vsim_export.rs')]:
        copy_changed(here / file, src / p / dest)
    change(p/'nak/ir.rs', '"imad64 {} {} {}",\n            self.srcs[0]',
           '"imad64{} {} {} {}",\n            if self.signed { ".s32" } else { "" }, self.srcs[0]')
    change(p/'meson.build', "  'nak_nir.c',", "  'nak_nir.c',\n  'vsim_nir_alu.c',")
    append(p/'nak/from_nir.rs', 'include!("vsim_nir_alu.rs");')
    append(p/'nak/from_nir.rs', 'include!("vsim_nir_rt.rs");')
    change(p/'nak/from_nir.rs', '            nir_intrinsic_al2p_nv => {',
           '            op if vsim_is_rt_intrinsic(op) => self.vsim_rt_intrinsic(b, intrin),\n'
           '            nir_intrinsic_al2p_nv => {')
    append(p/'nak/lib.rs', 'mod vsim;')
    append(p/'nak/lib.rs', 'mod vsim_export;')
    append(p/'nak/lib.rs', 'mod vsim_native_object;')
    # Object templates retain every modifier, memory access, predicate and
    # rounding mode in the actual operation selected for this SPIR-V.
    import re
    op_file = src / p / 'nak/ir.rs'
    ops = re.search(r'clone_ops!\(\s*op;\s*(.*?)\)', (here/'native_object.rs').read_text(), re.S)[1]
    ir_text = op_file.read_text()
    for op in re.findall(r'\w+', ops):
        pattern = r'#\[derive\(([^)]*)\)\]\n(?:///[^\n]*\n)*pub struct Op' + op + r'\b'
        def clone(m):
            return m[0] if 'Clone' in m[1] else m[0].replace('derive(', 'derive(Clone, ')
        ir_text, count = re.subn(pattern, clone, ir_text)
        if count == 0:
            decl = f'#[repr(C)]\npub struct Op{op} '+'{'
            if decl not in ir_text: raise ValueError(f'unsupported NAK object type {op}')
            ir_text = ir_text.replace(decl, decl.replace('pub struct', '#[derive(Clone)]\npub struct'))
    if op_file.read_text() != ir_text:
        op_file.write_text(ir_text)

    ir = p/'nak/ir.rs'
    change(ir, 'pub enum VoteOp {', '#[derive(Clone)]\npub enum VoteOp {')
    change(ir,'#[derive(DisplayOp, DstsAsSlice, SrcsAsSlice, FromVariants)]',
           'include!("vsim_op.rs");\n\n#[derive(DisplayOp, DstsAsSlice, SrcsAsSlice, FromVariants)]')
    change(ir,'    Annotate(OpAnnotate),','    Annotate(OpAnnotate),\n    SimEvent(OpSimEvent),')
    change(ir,'Op::Nop(_) | Op::Vote(_) => true,','Op::Nop(_) | Op::Vote(_) => true,\n            Op::SimEvent(_) => false,')
    # Upgrade the earlier RT-only build, which kept all loads and ballots live.
    previous = '| Op::Annotate(_) | Op::SimEvent(_) | Op::Ld(_) | Op::Vote(_) => false,'
    if previous in (src / ir).read_text():
        (src / ir).write_text((src / ir).read_text().replace(previous, '| Op::Annotate(_) => false,'))
    change(ir,'| Op::Annotate(_) => false,','| Op::Annotate(_) | Op::SimEvent(_) => false,')
    # An RT source load or ballot can have a deferred CUDA-Sim effect even
    # when its SSA value is dead. Native Vulkan shaders retain normal DCE.
    change(ir, 'pub struct Instr {',
           'pub struct Instr {\n    pub vsim_effect: bool,\n    pub vsim_site: Option<usize>,')
    change(ir, '            op: op.into(),',
           '            vsim_effect: false,\n            vsim_site: None,\n            op: op.into(),')
    change(p/'nak/sm30_instr_latencies.rs', 'let mut filling_instr = Instr {',
           'let mut filling_instr = Instr {\n        vsim_effect: false,\n        vsim_site: None,')
    change(ir, 'pub fn can_eliminate(&self) -> bool {',
           'pub fn can_eliminate(&self) -> bool {\n        if self.vsim_effect { return false; }')
    change(p/'nak/opt_instr_sched_common.rs', 'Op::Ldc(_) => 4,',
           'Op::Ldc(_) => 4,\n        Op::SimEvent(_) => 1,')
    change(p/'nak/sm75_instr_latencies.rs', '            Op::Vote(_) => VoteU,',
           '            Op::Vote(_) => VoteU,\n            Op::SimEvent(_) => vdecoupled,')
    # Factor the production compiler passes rather than maintaining a second
    # list. RT labels are addressable from the external continuation runtime.
    api = src / p / 'nak/api.rs'
    source = api.read_text()
    if 'pub(crate) fn vsim_run_passes' not in source:
        start = source.index('    pass!(s, opt_bar_prop);')
        end = source.index('    s.gather_info();', start)
        passes = source[start:end]
        passes = passes.replace('    pass!(s, assign_regs);',
            '    let export = if rt { None } else { super::vsim_export::begin(s) };\n    pass!(s, assign_regs);')
        passes = passes.replace('if nak.sm >= 70 {', 'if !rt && s.sm.sm() >= 70 {').replace(
            '} else {\n        pass!(s, opt_crs);', '} else if s.sm.sm() < 70 {\n        pass!(s, opt_crs);')
        source = source[:start] + '    let export = vsim_run_passes(&mut s, false);\n\n' + source[end:]
        at = source.index('fn nak_compile_shader_internal(')
        signature = 'pub(crate) fn vsim_run_passes(s: &mut crate::ir::Shader, rt: bool) -> Option<std::path::PathBuf>'
        source = source[:at] + signature + ' {\n' + passes + '    export\n}\n\n' + source[at:]
        encoded = '    let code = sm.encode_shader(&s);'
        source = source.replace(encoded, encoded + '\n    if let Some(dir) = export {\n'
                                '        super::vsim_export::finish(&s, &dir, &code);\n    }')
        api.write_text(source)

    change(p/'nak/opt_instr_sched_common.rs','| Op::RegOut(_) => SideEffect::Barrier,','| Op::RegOut(_) | Op::SimEvent(_) => SideEffect::Barrier,')
    change(p/'nak/legalize.rs','        Op::Annotate(_) => {','        Op::Annotate(_) | Op::SimEvent(_) => {')
    # These operations are decoupled in the SM model. Their actual completion is
    # delivered by the owning unit, never by this issue category's nominal delay.
    change(p/'nak/sm75_instr_latencies.rs','Op::Nop(_) => CoupledDisp,',
           'Op::Nop(_) => CoupledDisp,\n            Op::SimEvent(_) => Decoupled,')
    sig = 'pub(crate) fn vsim_run_passes(s: &mut crate::ir::Shader, rt: bool) -> Option<std::path::PathBuf> {'
    ext = sig + '\n    vsim_run_link_passes(s, rt, None)\n}\n\n' + sig.replace('vsim_run_passes','vsim_run_link_passes').replace('rt: bool)', 'rt: bool, objects: Option<&mut crate::vsim_native_object::LinkObjects>)')
    change(p/'nak/api.rs',sig,ext)
    change(p/'nak/api.rs', '    pass!(s, opt_out);\n    pass!(s, legalize);',
           '    pass!(s, opt_out);\n    if let Some(objects) = objects { objects.materialize(s); }\n    pass!(s, legalize);')
    vulkan = src / 'src/nouveau/vulkan'
    driver = here.parent / 'nvk_sim'
    # The Mesa tree owns the complete compile/link graph, including generated
    # NVK headers. The standard Nouveau ICD never links the simulator.
    for path in driver.rglob('*'):
        if path.name != 'meson.build' and path.suffix not in ('.c', '.cpp', '.h', '.in'):
            continue
        dest = vulkan / 'vsim' / path.relative_to(driver)
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy_changed(path, dest)
    for header in ('vsim_driver.h', 'rtcore_bvh_parent32.h'):
        path = here.parents[1] / 'src/cuda-sim' / header
        dest = vulkan / 'vsim/include' / header
        copy_changed(path, dest)
    append('src/nouveau/vulkan/meson.build', "subdir('vsim')")
    for file in ('nvk_rt.c', 'nir_rt.c', 'nir_rt.h', 'nir_rt_abi.h', 'nir_rt_abi.c', 'abi_slots.def'):
        copy_changed(here / file, vulkan / ('vsim_' + file))
    project = vulkan/'meson.build'
    old_target = "['vsim_nvk_rt.c', 'vsim_nir_rt.c', nvk_entrypoints[0]]"
    new_target = "['vsim_nvk_rt.c', 'vsim_nir_rt.c', 'vsim_nir_rt_abi.c', nvk_entrypoints[0]]"
    if old_target in project.read_text():
        change('src/nouveau/vulkan/meson.build', old_target, new_target)
    append('src/nouveau/vulkan/meson.build', """if with_vsim_nak
  vsim_headers = []
  foreach dep : nvk_deps
    vsim_headers += dep.partial_dependency(compile_args : true, includes : true)
  endforeach
  executable('nvk-vsim-rt', ['vsim_nvk_rt.c', 'vsim_nir_rt.c', 'vsim_nir_rt_abi.c', nvk_entrypoints[0]],
    include_directories : [inc_gallium, inc_gallium_aux, inc_include, inc_src],
    dependencies : vsim_headers, link_whole : [libnvk], install : false)
endif""")
    append(p/'meson.build', """if with_vsim_nak
  executable('nak-vsim-compile', 'vsim_entry.c',
    dependencies : [idep_nak, idep_nir, idep_mesautil, dep_libdrm, idep_nouveau_ws],
    install : false)
endif""")
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mesa_source', type=Path)
    prepare(p.parse_args().mesa_source.resolve())
