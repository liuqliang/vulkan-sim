"""Configure an unpacked, private Mesa 25.2.8 source tree for the Simulator target."""
import argparse
from pathlib import Path
import shutil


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
    change('meson.build', 'with_any_nouveau = with_gallium_nouveau or with_nouveau_vk',
           "with_vsim_nak = get_option('vsim-nak')\nwith_any_nouveau = with_gallium_nouveau or with_nouveau_vk or with_vsim_nak")
    change('meson.build','if with_gallium_rusticl or with_nouveau_vk or with_tools',
           'if with_gallium_rusticl or with_nouveau_vk or with_vsim_nak or with_tools')
    change('src/nouveau/meson.build', "if with_nouveau_vk\n  subdir('rust')",
           "if with_nouveau_vk or with_vsim_nak\n  subdir('rust')")
    for file in ('src/compiler/meson.build','src/nouveau/headers/meson.build'):
        change(file,'if with_nouveau_vk','if with_nouveau_vk or with_vsim_nak')
    p = Path('src/nouveau/compiler')
    for file, dest in [('sim_op.rs', 'nak/vsim_op.rs'), ('compiler.rs','nak/vsim.rs'), ('entry.c','vsim_entry.c')]:
        shutil.copyfile(here / file, src / p / dest)
    append(p/'nak/lib.rs', 'mod vsim;')
    ir = p/'nak/ir.rs'
    change(ir,'#[derive(DisplayOp, DstsAsSlice, SrcsAsSlice, FromVariants)]',
           'include!("vsim_op.rs");\n\n#[derive(DisplayOp, DstsAsSlice, SrcsAsSlice, FromVariants)]')
    change(ir,'    Annotate(OpAnnotate),','    Annotate(OpAnnotate),\n    SimEvent(OpSimEvent),')
    change(ir,'Op::Nop(_) | Op::Vote(_) => true,','Op::Nop(_) | Op::Vote(_) => true,\n            Op::SimEvent(_) => false,')
    change(ir,'| Op::Annotate(_) => false,','| Op::Annotate(_) | Op::SimEvent(_) | Op::Ld(_) | Op::Vote(_) => false,')
    change(p/'nak/opt_instr_sched_common.rs','| Op::RegOut(_) => SideEffect::Barrier,','| Op::RegOut(_) | Op::SimEvent(_) => SideEffect::Barrier,')
    change(p/'nak/legalize.rs','        Op::Annotate(_) => {','        Op::Annotate(_) | Op::SimEvent(_) => {')
    # These operations are decoupled in the SM model. Their actual completion is
    # delivered by the owning unit, never by this issue category's nominal delay.
    change(p/'nak/sm75_instr_latencies.rs','Op::Nop(_) => CoupledDisp,',
           'Op::Nop(_) => CoupledDisp,\n            Op::SimEvent(_) => Decoupled,')
    append(p/'meson.build', """if with_vsim_nak
  executable('nak-vsim-compile', 'vsim_entry.c',
    dependencies : [idep_nak, idep_nir, idep_mesautil, dep_libdrm, idep_nouveau_ws],
    install : false)
endif""")
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mesa_source', type=Path)
    prepare(p.parse_args().mesa_source.resolve())
