use super::ir::*;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

// Each compiler invocation owns a fresh directory. IDs follow the instruction
// through register allocation and scheduling, independently of PC and SSA name.
pub fn begin(shader: &mut Shader<'_>) -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("VSIM_NVK_EXPORT")?);
    fs::create_dir(&dir).expect("create unique NVK export directory");
    fs::write(dir.join("sm"), format!("{}\n", shader.sm.sm())).expect("write shader model");
    let mut site = 0;
    for fun in &mut shader.functions {
        for block in &mut fun.blocks {
            for instr in &mut block.instrs {
                instr.vsim_site = Some(site);
                site += 1;
            }
        }
    }
    fs::write(dir.join("legal.nak"), format!("{shader}")).expect("write legalized NAK");
    Some(dir)
}

fn finish_ir(shader: &Shader<'_>, dir: &Path) {
    let mut sites = String::new();
    for fun in &shader.functions {
        for block in &fun.blocks {
            for instr in &block.instrs {
                match instr.vsim_site {
                    Some(site) => writeln!(sites, "{site}").unwrap(),
                    None => writeln!(sites, "-").unwrap(),
                }
            }
        }
    }
    fs::write(dir.join("scheduled.nak"), format!("{shader}")).expect("write scheduled NAK");
    fs::write(dir.join("sites"), sites).expect("write scheduled instruction origins");
}
pub fn finish(shader: &Shader<'_>, dir: &Path, code: &[u32]) {
    finish_ir(shader, dir);
    let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
    fs::write(dir.join("native.bin"), bytes).expect("write encoded NVK reference");
}

// The Simulator target has RT ABI operations with no NVIDIA encoding.
// Both exporters consume this invocation's SSA and allocated instruction stream.
#[no_mangle]
pub unsafe extern "C" fn nak_vsim_compile_rt_part(
    nir: *mut compiler::bindings::nir_shader,
    nak: *const nak_bindings::nak_compiler,
) -> bool {
    let compile = || {
        assert_eq!((*nak).sm, crate::vsim::RT_SM, "wrong NVK RT compiler target");
        let sm = crate::sm70::ShaderModel70::new((*nak).sm);
        nak_bindings::nak_postprocess_nir(nir, nak, 0, std::ptr::null());
        let mut shader = crate::from_nir::nak_shader_from_nir(&*nak, &*nir, &sm);
        let dir = crate::api::vsim_run_passes(&mut shader, false)
            .expect("missing Simulator RT compile destination");
        shader.gather_info();
        finish_ir(&shader, &dir);
        crate::vsim_native_object::retain(&shader)
    };
    std::panic::catch_unwind(compile).unwrap_or(false)
}
