// Included in nak::from_nir to use the same source modifiers, float controls,
// instruction selection and SSA destination convention as Vulkan shaders.
pub(crate) fn vsim_select_alu(
    b: &mut impl SSABuilder, op: nir_op, src: &[Src], ftz: bool, rz: bool,
) -> Src {
    extern "C" {
        fn vsim_rt_alu_nir(op: nir_op, ftz: bool, rz: bool,
            shader: *mut *mut nir_shader, alu: *mut *mut nir_alu_instr) -> *const nak_compiler;
        fn vsim_rt_alu_free(shader: *mut nir_shader);
    }
    let (mut shader, mut alu) = (std::ptr::null_mut(), std::ptr::null_mut());
    unsafe {
        let nak = &*vsim_rt_alu_nir(op, ftz, rz, &mut shader, &mut alu);
        assert_eq!(nak.sm, b.sm(), "mismatched RT ALU selector target");
        let sm = crate::sm70::ShaderModel70::new(b.sm());
        let mut selector = ShaderFromNir::new(nak, &*shader, &sm);
        let alu = &*alu;
        assert_eq!(alu.srcs_as_slice().len(), src.len());
        for (i, value) in src.iter().enumerate() {
            selector.set_ssa(alu.get_src(i).src.as_def(), vec![b.copy(value.clone())]);
        }
        selector.parse_alu(b, alu);
        let result = selector.get_ssa(&alu.def)[0];
        drop(selector);
        vsim_rt_alu_free(shader);
        result.into()
    }
}
