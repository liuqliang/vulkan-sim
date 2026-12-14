// Included by nak::from_nir. Dataflow/control instructions go through the
// ordinary whole-shader selector. Only the Simulator ABI has target ops.
fn vsim_is_rt_intrinsic(op: nir_intrinsic_op) -> bool {
    matches!(
        op,
        nir_intrinsic_vsim_incoming_payload
            | nir_intrinsic_vsim_abi_input
            | nir_intrinsic_vsim_abi_callable_base
            | nir_intrinsic_vsim_abi_callable_load
            | nir_intrinsic_vsim_abi_callable_store
            | nir_intrinsic_vsim_abi_selection
            | nir_intrinsic_vsim_abi_state
            | nir_intrinsic_vsim_abi_publish
            | nir_intrinsic_vsim_abi_traverse
            | nir_intrinsic_vsim_abi_release
            | nir_intrinsic_vsim_abi_call
            | nir_intrinsic_vsim_abi_fence
            | nir_intrinsic_vsim_abi_frame
            | nir_intrinsic_vsim_abi_resume
            | nir_intrinsic_vsim_abi_trap
            | nir_intrinsic_vsim_hit_attr_base
            | nir_intrinsic_vsim_payload_base
            | nir_intrinsic_vsim_image_store
            | nir_intrinsic_vsim_image_load
            | nir_intrinsic_vsim_texture_lod
            | nir_intrinsic_vsim_report_result
            | nir_intrinsic_vsim_rt_report
            | nir_intrinsic_vsim_resource
            | nir_intrinsic_vsim_rt_trace
            | nir_intrinsic_vsim_rt_callable
            | nir_intrinsic_rt_resume
            | nir_intrinsic_ignore_ray_intersection
            | nir_intrinsic_terminate_ray
            | nir_intrinsic_load_ray_world_origin
            | nir_intrinsic_load_ray_world_direction
            | nir_intrinsic_load_ray_t_min
            | nir_intrinsic_load_ray_t_max
            | nir_intrinsic_load_ray_instance_custom_index
            | nir_intrinsic_load_ray_launch_id
            | nir_intrinsic_load_ray_launch_size
            | nir_intrinsic_load_ray_geometry_index
            | nir_intrinsic_load_ray_flags
            | nir_intrinsic_load_ray_hit_kind
            | nir_intrinsic_load_ray_object_origin
            | nir_intrinsic_load_ray_object_direction
            | nir_intrinsic_load_ray_object_to_world
            | nir_intrinsic_load_ray_world_to_object
            | nir_intrinsic_vsim_primitive_id
    )
}

impl ShaderFromNir<'_> {
    fn vsim_rt_intrinsic(&mut self, b: &mut impl SSABuilder, intrin: &nir_intrinsic_instr) {
        let info = intrin.info();
        let mut name = unsafe { std::ffi::CStr::from_ptr(info.name) }
            .to_str()
            .unwrap()
            .to_owned();
        for index in &intrin.const_index[..usize::from(info.num_indices)] {
            name.push_str(&format!(".{index}"));
        }
        let mut inputs = Vec::new();
        for src in intrin.srcs_as_slice() {
            for reg in self.get_ssa(src.as_def()).iter().copied() {
                inputs.push(reg.into());
            }
        }
        let mut dst = Vec::new();
        if info.has_dest {
            let def = &intrin.def;
            let words = (usize::from(def.bit_size) * usize::from(def.num_components)).div_ceil(32);
            assert!(def.bit_size >= 32);
            dst.extend((0..words).map(|_| b.alloc_ssa(RegFile::GPR)));
        }
        b.push_op(OpSimEvent {
            kind: SimEventKind::RtAbi(name),
            inputs,
            outputs: dst.iter().map(|r| (*r).into()).collect(),
        });
        if info.has_dest {
            self.set_ssa(&intrin.def, dst);
        }
    }
}
