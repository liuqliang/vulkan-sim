# Simulator target intrinsics for Mesa 25.2.8. The shader body uses ordinary
# NIR. These operations identify interfaces to the existing instructionized ABI.
intrinsic("vsim_payload_base", dest_comp=1, bit_sizes=[64], indices=[BASE, RANGE], flags=[CAN_ELIMINATE])
intrinsic("vsim_incoming_payload", dest_comp=1, bit_sizes=[64], flags=[CAN_ELIMINATE])
intrinsic("vsim_hit_attr_base", dest_comp=1, bit_sizes=[64], flags=[CAN_ELIMINATE])
intrinsic("vsim_report", src_comp=[1, 1])
intrinsic("vsim_rt_report", src_comp=[1, 1], indices=[CALL_IDX, STACK_SIZE])
intrinsic("vsim_report_result", dest_comp=1, bit_sizes=[32], flags=[CAN_ELIMINATE])
intrinsic("vsim_resource", src_comp=[1], dest_comp=1, bit_sizes=[64],
          indices=[DESC_SET, BINDING, DESC_TYPE], flags=[CAN_ELIMINATE])
intrinsic("vsim_image_store", src_comp=[1, 4, 1, 4, 1],
          indices=[DESC_SET, BINDING, FORMAT, ACCESS, SRC_TYPE])
intrinsic("vsim_texture_lod", src_comp=[1, 2, 1], dest_comp=4, bit_sizes=[32],
          indices=[DESC_SET, BINDING], flags=[CAN_ELIMINATE])
intrinsic("vsim_image_load", src_comp=[1, 4, 1, 1], dest_comp=4, bit_sizes=[32],
          indices=[DESC_SET, BINDING, FORMAT, ACCESS, DEST_TYPE], flags=[CAN_ELIMINATE])
intrinsic("vsim_rt_trace", src_comp=[-1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1], indices=[CALL_IDX, STACK_SIZE])
intrinsic("vsim_rt_callable", src_comp=[1, 1], indices=[CALL_IDX, STACK_SIZE])
intrinsic("vsim_primitive_id", dest_comp=1, bit_sizes=[32], flags=[CAN_ELIMINATE])
# Leaf interfaces between lowered RT NIR and the resident SM program. Input
# slots are invocation arguments, link-time layout constants or SM builtins.
intrinsic("vsim_abi_input", dest_comp=1, bit_sizes=[32, 64], indices=[BASE])
intrinsic("vsim_abi_state", src_comp=[1], indices=[BASE])
intrinsic("vsim_abi_publish", src_comp=[1, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1])
intrinsic("vsim_abi_traverse", src_comp=[1, 1], dest_comp=1, bit_sizes=[32], indices=[CALL_IDX])
intrinsic("vsim_abi_selection", src_comp=[1, 1, 1, 1, 1, 1], indices=[CALL_IDX])
intrinsic("vsim_abi_release", src_comp=[1])
intrinsic("vsim_abi_call", src_comp=[1, 1, 1, 1, 1, 1], indices=[BASE, RANGE])
intrinsic("vsim_abi_fence", indices=[BASE])
intrinsic("vsim_abi_frame", indices=[CALL_IDX, STACK_SIZE, BASE])
intrinsic("vsim_abi_resume", indices=[CALL_IDX])
intrinsic("vsim_abi_trap", src_comp=[1])
# CallableData uses an address in the allocating invocation's Local frame.
intrinsic("vsim_abi_callable_base", dest_comp=1, bit_sizes=[64], indices=[BASE, RANGE], flags=[CAN_ELIMINATE])
intrinsic("vsim_abi_callable_load", src_comp=[1], dest_comp=1, bit_sizes=[32], indices=[BASE], flags=[CAN_ELIMINATE])
intrinsic("vsim_abi_callable_store", src_comp=[1, 1], indices=[BASE])
