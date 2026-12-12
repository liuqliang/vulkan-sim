"""Validate that all software ABI operations have been lowered."""
import re


def strip_ptx_comments(text):
    # Preserve diagnostic positions across both kinds of comments.
    return re.sub(r'/\*.*?\*/|//[^\n]*', lambda m: re.sub(r'[^\n]', ' ', m[0]),
                  text, flags=re.S)


RETIRED_SOFTWARE_OPS = frozenset("""
anyhit_exit call_anyhit_shader call_closest_hit_shader call_intersection_shader
call_miss_shader copysignf deref_array deref_cast deref_struct deref_var end_trace_ray
get_anyhit_index get_anyhit_shaderID get_anyhit_shader_data_address
get_closest_hit_shaderID get_element_32 get_hitgroup get_intersection_index
get_intersection_shaderID get_intersection_shader_data_address get_warp_hitgroup
hit_geometry ignore_ray_intersection intersection_exit load_deref load_primitive_id
load_ray_cull_mask load_ray_flags load_ray_geometry_index load_ray_hit_kind
load_ray_instance_custom_index load_ray_instance_id load_ray_launch_id
load_ray_launch_size load_ray_object_to_world load_ray_t_max load_ray_t_min
load_ray_world_direction load_ray_world_origin load_ray_world_to_object
load_vulkan_descriptor report_ray_intersection rt_alloc_mem rt_execute_callable
rt_publish_trace_context rt_report_active rt_report_terminate rt_terminate_ray
run_anyhit run_intersection set_element_32 shader_clock store_deref trace_ray
unwrap_32_4 vulkan_resource_index wrap_32_4
""".split())


def verify_final(shaders):
    instruction = re.compile(r'(?m)^\s*(?:@!?%\w+\s+)?([A-Za-z_]\w*)(?:\.\w+)*\s+[^;\n]*;')
    for shader in shaders:
        text = strip_ptx_comments(''.join(line.fullLine for line in shader.lines))
        for match in instruction.finditer(text):
            if match[1] in RETIRED_SOFTWARE_OPS:
                raise ValueError(f'software opcode escaped lowering: {match[1]} in {shader.filePath}')
