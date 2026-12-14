#pragma once
// Stable shader IDs on the simulator side of the driver interface. Keep the
// old PTX variable tags for trace decoding without importing Mesa internals.
enum gl_shader_stage {
  MESA_SHADER_NONE = -1,
  MESA_SHADER_RAYGEN = 8,
  MESA_SHADER_ANY_HIT,
  MESA_SHADER_CLOSEST_HIT,
  MESA_SHADER_MISS,
  MESA_SHADER_INTERSECTION,
  MESA_SHADER_CALLABLE,
};
enum nir_variable_mode {
  nir_var_shader_call_data = 1 << 5,
  nir_var_ray_hit_attrib = 1 << 6,
  nir_var_function_temp = 1 << 13,
};
