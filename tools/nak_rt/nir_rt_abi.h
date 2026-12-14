#ifndef VSIM_NIR_RT_ABI_H
#define VSIM_NIR_RT_ABI_H
#include "vsim_nir_rt.h"
#include <stdio.h>
typedef struct {
  uint32_t stage[20], id[20], count, attr_bytes;
  bool record_index;
} abi_pipeline;
void vsim_nir_shader_abi(nir_shader *nir, const abi_pipeline *pipeline);
bool vsim_nir_lower_abi_part(nir_shader *nir, const abi_pipeline *pipeline,
                             const vsim_rt_interface *iface);
nir_shader *vsim_nir_null_shader(const nir_shader_compiler_options *options,
                                 bool procedural);
unsigned vsim_nir_outgoing_bytes(nir_shader *nir);
bool vsim_nir_write_parameters(FILE *file, unsigned outgoing_bytes, bool record_index);
#endif
