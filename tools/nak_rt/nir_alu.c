// Scalar operations in the RT ABI feed the production NVK NIR instruction
// selector. The surrounding RT function owns SSA values and register allocation.
#include "nak_private.h"
#include "vsim_rt_target.h"
#include "nir/nir_builder.h"

const struct nak_compiler *vsim_rt_alu_nir(nir_op, bool, bool, nir_shader **, nir_alu_instr **);
void vsim_rt_alu_free(nir_shader *);

const struct nak_compiler *
vsim_rt_alu_nir(nir_op op, bool flush, bool round_zero, nir_shader **shader,
                nir_alu_instr **alu)
{
   static const struct nak_compiler target = { .sm = VSIM_RT_SM, .warps_per_sm = 48 };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                 &target.nir_options, NULL);
   b.shader->info.float_controls_execution_mode =
      (flush ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 : FLOAT_CONTROLS_DENORM_PRESERVE_FP32) |
      (round_zero ? FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 : FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP32);
   nir_def *src[NIR_MAX_VEC_COMPONENTS] = { NULL };
   for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++)
      src[i] = nir_undef(&b, 1, 32);
   nir_def *value = nir_build_alu_src_arr(&b, op, src);
   // A live-out has an unrestricted use. Without it NVK may legally saturate
   // an ALU value whose entire (empty) use list consists of fsat operations.
   nir_store_scratch(&b, value, nir_imm_int(&b, 0), .align_mul = 4);
   nir_index_ssa_defs(b.impl);
   *shader = b.shader;
   *alu = nir_instr_as_alu(value->parent_instr);
   return &target;
}

void
vsim_rt_alu_free(nir_shader *shader)
{
   ralloc_free(shader);
}
