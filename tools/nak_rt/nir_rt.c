/* Simulator target ABI lowering after NVK has preprocessed the original RT
 * entry point. Payload and hit attributes reside in the published Global
 * arenas. CallableData belongs to the allocating Local invocation frame. */
#include <vulkan/vulkan.h>
#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "util/hash_table.h"
#include "util/u_math.h"
#include "vsim_nir_rt.h"
#include "vsim_nir_rt_abi.h"
#include "vsim/include/vsim_driver.h"
#include "vsim/include/vsim_rt_target.h"

struct rt_io {
  struct hash_table *outgoing;
  unsigned plane_bytes;
  unsigned callable_objects;
};

struct rt_object {
  unsigned plane;
  unsigned size;
  bool callable;
};

static nir_intrinsic_instr *intrinsic_for(nir_def *value, nir_intrinsic_op op) {
  nir_instr *instr = value->parent_instr;
  if (instr->type != nir_instr_type_intrinsic) return NULL;
  nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
  return intrin->intrinsic == op ? intrin : NULL;
}

static bool unsupported_rt_nir(nir_instr *instr, const char *reason) {
  const char *stage = getenv("VSIM_NVK_SESSION_STAGE");
  fprintf(stderr, "NVK_SIM_UNSUPPORTED stage=%s phase=rt_nir reason=%s instruction=",
          stage ? stage : "standalone", reason);
  nir_print_instr(instr, stderr);
  fputc('\n', stderr);
  return false;
}

static nir_intrinsic_instr *resource_index(nir_def *def) {
  nir_intrinsic_instr *load =
      intrinsic_for(def, nir_intrinsic_load_vulkan_descriptor);
  if (!load) return NULL;
  nir_intrinsic_instr *idx =
      intrinsic_for(load->src[0].ssa, nir_intrinsic_vulkan_resource_index);
  if (!idx || nir_intrinsic_desc_set(idx) >= VSIM_SET_COUNT ||
      nir_intrinsic_binding(idx) >= VSIM_BINDINGS ||
      nir_intrinsic_desc_type(idx) != nir_intrinsic_desc_type(load))
    return NULL;
  return idx;
}

static nir_def *resource(nir_builder *b, nir_def *def) {
  nir_intrinsic_instr *idx = resource_index(def);
  if (!idx) return NULL;
  if (!nir_src_is_const(idx->src[0]) || nir_src_as_uint(idx->src[0]) != 0) {
    if (nir_intrinsic_desc_type(idx) != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
      return NULL;
    nir_def *addr = vsim_nir_descriptor_address(
        b, nir_intrinsic_desc_set(idx), nir_intrinsic_binding(idx), idx->src[0].ssa);
    return nir_load_global(b, addr, 8, 1, 64);
  }
  /* Keep the original scalar path for element zero and singletons. */
  return nir_vsim_resource(b, idx->src[0].ssa,
                           .desc_set = nir_intrinsic_desc_set(idx),
                           .binding = nir_intrinsic_binding(idx),
                           .desc_type = nir_intrinsic_desc_type(idx));
}

static bool collect_payloads(nir_shader *nir, struct rt_io *io) {
  nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
    nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      unsigned arg;
      if (in->intrinsic == nir_intrinsic_trace_ray)
        arg = 10;
      else if (in->intrinsic == nir_intrinsic_execute_callable)
        arg = 1;
      else
        continue;
      nir_deref_instr *d = nir_src_as_deref(in->src[arg]);
      if (!d || d->deref_type != nir_deref_type_var) return false;
      if (d->var->data.mode == nir_var_shader_call_data ||
          _mesa_hash_table_search(io->outgoing, d->var))
        continue;
      if (d->var->data.mode != nir_var_function_temp &&
          d->var->data.mode != nir_var_shader_temp)
        return false;
      unsigned size, alignment;
      glsl_get_natural_size_align_bytes(d->type, &size, &alignment);
      if (!size || size > (UINT32_MAX - io->plane_bytes - 15) / 32)
        return false;
      struct rt_object *obj = rzalloc(nir, struct rt_object);
      obj->callable = in->intrinsic == nir_intrinsic_execute_callable;
      obj->size = size;
      if (obj->callable) {
        obj->plane = io->callable_objects++;
      } else {
        obj->plane = ALIGN(io->plane_bytes, 16);
        io->plane_bytes = obj->plane + 32 * size;
      }
      _mesa_hash_table_insert(io->outgoing, d->var, obj);
    }
  }
  return true;
}

/* Rebuild just the accessed path. SSBO/UBO types already have SPIR-V
 * offsets and array strides. Payload layout is assigned to both caller and
 * callee from the interface type, independently of variable names. */
static nir_deref_instr *global_deref(nir_builder *b, nir_deref_instr *leaf,
                                     struct rt_io *io) {
  nir_deref_path path;
  nir_deref_path_init(&path, leaf, NULL);
  nir_deref_instr *root = path.path[0];
  const struct glsl_type *type = root->type;
  nir_def *address = NULL;
  if (root->deref_type == nir_deref_type_var) {
    nir_variable *var = root->var;
    struct hash_entry *entry = _mesa_hash_table_search(io->outgoing, var);
    if (entry) {
      struct rt_object *obj = entry->data;
      address = obj->callable ? nir_vsim_abi_callable_base(
                                    b, .base = obj->plane, .range = obj->size)
                              : nir_vsim_payload_base(b, .base = obj->plane,
                                                      .range = obj->size);
    } else if (var->data.mode == nir_var_shader_call_data) {
      address = nir_vsim_incoming_payload(b);
    } else if (var->data.mode == nir_var_ray_hit_attrib) {
      address = nir_vsim_hit_attr_base(b);
    }
    if (var->data.mode == nir_var_mem_push_const) {
      address = nir_vsim_resource(b, nir_imm_int(b, 0), .desc_set = 4,
                                  .binding = b->shader->info.stage - MESA_SHADER_RAYGEN,
                                  .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    } else if (address) {
      unsigned size, alignment;
      type = glsl_get_explicit_type_for_size_align(
          type, glsl_get_natural_size_align_bytes, &size, &alignment);
    }
  } else if (root->deref_type == nir_deref_type_cast &&
             intrinsic_for(root->parent.ssa, nir_intrinsic_load_shader_record_ptr)) {
    address = root->parent.ssa;
  } else if (root->deref_type == nir_deref_type_cast &&
             nir_deref_mode_is_one_of(root,
                                      nir_var_mem_ssbo | nir_var_mem_ubo)) {
    address = resource(b, root->parent.ssa);
  }

  nir_deref_instr *result = NULL;
  if (address) {
    result = nir_build_deref_cast(b, address, nir_var_mem_global, type, 0);
    for (unsigned i = 1; path.path[i]; ++i)
      result = nir_build_deref_follower(b, result, path.path[i]);
  }
  nir_deref_path_finish(&path);
  return result;
}

/* CallableData is addressed through a generic pointer. A callee may receive
 * a pointer into any active caller frame. Keep the deref layout in NIR and
 * select the generic Local access when emitting the resident machine ABI. */
static bool lower_callable_access(nir_builder *b, nir_intrinsic_instr *in,
                                  nir_deref_instr *ptr, struct rt_io *io) {
  nir_variable *var = nir_deref_instr_get_variable(ptr);
  if (!var) return false;
  struct hash_entry *entry = _mesa_hash_table_search(io->outgoing, var);
  struct rt_object *obj = entry ? entry->data : NULL;
  bool incoming = var->data.mode == nir_var_shader_call_data &&
                  b->shader->info.stage == MESA_SHADER_CALLABLE;
  if (!incoming && (!obj || !obj->callable)) return false;
  nir_def *base = incoming ? nir_vsim_incoming_payload(b)
                           : nir_vsim_abi_callable_base(b, .base = obj->plane,
                                                        .range = obj->size);
  nir_def *offset =
      nir_build_deref_offset(b, ptr, glsl_get_natural_size_align_bytes);
  base = nir_iadd(b, base, nir_u2u64(b, offset));
  bool load = in->intrinsic == nir_intrinsic_load_deref;
  unsigned bits = load ? in->def.bit_size : in->src[1].ssa->bit_size;
  unsigned storage_bits = bits == 1 ? 32 : bits;
  nir_def *values[NIR_MAX_VEC_COMPONENTS];
  for (unsigned i = 0; i < in->num_components; i++) {
    if (!load && !(nir_intrinsic_write_mask(in) & BITFIELD_BIT(i))) continue;
    nir_def *addr = nir_iadd_imm(b, base, i * storage_bits / 8);
    unsigned low_bits = MIN2(storage_bits, 32);
    if (load) {
      nir_def *low = nir_vsim_abi_callable_load(b, addr, .base = low_bits);
      if (bits == 64) {
        nir_def *hi =
            nir_vsim_abi_callable_load(b, nir_iadd_imm(b, addr, 4), .base = 32);
        values[i] = nir_pack_64_2x32_split(b, low, hi);
      } else {
        values[i] = bits == 1 ? nir_ine_imm(b, low, 0) : nir_u2uN(b, low, bits);
      }
    } else {
      nir_def *v = nir_channel(b, in->src[1].ssa, i);
      nir_def *low = bits == 1 ? nir_b2i32(b, v) : nir_u2u32(b, v);
      nir_vsim_abi_callable_store(b, addr, low, .base = low_bits);
      if (bits == 64)
        nir_vsim_abi_callable_store(b, nir_iadd_imm(b, addr, 4),
                                    nir_unpack_64_2x32_split_y(b, v),
                                    .base = 32);
    }
  }
  if (load)
    nir_def_rewrite_uses(&in->def, nir_vec(b, values, in->num_components));
  nir_instr_remove(&in->instr);
  return true;
}

static nir_variable *image_binding(nir_builder *b, nir_deref_instr *d,
                                   nir_def **element) {
  if (!d) return NULL;
  if (d->deref_type == nir_deref_type_array) {
    *element = nir_u2u32(b, d->arr.index.ssa);
    d = nir_deref_instr_parent(d);
  } else {
    *element = nir_imm_int(b, 0);
  }
  return d && d->deref_type == nir_deref_type_var ? d->var : NULL;
}

static bool lower_tex(nir_builder *b, nir_tex_instr *tex) {
  const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
  if (tex->op != nir_texop_txl ||
      (!cube && tex->sampler_dim != GLSL_SAMPLER_DIM_2D) ||
      (cube && tex->is_array) || tex->is_shadow ||
      tex->dest_type != nir_type_float32 ||
      tex->coord_components != (cube || tex->is_array ? 3 : 2) || tex->num_srcs != 4)
    return false;
  nir_deref_instr *td = nir_get_tex_deref(tex, nir_tex_src_texture_deref);
  nir_deref_instr *sd = nir_get_tex_deref(tex, nir_tex_src_sampler_deref);
  if (!td || td != sd) return false;
  nir_def *elem;
  nir_variable *v = image_binding(b, td, &elem);
  nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
  nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
  if (!v || !coord || !lod) return false;
  if (tex->coord_components == 2)
    coord = nir_vec3(b, nir_channel(b, coord, 0), nir_channel(b, coord, 1),
                     nir_imm_float(b, 0));
  nir_def_replace(&tex->def,
                  nir_vsim_texture_lod(b, elem, coord, lod,
                                       .desc_set = v->data.descriptor_set,
                                       .binding = v->data.binding));
  return true;
}

static bool lower_array_length(nir_builder *b, nir_intrinsic_instr *in) {
  /* OpArrayLength names the final runtime array member of an SSBO block.
   * Use SPIR-V Offset/ArrayStride, including any std430 padding. */
  nir_deref_instr *array = nir_src_as_deref(in->src[0]);
  if (!array || !nir_deref_mode_is(array, nir_var_mem_ssbo) ||
      array->deref_type != nir_deref_type_struct ||
      !glsl_type_is_array(array->type) || glsl_get_length(array->type) != 0)
    return false;
  nir_deref_instr *block = nir_deref_instr_parent(array);
  if (!block || block->deref_type != nir_deref_type_cast) return false;
  nir_intrinsic_instr *idx = resource_index(block->parent.ssa);
  if (!idx || nir_intrinsic_desc_type(idx) != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    return false;
  int offset = glsl_get_struct_field_offset(block->type, array->strct.index);
  unsigned stride = glsl_get_explicit_stride(array->type);
  if (offset < 0 || !stride) return false;
  nir_def *addr = vsim_nir_descriptor_address(
      b, nir_intrinsic_desc_set(idx), nir_intrinsic_binding(idx), idx->src[0].ssa);
  if (!addr) return false;
  nir_def *bytes = nir_load_global(
      b, nir_iadd_imm(b, addr, VSIM_BUFFER_RANGE_OFFSET), 8, 1, 64);
  /* The descriptor already describes the bound range. Neither the static
   * nor the dynamic base offset should be subtracted from it again. */
  if (offset) {
    nir_def *start = nir_imm_int64(b, offset);
    bytes = nir_isub(b, nir_umax(b, bytes, start), start);
  }
  nir_def_replace(&in->def, nir_u2u32(b, nir_udiv_imm(b, bytes, stride)));
  return true;
}

static bool lower_image_size(nir_builder *b, nir_intrinsic_instr *in) {
  /* Storage image views expose exactly one mip. Word 3 of the GPU
   * descriptor contains the selected level's width and height. */
  if (nir_intrinsic_image_dim(in) != GLSL_SAMPLER_DIM_2D ||
      nir_intrinsic_image_array(in) || in->def.num_components != 2 ||
      in->def.bit_size != 32 || !nir_src_is_const(in->src[1]) ||
      nir_src_as_uint(in->src[1]) != 0)
    return false;
  nir_def *element;
  nir_variable *v = image_binding(b, nir_src_as_deref(in->src[0]), &element);
  if (!v) return false;
  nir_def *addr = vsim_nir_descriptor_address(
      b, v->data.descriptor_set, v->data.binding, element);
  if (!addr) return false;
  nir_def *size = nir_load_global(
      b, nir_iadd_imm(b, addr, VSIM_IMAGE_EXTENT_OFFSET), 8, 1, 64);
  nir_def_replace(&in->def, nir_vec2(b, nir_unpack_64_2x32_split_x(b, size),
                                    nir_unpack_64_2x32_split_y(b, size)));
  return true;
}

bool vsim_nir_lower_rt(nir_shader *nir, vsim_rt_interface *iface) {
  struct rt_io io = {.outgoing = _mesa_pointer_hash_table_create(nir)};
  if (!collect_payloads(nir, &io)) return false;
  FILE *layout = fopen("interface", "wx");
  if (!layout) return false;
  nir_foreach_variable_with_modes(v, nir, nir_var_ray_hit_attrib) {
    unsigned bytes, alignment;
    glsl_get_natural_size_align_bytes(v->type, &bytes, &alignment);
    if (bytes > VSIM_RT_MAX_HIT_ATTRIBUTE_BYTES || bytes % 4) {
      fprintf(stderr, "NVK_SIM_UNSUPPORTED hit_attribute_bytes=%u limit=%u\n",
              bytes, VSIM_RT_MAX_HIT_ATTRIBUTE_BYTES);
      fclose(layout);
      return false;
    }
    iface->attr_bytes = MAX2(iface->attr_bytes, bytes);
    fprintf(layout, "attribute %u\n", bytes);
  }
  nir_foreach_block(bl, nir_shader_get_entrypoint(nir)) {
    nir_foreach_instr(instr, bl) {
      if (instr->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic != nir_intrinsic_report_ray_intersection &&
          in->intrinsic != nir_intrinsic_trace_ray &&
          in->intrinsic != nir_intrinsic_execute_callable)
        continue;
      if (iface->call_count == ARRAY_SIZE(iface->payload_extent)) {
        fclose(layout);
        return false;
      }
      unsigned ci = iface->call_count++;
      iface->payload_extent[ci] = -1;
      if (in->intrinsic == nir_intrinsic_report_ray_intersection) {
        fprintf(layout, "call %u report\n", ci);
      } else {
        unsigned arg = in->intrinsic == nir_intrinsic_trace_ray ? 10 : 1;
        nir_variable *v = nir_src_as_deref(in->src[arg])->var;
        struct hash_entry *entry = _mesa_hash_table_search(io.outgoing, v);
        if (entry) {
          struct rt_object *obj = entry->data;
          if (!obj->callable) iface->payload_extent[ci] = obj->size;
          fprintf(layout, "call %u %s %u %u\n", ci,
                  obj->callable ? "local" : "outgoing", obj->plane, obj->size);
        } else {
          fprintf(layout, "call %u incoming\n", ci);
        }
      }
    }
  }
  if (fclose(layout)) return false;
  nir_function_impl *impl = nir_shader_get_entrypoint(nir);
  nir_builder b = nir_builder_create(impl);
  nir_foreach_block(block, impl) {
    nir_foreach_instr_safe(instr, block) {
      b.cursor = nir_before_instr(instr);
      if (instr->type == nir_instr_type_tex) {
        if (!lower_tex(&b, nir_instr_as_tex(instr)))
          return unsupported_rt_nir(instr, "requires_combined_2d_array_or_cube_explicit_lod");
        continue;
      }
      if (instr->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      switch (in->intrinsic) {
        case nir_intrinsic_deref_atomic:
        case nir_intrinsic_deref_atomic_swap: {
          nir_deref_instr *ptr = nir_src_as_deref(in->src[0]);
          nir_atomic_op op = nir_intrinsic_atomic_op(in);
          if (!ptr || !nir_deref_mode_is(ptr, nir_var_mem_ssbo) ||
              in->def.bit_size != 32 || in->def.num_components != 1 ||
              (op > nir_atomic_op_xchg && op != nir_atomic_op_cmpxchg))
            return unsupported_rt_nir(instr, "requires_ssbo_atomic_int32");
          nir_deref_instr *global = global_deref(&b, ptr, &io);
          if (!global)
            return unsupported_rt_nir(instr, "requires_ssbo_atomic_descriptor");
          nir_src_rewrite(&in->src[0], &global->def);
          break;
        }
        case nir_intrinsic_trace_ray:
        case nir_intrinsic_execute_callable:
        case nir_intrinsic_load_deref:
        case nir_intrinsic_store_deref: {
          const bool trace = in->intrinsic == nir_intrinsic_trace_ray;
          const bool call =
              trace || in->intrinsic == nir_intrinsic_execute_callable;
          unsigned arg = trace ? 10 : call ? 1 : 0;
          nir_deref_instr *ptr = nir_src_as_deref(in->src[arg]);
          if (!ptr) return false;
          if (!call && lower_callable_access(&b, in, ptr, &io)) break;
          nir_deref_instr *global = global_deref(&b, ptr, &io);
          if (global)
            nir_src_rewrite(&in->src[arg], &global->def);
          else if (call || nir_deref_mode_is_one_of(
                               ptr, nir_var_mem_ssbo | nir_var_mem_ubo))
            return unsupported_rt_nir(instr, call ? "call_payload_address"
                                                  : "unsupported_buffer_descriptor");
          if (trace) {
            nir_def *as = resource(&b, in->src[0].ssa);
            if (as) nir_src_rewrite(&in->src[0], as);
          }
          break;
        }
        case nir_intrinsic_load_primitive_id:
          nir_def_replace(&in->def, nir_vsim_primitive_id(&b));
          break;
        case nir_intrinsic_report_ray_intersection:
          nir_vsim_report(&b, in->src[0].ssa, in->src[1].ssa);
          nir_def_replace(&in->def,
                          nir_ine_imm(&b, nir_vsim_report_result(&b), 0));
          break;
        case nir_intrinsic_deref_buffer_array_length:
          lower_array_length(&b, in);
          break;
        case nir_intrinsic_image_deref_size:
          lower_image_size(&b, in);
          break;
        case nir_intrinsic_image_deref_store:
        case nir_intrinsic_image_deref_load: {
          nir_def *elem;
          nir_variable *v =
              image_binding(&b, nir_src_as_deref(in->src[0]), &elem);
          if (!v || nir_intrinsic_image_dim(in) != GLSL_SAMPLER_DIM_2D ||
              nir_intrinsic_image_array(in) || in->num_components != 4)
            return unsupported_rt_nir(instr, "requires_2d_rgba_image");
          if (in->intrinsic == nir_intrinsic_image_deref_store) {
            nir_vsim_image_store(
                &b, elem, in->src[1].ssa, in->src[2].ssa, in->src[3].ssa,
                in->src[4].ssa, .desc_set = v->data.descriptor_set,
                .binding = v->data.binding, .format = v->data.image.format,
                .access = nir_intrinsic_access(in),
                .src_type = nir_intrinsic_src_type(in));
            nir_instr_remove(instr);
          } else {
            nir_def_replace(
                &in->def,
                nir_vsim_image_load(
                    &b, elem, in->src[1].ssa, in->src[2].ssa, in->src[3].ssa,
                    .desc_set = v->data.descriptor_set,
                    .binding = v->data.binding, .format = v->data.image.format,
                    .access = nir_intrinsic_access(in),
                    .dest_type = nir_intrinsic_dest_type(in)));
          }
          break;
        }
        default:
          break;
      }
    }
  }
  nir_progress(true, impl, nir_metadata_control_flow);
  NIR_PASS(_, nir, nir_opt_dce);
  NIR_PASS(_, nir, nir_remove_dead_variables,
           nir_var_function_temp | nir_var_shader_temp |
               nir_var_shader_call_data | nir_var_ray_hit_attrib,
           NULL);
  NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
           nir_address_format_64bit_global);
  NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_function_temp,
           glsl_get_natural_size_align_bytes);
  NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp,
           nir_address_format_32bit_offset);
  NIR_PASS(_, nir, nir_opt_constant_folding);
  NIR_PASS(_, nir, nir_opt_dce);
  nir_validate_shader(nir, "Simulator RT ABI before continuation splitting");
  // Only reject live operations. These need RT-specific data that the
  // compute envelope used by NAK cannot supply.
  nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
    nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic) continue;
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
        case nir_intrinsic_image_deref_size:
          return unsupported_rt_nir(instr, "requires_2d_storage_image_size");
        case nir_intrinsic_deref_buffer_array_length:
          return unsupported_rt_nir(instr, "requires_ssbo_runtime_array");
        case nir_intrinsic_deref_atomic:
        case nir_intrinsic_deref_atomic_swap:
          return unsupported_rt_nir(instr, "missing_rt_abi_lowering");
        default:
          break;
      }
    }
  }
  return true;
}
