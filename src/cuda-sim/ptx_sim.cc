// Copyright (c) 2009-2011, Tor M. Aamodt, Ali Bakhoda
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "ptx_sim.h"
#include <string>
#include "ptx_ir.h"
class ptx_recognizer;
typedef void *yyscan_t;
#include "../../libcuda/gpgpu_context.h"
#include "../gpgpu-sim/gpu-sim.h"
#include "../gpgpu-sim/shader.h"
#include "ptx.tab.h"
#include "rtcore_continuation_context_codec.h"
#include "rtcore_simulator_profile.h"
#include "vulkan_ray_tracing.h"
#include "vulkan_rt_thread_data.h"

void feature_not_implemented(const char *f);

ptx_cta_info::ptx_cta_info(unsigned sm_idx, gpgpu_context *ctx) {
  assert(ctx->func_sim->g_ptx_cta_info_sm_idx_used.find(sm_idx) ==
         ctx->func_sim->g_ptx_cta_info_sm_idx_used.end());
  ctx->func_sim->g_ptx_cta_info_sm_idx_used.insert(sm_idx);

  m_sm_idx = sm_idx;
  m_uid = (ctx->g_ptx_cta_info_uid)++;
  m_bar_threads = 0;
  gpgpu_ctx = ctx;
}

void ptx_cta_info::add_thread(ptx_thread_info *thd) {
  m_threads_in_cta.insert(thd);
}

unsigned ptx_cta_info::num_threads() const { return m_threads_in_cta.size(); }

void ptx_cta_info::check_cta_thread_status_and_reset() {
  bool fail = false;
  if (m_threads_that_have_exited.size() != m_threads_in_cta.size()) {
    printf("\n\n");
    printf(
        "Execution error: Some threads still running in CTA during CTA "
        "reallocation! (1)\n");
    printf("   CTA uid = %Lu (sm_idx = %u) : %lu running out of %zu total\n",
           m_uid, m_sm_idx,
           (m_threads_in_cta.size() - m_threads_that_have_exited.size()),
           m_threads_in_cta.size());
    printf("   These are the threads that are still running:\n");
    std::set<ptx_thread_info *>::iterator t_iter;
    for (t_iter = m_threads_in_cta.begin(); t_iter != m_threads_in_cta.end();
         ++t_iter) {
      ptx_thread_info *t = *t_iter;
      if (m_threads_that_have_exited.find(t) ==
          m_threads_that_have_exited.end()) {
        if (m_dangling_pointers.find(t) != m_dangling_pointers.end()) {
          printf("       <thread deleted>\n");
        } else {
          printf("       [done=%c] : ", (t->is_done() ? 'Y' : 'N'));
          t->print_insn(t->get_pc(), stdout);
          printf("\n");
        }
      }
    }
    printf("\n\n");
    fail = true;
  }
  if (fail) {
    abort();
  }

  bool fail2 = false;
  std::set<ptx_thread_info *>::iterator t_iter;
  for (t_iter = m_threads_in_cta.begin(); t_iter != m_threads_in_cta.end();
       ++t_iter) {
    ptx_thread_info *t = *t_iter;
    if (m_dangling_pointers.find(t) == m_dangling_pointers.end()) {
      if (!t->is_done()) {
        if (!fail2) {
          printf(
              "Execution error: Some threads still running in CTA during CTA "
              "reallocation! (2)\n");
          printf("   CTA uid = %Lu (sm_idx = %u) :\n", m_uid, m_sm_idx);
          fail2 = true;
        }
        printf("       ");
        t->print_insn(t->get_pc(), stdout);
        printf("\n");
      }
    }
  }
  if (fail2) {
    abort();
  }
  m_threads_in_cta.clear();
  m_threads_that_have_exited.clear();
  m_dangling_pointers.clear();
}

void ptx_cta_info::register_thread_exit(ptx_thread_info *thd) {
  assert(m_threads_that_have_exited.find(thd) ==
         m_threads_that_have_exited.end());
  m_threads_that_have_exited.insert(thd);
}

void ptx_cta_info::register_deleted_thread(ptx_thread_info *thd) {
  m_dangling_pointers.insert(thd);
}

unsigned ptx_cta_info::get_sm_idx() const { return m_sm_idx; }

unsigned ptx_cta_info::get_bar_threads() const { return m_bar_threads; }

void ptx_cta_info::inc_bar_threads() { m_bar_threads++; }

void ptx_cta_info::reset_bar_threads() { m_bar_threads = 0; }

ptx_warp_info::ptx_warp_info() { reset_done_threads(); }

unsigned ptx_warp_info::get_done_threads() const { return m_done_threads; }

void ptx_warp_info::inc_done_threads() { m_done_threads++; }

void ptx_warp_info::reset_done_threads() { m_done_threads = 0; }

ptx_thread_info::~ptx_thread_info() {
  VulkanRayTracing::discardPendingLegacyDistanceProducerEvidence(this);
  m_gpu->gpgpu_ctx->func_sim->g_ptx_thread_info_delete_count++;
  delete RT_thread_data;
}

ptx_thread_info::ptx_thread_info(kernel_info_t &kernel) : m_kernel(kernel) {
  m_uid = kernel.entry()->gpgpu_ctx->func_sim->g_ptx_thread_info_uid_next++;
  m_core = NULL;
  m_barrier_num = -1;
  m_at_barrier = false;
  m_valid = false;
  m_gridid = 0;
  m_thread_done = false;
  m_continuation_helper_execution = false;
  m_cycle_done = 0;
  m_PC = 0;
  m_icount = 0;
  m_last_effective_address = 0;
  m_last_memory_space = undefined_space;
  m_branch_taken = 0;
  m_shared_mem = NULL;
  m_sstarr_mem = NULL;
  m_warp_info = NULL;
  m_cta_info = NULL;
  m_local_mem = NULL;
  m_symbol_table = NULL;
  m_func_info = NULL;
  m_hw_tid = -1;
  m_hw_wid = -1;
  m_hw_sid = -1;
  m_last_dram_callback.function = NULL;
  m_last_dram_callback.instruction = NULL;
  m_regs.push_back(reg_map_t());
  m_debug_trace_regs_modified.push_back(reg_map_t());
  m_debug_trace_regs_read.push_back(reg_map_t());
  m_callstack.push_back(stack_entry());
  m_RPC = -1;
  m_RPC_updated = false;
  m_last_was_call = false;
  m_enable_debug_trace = false;
  m_local_mem_stack_pointer = 0;
  m_gpu = NULL;
  m_last_set_operand_value = ptx_reg_t();
  memset(m_rtcore_continuation_bootstrap, 0,
         sizeof(m_rtcore_continuation_bootstrap));
  m_rtcore_continuation_bootstrap_valid = false;
  
  RT_thread_data = new Vulkan_RT_thread_data;
}

void ptx_thread_info::set_rtcore_continuation_bootstrap(
    const uint32_t values[8]) {
  assert(values != NULL);
  memcpy(m_rtcore_continuation_bootstrap, values,
         sizeof(m_rtcore_continuation_bootstrap));
  m_rtcore_continuation_bootstrap_valid = true;
}

void ptx_thread_info::set_rtcore_continuation_bootstrap_entry_kind(
    unsigned entry_kind) {
  assert(m_rtcore_continuation_bootstrap_valid);
  assert(entry_kind < 4);
  m_rtcore_continuation_bootstrap[7] =
      (m_rtcore_continuation_bootstrap[7] & 63u) | (entry_kind << 6);
}

bool ptx_thread_info::get_rtcore_continuation_bootstrap(
    const symbol *reg, ptx_reg_t *value) const {
  if (!m_rtcore_continuation_bootstrap_valid || reg == NULL || value == NULL)
    return false;
  const std::string &name = reg->name();
  static const char *const names[8] = {
      "%rt_bootstrap_r0", "%rt_bootstrap_r1", "%rt_bootstrap_r2",
      "%rt_bootstrap_r3", "%rt_bootstrap_r4", "%rt_bootstrap_r5",
      "%rt_bootstrap_r6", "%rt_bootstrap_r7"};
  for (unsigned index = 0; index < 8; ++index) {
    if (name == names[index]) {
      *value = ptx_reg_t();
      value->u32 = m_rtcore_continuation_bootstrap[index];
      return true;
    }
  }
  return false;
}

const ptx_version &ptx_thread_info::get_ptx_version() const {
  return m_func_info->get_ptx_version();
}

void ptx_thread_info::set_done() {
  assert(!m_at_barrier);
  m_thread_done = true;
  m_cycle_done = m_gpu->gpu_sim_cycle;
}

void ptx_thread_info::prepare_continuation_helper_from(
    const ptx_thread_info &source, unsigned helper_pc,
    bool preserve_user_state) {
  assert(!m_continuation_helper_execution);
  const std::list<reg_map_t> own_regs = m_regs;
  if (preserve_user_state) assert(own_regs.size() == source.m_regs.size());
  m_symbol_table = source.m_symbol_table;
  m_func_info = source.m_func_info;
  m_PC = helper_pc;
  m_NPC = helper_pc;
  m_RPC = source.m_RPC;
  m_RPC_updated = false;
  m_last_was_call = false;
  m_regs = source.m_regs;
  // The helper needs the caller's warp-uniform RT temporaries, but a sibling
  // path still owns its own user registers.  They must be saved in this frame
  // before the entire logical warp detaches; an older frame may already have
  // been popped and cannot stand in for the sibling's current state.
  if (preserve_user_state) {
    std::list<reg_map_t>::iterator dst_frame = m_regs.begin();
    for (std::list<reg_map_t>::const_iterator own_frame = own_regs.begin();
         own_frame != own_regs.end(); ++own_frame, ++dst_frame) {
      for (reg_map_t::const_iterator reg = own_frame->begin();
           reg != own_frame->end(); ++reg) {
        const std::string &name = reg->first->name();
        if (name.compare(0, 4, "%rt_") != 0 ||
            name.compare(0, 21, "%rt_detached_defined_") == 0)
          (*dst_frame)[reg->first] = reg->second;
      }
    }
  } else {
    for (unsigned predicate = 0;; ++predicate) {
      char name[48];
      snprintf(name, sizeof(name), "%%rt_detached_defined_%u", predicate);
      const symbol *target = m_symbol_table->lookup(name);
      if (target == NULL) break;
      ptx_reg_t value = {};
      value.pred = 1;
      set_reg(target, value);
    }
  }
  m_debug_trace_regs_modified = source.m_debug_trace_regs_modified;
  m_debug_trace_regs_read = source.m_debug_trace_regs_read;
  m_callstack = source.m_callstack;
  // Definition predicates are part of each sibling's user state too: the
  // save helper uses them to distinguish real values from undefined ones.
  m_continuation_helper_execution = true;
}

bool ptx_thread_info::bind_rtcore_detached_context(
    function_info *target, uint64_t task_base, uint64_t lane_base) {
  namespace detached = rtcore::continuation;
  if (target == NULL || lane_base < task_base || RT_thread_data == NULL) {
    fprintf(stderr,
            "GPGPU-Sim RTCORE_DETACHED_CONTEXT_BIND_FAULT thread_uid=%u "
            "phase=arguments target=%p task_base=0x%llx lane_base=0x%llx "
            "rt_data=%p\n",
            get_uid(), static_cast<void *>(target),
            static_cast<unsigned long long>(task_base),
            static_cast<unsigned long long>(lane_base),
            static_cast<void *>(RT_thread_data));
    return false;
  }
  symbol *context_ptr =
      target->get_symtab()->lookup("%rt_context_lane_ptr");
  symbol *context_marker = target->get_symtab()->lookup(
      "%rt_continuation_builtin_consumer_marker");
  symbol *return_ptr =
      target->get_symtab()->lookup("%rt_handoff_lane_ptr");
  // Raygen service/return segments also pass through the detached bootstrap,
  // but raygen has no Context-consumer ABI.  Absence of the complete group is
  // therefore a valid no-op; a partial group remains a compiler/runtime
  // contract fault.
  if (context_ptr == NULL && context_marker == NULL && return_ptr == NULL)
    return true;
  if (context_ptr == NULL || context_marker == NULL || return_ptr == NULL) {
    fprintf(stderr,
            "GPGPU-Sim RTCORE_DETACHED_CONTEXT_BIND_FAULT thread_uid=%u "
            "phase=symbols function=%s context=%p marker=%p return=%p\n",
            get_uid(), target->get_name().c_str(),
            static_cast<void *>(context_ptr),
            static_cast<void *>(context_marker),
            static_cast<void *>(return_ptr));
    return false;
  }
  ptx_reg_t value = {};
  value.u64 = lane_base;
  set_reg(context_ptr, value);
  value.u32 = 1;
  set_reg(context_marker, value);
  value.u64 = lane_base + 448;
  set_reg(return_ptr, value);

  detached::InputImage input_image = {};
  detached::InputB input;
  memory_space *mem = get_global_memory();
  if (mem == NULL) return false;
  mem->read_simulator_backing(lane_base + 32, input_image.size(),
                              input_image.data());
  const bool decoded = detached::decode_input(input_image, &input);
  // Fresh detached segments are deliberately bootstrapped at physical warp
  // width.  A lane outside the current shader cohort has no published ray
  // InputB yet and is represented by an all-zero region; it participates only
  // in the frame helper and must not require a payload binding.  Non-zero
  // malformed input is still rejected.
  if (!decoded && detached::bytes_zero(input_image.data(),
                                       input_image.size()))
    return true;
  const bool payload_bound =
      decoded &&
      (input.payload_bytes == 0 ||
       RT_thread_data->bind_detached_trace_payload(
           input.payload_base, input.payload_bytes, target));
  if (!decoded || !payload_bound) {
    fprintf(stderr,
            "GPGPU-Sim RTCORE_DETACHED_CONTEXT_BIND_FAULT thread_uid=%u "
            "phase=%s function=%s lane_base=0x%llx payload_base=0x%llx "
            "payload_bytes=%u\n",
            get_uid(), decoded ? "payload" : "input_decode",
            target->get_name().c_str(),
            static_cast<unsigned long long>(lane_base),
            static_cast<unsigned long long>(decoded ? input.payload_base : 0),
            decoded ? input.payload_bytes : 0);
    return false;
  }

  // A detached shader has a fresh RT_thread_data instance. Its ray-hit
  // attribute variable must alias the committed/candidate bytes published
  // in Context; otherwise rt_alloc_mem allocates uninitialized storage and
  // closest-hit shading silently consumes garbage barycentrics.
  if (target->get_symtab()->lookup("%HitAttributes") != NULL) {
    detached::EventImage event_image = {};
    detached::EventE event;
    detached::CommittedImage committed_image = {};
    detached::CommittedC committed;
    mem->read(lane_base + 384, event_image.size(), event_image.data());
    mem->read(lane_base + 128, committed_image.size(),
              committed_image.data());
    const bool event_valid = detached::decode_event(event_image, &event);
    const bool committed_valid =
        detached::decode_committed(committed_image, &committed);
    uint64_t attribute_address = 0;
    uint32_t attribute_bytes = 0;
    if (event_valid && (event.event_kind == 1 || event.event_kind == 2) &&
        (event.valid_fields & 8u) != 0) {
      attribute_address = lane_base + 384 + 48;
      attribute_bytes = 16;
    } else if (committed_valid &&
               (committed.valid_fields & 4u) != 0 &&
               committed.attribute_word_count != 0) {
      attribute_address = lane_base + 128 + 40;
      attribute_bytes = committed.attribute_word_count * 4u;
    }
    if (attribute_address != 0 &&
        !RT_thread_data->bind_variable_decleration_entry(
            nir_var_ray_hit_attrib, "%HitAttributes", attribute_address,
            attribute_bytes)) {
      fprintf(stderr,
              "GPGPU-Sim RTCORE_DETACHED_CONTEXT_BIND_FAULT thread_uid=%u "
              "phase=hit_attribute_address lane_base=0x%llx\n",
              get_uid(), static_cast<unsigned long long>(lane_base));
      return false;
    }
  }

  symbol *legacy_marker =
      target->get_symtab()->lookup("%rt_v04_builtin_consumer_marker");
  if (legacy_marker != NULL) {
    value.u32 = 1;
    set_reg(legacy_marker, value);
  }
  return true;
}

unsigned ptx_thread_info::get_builtin(int builtin_id, unsigned dim_mod) {
  assert(m_valid);
  switch ((builtin_id & 0xFFFF)) {
    case CLOCK_REG:
      return (unsigned)(m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
    case CLOCK64_REG:
      abort();  // change return value to unsigned long long?
                // GPGPUSim clock is 4 times slower - multiply by 4
      return (m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle) * 4;
    case HALFCLOCK_ID:
      // GPGPUSim clock is 4 times slower - multiply by 4
      // Hardware clock counter is incremented at half the shader clock
      // frequency - divide by 2 (Henry '10)
      return (m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle) * 2;
    case CTAID_REG:
      assert(dim_mod < 3);
      if (dim_mod == 0) return m_ctaid.x;
      if (dim_mod == 1) return m_ctaid.y;
      if (dim_mod == 2) return m_ctaid.z;
      abort();
      break;
    case ENVREG_REG: {
      int index = builtin_id >> 16;
      // A core may host CTAs from multiple kernels (or have no single
      // core-wide kernel pointer).  Builtins belong to this thread's kernel.
      dim3 gdim = m_kernel.get_grid_dim();
      switch (index) {
        case 0: {
          if (rtcore::simulator_profile::continuation_stack_enabled() &&
              RT_thread_data != NULL) {
            return RT_thread_data->ccs_lane_control.trace_depth;
          }
          return 0;
        }
        case 1:
        case 2:
        case 3:
        case 4:
        case 5:
          return 0;
          break;
        case 6:
          return gdim.x;
        case 7:
          return gdim.y;
        case 8:
          return gdim.z;
        case 9:
          if (gdim.z == 1 && gdim.y == 1)
            return 1;
          else if (gdim.z == 1)
            return 2;
          else
            return 3;
          break;
        default:
          break;
      }
    }
    case GRIDID_REG:
      return m_gridid;
    case LANEID_REG:
      return get_hw_tid() % m_core->get_warp_size();
    case LANEMASK_EQ_REG:
      feature_not_implemented("%lanemask_eq");
      return 0;
    case LANEMASK_LE_REG:
      feature_not_implemented("%lanemask_le");
      return 0;
    case LANEMASK_LT_REG:
      feature_not_implemented("%lanemask_lt");
      return 0;
    case LANEMASK_GE_REG:
      feature_not_implemented("%lanemask_ge");
      return 0;
    case LANEMASK_GT_REG:
      feature_not_implemented("%lanemask_gt");
      return 0;
    case NCTAID_REG:
      assert(dim_mod < 3);
      if (dim_mod == 0) return m_nctaid.x;
      if (dim_mod == 1) return m_nctaid.y;
      if (dim_mod == 2) return m_nctaid.z;
      abort();
      break;
    case NTID_REG:
      assert(dim_mod < 3);
      if (dim_mod == 0) return m_ntid.x;
      if (dim_mod == 1) return m_ntid.y;
      if (dim_mod == 2) return m_ntid.z;
      abort();
      break;
    case NWARPID_REG:
      feature_not_implemented("%nwarpid");
      return 0;
    case PM_REG:
      feature_not_implemented("%pm");
      return 0;
    case SMID_REG:
      feature_not_implemented("%smid");
      return 0;
    case TID_REG:
      assert(dim_mod < 3);
      if (dim_mod == 0) return m_tid.x;
      if (dim_mod == 1) return m_tid.y;
      if (dim_mod == 2) return m_tid.z;
      abort();
      break;
    case WARPSZ_REG:
      return m_core->get_warp_size();
    default:
      assert(0);
  }
  return 0;
}

void ptx_thread_info::set_info(function_info *func) {
  m_symbol_table = func->get_symtab();
  m_func_info = func;
  m_PC = func->get_start_PC();
}

void ptx_thread_info::cpy_tid_to_reg(dim3 tid) {
  // copies %tid.x, %tid.y and %tid.z into $r0
  ptx_reg_t data;
  data.s64 = 0;

  data.u32 = (tid.x + (tid.y << 16) + (tid.z << 26));

  const symbol *r0 = m_symbol_table->lookup("$r0");
  if (r0) {
    // No need to set pid if kernel doesn't use it
    set_reg(r0, data);
  }
}

void ptx_thread_info::print_insn(unsigned pc, FILE *fp) const {
  m_func_info->print_insn(pc, fp);
}

static void print_reg(FILE *fp, std::string name, ptx_reg_t value,
                      symbol_table *symtab) {
  const symbol *sym = symtab->lookup(name.c_str());
  fprintf(fp, "  %8s   ", name.c_str());
  if (sym == NULL) {
    fprintf(fp, "<unknown type> 0x%llx\n", (unsigned long long)value.u64);
    return;
  }
  const type_info *t = sym->type();
  if (t == NULL) {
    fprintf(fp, "<unknown type> 0x%llx\n", (unsigned long long)value.u64);
    return;
  }
  type_info_key ti = t->get_key();

  switch (ti.scalar_type()) {
    case S8_TYPE:
      fprintf(fp, ".s8  %d\n", value.s8);
      break;
    case S16_TYPE:
      fprintf(fp, ".s16 %d\n", value.s16);
      break;
    case S32_TYPE:
      fprintf(fp, ".s32 %d\n", value.s32);
      break;
    case S64_TYPE:
      fprintf(fp, ".s64 %lld\n", value.s64);
      break;
    case U8_TYPE:
      fprintf(fp, ".u8  %u [0x%02x]\n", value.u8, (unsigned)value.u8);
      break;
    case U16_TYPE:
      fprintf(fp, ".u16 %u [0x%04x]\n", value.u16, (unsigned)value.u16);
      break;
    case U32_TYPE:
      fprintf(fp, ".u32 %u [0x%08x]\n", value.u32, (unsigned)value.u32);
      break;
    case U64_TYPE:
      fprintf(fp, ".u64 %llu [0x%llx]\n", value.u64, value.u64);
      break;
    case F16_TYPE:
      fprintf(fp, ".f16 %f [0x%04x]\n", value.f16, (unsigned)value.u16);
      break;
    case F32_TYPE:
      fprintf(fp, ".f32 %.15lf [0x%08x]\n", value.f32, value.u32);
      break;
    case F64_TYPE:
      fprintf(fp, ".f64 %.15le [0x%016llx]\n", value.f64, value.u64);
      break;
    case B8_TYPE:
      fprintf(fp, ".b8  0x%02x\n", (unsigned)value.u8);
      break;
    case B16_TYPE:
      fprintf(fp, ".b16 0x%04x\n", (unsigned)value.u16);
      break;
    case B32_TYPE:
      fprintf(fp, ".b32 0x%08x\n", (unsigned)value.u32);
      break;
    case B64_TYPE:
      fprintf(fp, ".b64 0x%llx\n", (unsigned long long)value.u64);
      break;
    case PRED_TYPE:
      fprintf(fp, ".pred %u\n", (unsigned)value.pred);
      break;
    default:
      fprintf(fp, "non-scalar type\n");
      break;
  }
  fflush(fp);
}

static void print_reg(std::string name, ptx_reg_t value, symbol_table *symtab) {
  print_reg(stdout, name, value, symtab);
}

void ptx_thread_info::callstack_push(unsigned pc, unsigned rpc,
                                     const symbol *return_var_src,
                                     const symbol *return_var_dst,
                                     unsigned call_uid) {
  m_RPC = -1;
  m_RPC_updated = true;
  m_last_was_call = true;
  assert(m_func_info != NULL);
  m_callstack.push_back(stack_entry(m_symbol_table, m_func_info, pc, rpc,
                                    return_var_src, return_var_dst, call_uid));
  m_regs.push_back(reg_map_t());
  m_debug_trace_regs_modified.push_back(reg_map_t());
  m_debug_trace_regs_read.push_back(reg_map_t());
  m_local_mem_stack_pointer += m_func_info->local_mem_framesize();
}

// ptxplus version of callstack_push.
void ptx_thread_info::callstack_push_plus(unsigned pc, unsigned rpc,
                                          const symbol *return_var_src,
                                          const symbol *return_var_dst,
                                          unsigned call_uid) {
  m_RPC = -1;
  m_RPC_updated = true;
  m_last_was_call = true;
  assert(m_func_info != NULL);
  m_callstack.push_back(stack_entry(m_symbol_table, m_func_info, pc, rpc,
                                    return_var_src, return_var_dst, call_uid));
  // m_regs.push_back( reg_map_t() );
  // m_debug_trace_regs_modified.push_back( reg_map_t() );
  // m_debug_trace_regs_read.push_back( reg_map_t() );
  m_local_mem_stack_pointer += m_func_info->local_mem_framesize();
}

bool ptx_thread_info::callstack_pop() {
  const symbol *rv_src = m_callstack.back().m_return_var_src;
  const symbol *rv_dst = m_callstack.back().m_return_var_dst;
  assert(!((rv_src != NULL) ^
           (rv_dst != NULL)));  // ensure caller and callee agree on whether
                                // there is a return value

  // read return value from callee frame
  arg_buffer_t buffer(m_gpu->gpgpu_ctx);
  if (rv_src != NULL)
    buffer = copy_arg_to_buffer(this, operand_info(rv_src, m_gpu->gpgpu_ctx),
                                rv_dst);

  m_symbol_table = m_callstack.back().m_symbol_table;
  m_NPC = m_callstack.back().m_PC;
  m_RPC_updated = true;
  m_last_was_call = false;
  m_RPC = m_callstack.back().m_RPC;
  m_func_info = m_callstack.back().m_func_info;
  if (m_func_info) {
    assert(m_local_mem_stack_pointer >= m_func_info->local_mem_framesize());
    m_local_mem_stack_pointer -= m_func_info->local_mem_framesize();
  }
  m_callstack.pop_back();
  m_regs.pop_back();
  m_debug_trace_regs_modified.pop_back();
  m_debug_trace_regs_read.pop_back();

  // write return value into caller frame
  if (rv_dst != NULL) copy_buffer_to_frame(this, buffer);

  return m_callstack.empty();
}

// ptxplus version of callstack_pop
bool ptx_thread_info::callstack_pop_plus() {
  const symbol *rv_src = m_callstack.back().m_return_var_src;
  const symbol *rv_dst = m_callstack.back().m_return_var_dst;
  assert(!((rv_src != NULL) ^
           (rv_dst != NULL)));  // ensure caller and callee agree on whether
                                // there is a return value

  // read return value from callee frame
  arg_buffer_t buffer(m_gpu->gpgpu_ctx);
  if (rv_src != NULL)
    buffer = copy_arg_to_buffer(this, operand_info(rv_src, m_gpu->gpgpu_ctx),
                                rv_dst);

  m_symbol_table = m_callstack.back().m_symbol_table;
  m_NPC = m_callstack.back().m_PC;
  m_RPC_updated = true;
  m_last_was_call = false;
  m_RPC = m_callstack.back().m_RPC;
  m_func_info = m_callstack.back().m_func_info;
  if (m_func_info) {
    assert(m_local_mem_stack_pointer >= m_func_info->local_mem_framesize());
    m_local_mem_stack_pointer -= m_func_info->local_mem_framesize();
  }
  m_callstack.pop_back();
  // m_regs.pop_back();
  // m_debug_trace_regs_modified.pop_back();
  // m_debug_trace_regs_read.pop_back();

  // write return value into caller frame
  if (rv_dst != NULL) copy_buffer_to_frame(this, buffer);

  return m_callstack.empty();
}

void ptx_thread_info::dump_callstack() const {
  std::list<stack_entry>::const_iterator c = m_callstack.begin();
  std::list<reg_map_t>::const_iterator r = m_regs.begin();

  printf("\n\n");
  printf("Call stack for thread uid = %u (sc=%u, hwtid=%u)\n", m_uid, m_hw_sid,
         m_hw_tid);
  while (c != m_callstack.end() && r != m_regs.end()) {
    const stack_entry &c_e = *c;
    const reg_map_t &regs = *r;
    if (!c_e.m_valid) {
      printf("  <entry>                              #regs = %zu\n",
             regs.size());
    } else {
      printf("  %20s  PC=%3u RV= (callee=\'%s\',caller=\'%s\') #regs = %zu\n",
             c_e.m_func_info->get_name().c_str(), c_e.m_PC,
             c_e.m_return_var_src->name().c_str(),
             c_e.m_return_var_dst->name().c_str(), regs.size());
    }
    c++;
    r++;
  }
  if (c != m_callstack.end() || r != m_regs.end()) {
    printf("  *** mismatch in m_regs and m_callstack sizes ***\n");
  }
  printf("\n\n");
}

std::string ptx_thread_info::get_location() const {
  const ptx_instruction *pI = m_func_info->get_instruction(m_PC);
  char buf[1024];
  snprintf(buf, 1024, "%s:%u", pI->source_file(), pI->source_line());
  return std::string(buf);
}

const ptx_instruction *ptx_thread_info::get_inst() const {
  return m_func_info->get_instruction(m_PC);
}

const ptx_instruction *ptx_thread_info::get_inst(addr_t pc) const {
  return m_func_info->get_instruction(pc);
}

void ptx_thread_info::dump_regs(FILE *fp) {
  if (m_regs.empty()) return;
  if (m_regs.back().empty()) return;
  fprintf(fp, "Register File Contents:\n");
  fflush(fp);
  reg_map_t::const_iterator r;
  for (r = m_regs.back().begin(); r != m_regs.back().end(); ++r) {
    const symbol *sym = r->first;
    ptx_reg_t value = r->second;
    std::string name = sym->name();
    print_reg(fp, name, value, m_symbol_table);
  }
}

ptx_reg_t ptx_thread_info::get_reg(std::string regName) {
  assert(!m_regs.empty());
  assert(!m_regs.back().empty());
  reg_map_t::const_iterator r;
  for (r = m_regs.back().begin(); r != m_regs.back().end(); ++r) {
    const symbol *sym = r->first;
    ptx_reg_t value = r->second;
    std::string name = sym->name();
    if(name == regName)
      return value;
  }
}

void ptx_thread_info::dump_modifiedregs(FILE *fp) {
  if (!(m_debug_trace_regs_modified.empty() ||
        m_debug_trace_regs_modified.back().empty())) {
    fprintf(fp, "Output Registers:\n");
    fflush(fp);
    reg_map_t::iterator r;
    for (r = m_debug_trace_regs_modified.back().begin();
         r != m_debug_trace_regs_modified.back().end(); ++r) {
      const symbol *sym = r->first;
      std::string name = sym->name();
      ptx_reg_t value = r->second;
      print_reg(fp, name, value, m_symbol_table);
    }
  }
  if (!(m_debug_trace_regs_read.empty() ||
        m_debug_trace_regs_read.back().empty())) {
    fprintf(fp, "Input Registers:\n");
    fflush(fp);
    reg_map_t::iterator r;
    for (r = m_debug_trace_regs_read.back().begin();
         r != m_debug_trace_regs_read.back().end(); ++r) {
      const symbol *sym = r->first;
      std::string name = sym->name();
      ptx_reg_t value = r->second;
      print_reg(fp, name, value, m_symbol_table);
    }
  }
}

void ptx_thread_info::push_breakaddr(const operand_info &breakaddr) {
  m_breakaddrs.push(breakaddr);
}

const operand_info &ptx_thread_info::pop_breakaddr() {
  if (m_breakaddrs.empty()) {
    printf("empty breakaddrs stack");
    assert(0);
  }
  operand_info &breakaddr = m_breakaddrs.top();
  m_breakaddrs.pop();
  return breakaddr;
}

void ptx_thread_info::set_npc(const function_info *f) {
  m_NPC = f->get_start_PC();
  m_func_info = const_cast<function_info *>(f);
  m_symbol_table = m_func_info->get_symtab();
}

void ptx_thread_info::set_txl_transactions(std::vector<ImageMemoryTransactionRecord> transactions) {
  // Anything beyond bilinear is not implemented
  assert(transactions.size() <= 4);

  std::set<addr_t> addr_set;
  unsigned size = transactions[0].size;
  // Merge transactions
  for (auto it=transactions.begin(); it!=transactions.end(); it++) {
    ImageMemoryTransactionRecord &record = *it;
    assert(record.size == size);
    addr_set.insert(addr_t(record.address));
  }

  TXL_DPRINTF("txl accesses merged into %d\n", addr_set.size());

  m_last_effective_addresses.assign(addr_set.begin(), addr_set.end());
  m_last_effective_size = size;
}

void ptx_thread_info::set_txl_transactions(ImageMemoryTransactionRecord transaction) {
  // This should only be for IMG_DEREF_LD
  m_last_effective_address = transaction.address;
  m_last_effective_size = transaction.size;
}

void feature_not_implemented(const char *f) {
  printf("GPGPU-Sim: feature '%s' not supported\n", f);
  abort();
}
