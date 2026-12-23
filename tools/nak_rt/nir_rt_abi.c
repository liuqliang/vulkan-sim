/* Resident RT ABI lowering, applied after Mesa has split shader calls.
 * All loads, stores, SBT selection and continuation edges here are ordinary
 * NIR. Only invocation inputs, real hardware requests, and direct CALL/RET
 * relocations have Simulator target intrinsics. */
#include "nir_builder.h"
#include "util/u_dynarray.h"

#include "vsim_nir_rt_abi.h"
#include "vsim/include/vsim_driver.h"
enum abi_slot {
#define VSIM_ABI_SLOT(n) ABI_##n,
#include "vsim_abi_slots.def"
#undef VSIM_ABI_SLOT
};
enum abi_stage {
  ABI_FINAL_MISS = 1,
  ABI_FINAL_HIT,
  ABI_ANY,
  ABI_INTERSECT,
  ABI_REPORT_ANY,
  ABI_CALLABLE
};
/* CALL passes the generic address of this caller-owned Local block.
 * Depth and the optional SBT index share an eight-byte slot so the
 * existing Report offsets and frame size stay unchanged. */
struct call_parameters {
  uint64_t result, context, launch, payload, descriptor;
  uint32_t depth, record_index;
  uint64_t report_t, report_kind;
};
unsigned vsim_nir_outgoing_bytes(nir_shader *nir) {
  unsigned size = 0;
  nir_foreach_block(b, nir_shader_get_entrypoint(nir)) {
    nir_foreach_instr(i, b) {
      if (i->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(i);
      if (in->intrinsic != nir_intrinsic_vsim_abi_call) continue;
      unsigned bytes = nir_intrinsic_base(in) == ABI_REPORT_ANY
                         ? sizeof(struct call_parameters)
                         : offsetof(struct call_parameters, report_t);
      size = MAX2(size, bytes);
    }
  }
  return size;
}
bool vsim_nir_write_parameters(FILE *f, unsigned size, bool record_index) {
  if (fprintf(f, "outgoing %u\n", size) < 0) return false;
#define FIELD(name, bits, kind) \
  if (fprintf(f, #kind " " #name " b" #bits " %zu\n", offsetof(struct call_parameters, name)) < 0) return false
  FIELD(result, 32, result);
  FIELD(context, 64, argument);
  FIELD(launch, 64, argument);
  FIELD(payload, 64, argument);
  FIELD(descriptor, 64, argument);
  FIELD(depth, 32, argument);
  if (record_index) FIELD(record_index, 32, argument);
  FIELD(report_t, 32, report_argument);
  FIELD(report_kind, 32, report_argument);
#undef FIELD
  return true;
}
static nir_def *input(nir_builder *b, unsigned slot, unsigned bits) {
  return nir_vsim_abi_input(b, bits, .base = slot);
}
static void state(nir_builder *b, unsigned slot, nir_def *value) {
  nir_vsim_abi_state(b, value, .base = slot);
}
static nir_def *word(nir_builder *b, nir_def *ptr, unsigned offset) {
  return nir_load_global(b, nir_iadd_imm(b, ptr, offset), 4, 1, 32);
}
static nir_def *wide(nir_builder *b, nir_def *ptr, unsigned offset) {
  return nir_load_global(b, nir_iadd_imm(b, ptr, offset), 8, 1, 64);
}

/* Follow the same launch table and 64-byte records as the image operations.
 * Keep descriptor loads in the shader so both outputs see the dependency. */
nir_def *vsim_nir_descriptor_address(nir_builder *b, unsigned set,
                                     unsigned binding, nir_def *element) {
  if (set >= VSIM_SET_COUNT || binding >= VSIM_BINDINGS) return NULL;
  unsigned slot = set * VSIM_BINDINGS + binding;
  nir_def *first = wide(b, input(b, ABI_DESCRIPTOR, 64), slot * 8);
  return nir_iadd(b, first, nir_imul_imm(b, nir_u2u64(b, element),
                                         VSIM_DESCRIPTOR_STRIDE));
}

static void store(nir_builder *b, nir_def *ptr, unsigned offset,
                  nir_def *value) {
  nir_store_global(b, nir_iadd_imm(b, ptr, offset), value->bit_size / 8, value,
                   1);
}
static nir_def *arena(nir_builder *b) {
  nir_def *launch = input(b, ABI_LAUNCH, 64);
  return nir_iadd(
      b, wide(b, launch, 48),
      nir_imul(b, wide(b, launch, 56), nir_u2u64(b, input(b, ABI_WARP, 32))));
}
static nir_def *object_addr(nir_builder *b, unsigned plane, unsigned size) {
  nir_def *layer =
      nir_imul(b, input(b, ABI_DEPTH, 32), input(b, ABI_LAYER_BYTES, 32));
  nir_def *offset =
      nir_iadd(b, layer, nir_imul_imm(b, input(b, ABI_LANE, 32), size));
  return nir_iadd(b, arena(b), nir_u2u64(b, nir_iadd_imm(b, offset, plane)));
}
static nir_def *attribute(nir_builder *b, unsigned size) {
  return nir_iadd(
      b, arena(b),
      nir_u2u64(b, nir_iadd(b, input(b, ABI_ATTR_OFFSET, 32),
                            nir_imul_imm(b, input(b, ABI_LANE, 32), size))));
}
static nir_def *child_context(nir_builder *b) {
  nir_def *depth = input(b, ABI_DEPTH, 32);
  nir_vsim_abi_trap(
      b, nir_b2i32(b, nir_uge(b, depth, input(b, ABI_MAX_DEPTH, 32))));
  nir_def *warp =
      nir_iadd(b, input(b, ABI_WARP, 32), nir_imul_imm(b, depth, 8192));
  nir_def *stride = input(b, ABI_LANE_STRIDE, 32),
          *prefix = input(b, ABI_WARP_PREFIX, 32);
  nir_def *warp_bytes = nir_iadd(b, nir_imul_imm(b, stride, 32), prefix);
  nir_def *base = nir_iadd(b, input(b, ABI_CONTEXT_BASE, 64),
                           nir_umul_2x32_64(b, warp, warp_bytes));
  return nir_iadd(
      b, base,
      nir_u2u64(
          b, nir_iadd(b, prefix, nir_imul(b, input(b, ABI_LANE, 32), stride))));
}
static void publish(nir_builder *b, nir_intrinsic_instr *in, nir_def *ctx,
                    nir_def *priv, nir_def *extent) {
  nir_def *a[11];
  for (unsigned i = 0; i < 11; i++) a[i] = in->src[i].ssa;
  for (unsigned i = 0; i < 3; i++) {
    nir_def *dir = nir_channel(b, a[8], i);
    store(b, ctx, 32 + 4 * i, nir_channel(b, a[6], i));
    store(b, ctx, 44 + 4 * i, dir);
    nir_def *epsilon = nir_imm_int(b, 0x17800000);
    nir_def *safe =
        nir_bcsel(b, nir_flt(b, epsilon, nir_fabs(b, dir)), dir,
                  nir_ior(b, nir_iand_imm(b, dir, 0x80000000), epsilon));
    store(b, ctx, 108 + 4 * i, nir_frcp(b, safe));
  }
  store(b, ctx, 56, a[7]);
  store(b, ctx, 60, a[9]);
  store(b, ctx, 64, a[1]);
  store(b, ctx, 68, nir_ior_imm(b, nir_iand_imm(b, a[2], 255), 256));
  store(b, ctx, 72, a[0]);
  store(b, ctx, 80, nir_u2u32(b, nir_ushr_imm(b, wide(b, a[0], 0), 6)));
  for (unsigned i = 0; i < 3; i++) store(b, ctx, 84 + 4 * i, a[i + 3]);
  store(b, ctx, 96, a[10]);
  store(b, ctx, 104, extent);
  for (unsigned off = 120; off < 184; off += 8)
    store(b, ctx, off, nir_imm_int64(b, 0));
  /* Last C store and its runtime model annotation are a single ordered
   * binding. The loader attaches the annotation to this store's PC. */
  nir_vsim_abi_publish(b, ctx, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                       a[8], a[9], priv, a[10]);
  nir_vsim_abi_fence(b, .base = 0);
}
static nir_def *record(nir_builder *b, nir_def *ctx, nir_def *reason,
                       nir_def **selector) {
  nir_def *miss = nir_ieq_imm(b, reason, ABI_FINAL_MISS);
  nir_def *final = nir_ieq_imm(b, reason, ABI_FINAL_HIT);
  nir_def *candidate =
      nir_bcsel(b, final, nir_imm_int64(b, 144), nir_imm_int64(b, 400));
  nir_def *hit = nir_iadd(b, ctx, candidate);
  nir_def *index =
      nir_iadd(b, word(b, hit, 12), nir_iand_imm(b, word(b, ctx, 84), 15));
  index = nir_iadd(
      b, index,
      nir_imul(b, word(b, hit, 0), nir_iand_imm(b, word(b, ctx, 88), 15)));
  index = nir_bcsel(b, miss, word(b, ctx, 92), index);
  if (selector) *selector = index;
  nir_def *table =
      nir_iadd(b, input(b, ABI_LAUNCH, 64),
               nir_bcsel(b, miss, nir_imm_int64(b, 16), nir_imm_int64(b, 0)));
  return nir_iadd(b, wide(b, table, 0),
                  nir_imul(b, nir_u2u64(b, index), wide(b, table, 8)));
}
/* Copy the winning candidate into C; direct Any-Hit and Report use distinct
 * effect bits and attribute representations. */
static void commit(nir_builder *b, nir_def *ctx, nir_def *effect,
                   bool procedural) {
  nir_def *control = word(b, ctx, 128);
  nir_def *dist = procedural ? input(b, ABI_REPORT_T, 32) : word(b, ctx, 392);
  nir_def *wins = nir_iand(
      b, nir_ine_imm(b, nir_iand_imm(b, effect, procedural ? 2 : 1), 0),
      nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, control, 1), 0),
              nir_flt(b, dist, word(b, ctx, 136))));
  nir_push_if(b, wins);
  store(b, ctx, 128, nir_imm_int(b, procedural ? 3 : 7));
  store(b, ctx, 132,
        procedural
            ? nir_iand_imm(b, input(b, ABI_REPORT_KIND, 32), 255)
            : nir_iand_imm(b, nir_ushr_imm(b, word(b, ctx, 428), 16), 255));
  store(b, ctx, 136, dist);
  for (unsigned i = 0; i < 7; i++)
    store(b, ctx, 140 + 4 * i, word(b, ctx, 396 + 4 * i));
  for (unsigned i = 0; i < 4; i++)
    store(b, ctx, 168 + 4 * i,
          !procedural && i < 2 ? word(b, ctx, 432 + 4 * i) : nir_imm_int(b, 0));
  store(b, ctx, 184, nir_imm_int(b, procedural ? 2 : 0x01010201));
  store(b, ctx, 188, nir_iand_imm(b, nir_ushr_imm(b, word(b, ctx, 424), 8), 1));
  nir_pop_if(b, NULL);
  control = nir_ior(b, nir_iand_imm(b, word(b, ctx, 128), 7),
                    nir_ishl_imm(b, nir_b2i32(b, wins), 3));
  store(b, ctx, 128, nir_ior(b, control, nir_ishl_imm(b, effect, 4)));
}

static void invoke(nir_builder *b, const abi_pipeline *p, unsigned role,
                   nir_def *id, nir_def *ctx, nir_def *payload, nir_def *t,
                   nir_def *kind, nir_def *index) {
  static const unsigned stages[] = {0, 2048, 1024, 512, 4096, 512, 8192};
  /* A stage ID selects exactly one target per lane. Keep later comparisons
   * in the unmatched path so their operands are not live across a CALL. */
  unsigned branches = 0;
  nir_def *depth = input(b, ABI_DEPTH, 32);
  if (role <= ABI_INTERSECT) depth = nir_iadd_imm(b, depth, 1);
  if (role == ABI_REPORT_ANY) state(b, ABI_CALL_DECISION, nir_imm_int(b, 2));
  for (unsigned i = 0; i < p->count; i++) {
    if (p->stage[i] != stages[role]) continue;
    nir_if *selected = nir_push_if(b, nir_ieq_imm(b, id, p->id[i]));
    nir_vsim_abi_call(b, ctx, payload, t, kind, depth,
                      p->record_index ? index : nir_imm_int(b, 0), .base = role,
                      .range = p->id[i]);
    nir_push_else(b, selected);
    branches++;
  }
  /* Only the empty SBT sentinel is valid after all direct targets missed.
   * Report keeps its default decision and an empty Callable does nothing. */
  nir_vsim_abi_trap(b, nir_b2i32(b, nir_ine_imm(b, id, UINT32_MAX)));
  if (role <= ABI_INTERSECT) {
    nir_push_if(b, nir_ieq_imm(b, id, UINT32_MAX));
    nir_vsim_abi_call(b, ctx, payload, t, kind, depth,
                      p->record_index ? index : nir_imm_int(b, 0), .base = role,
                      .range = UINT32_MAX);
    nir_pop_if(b, NULL);
  }
  for (unsigned i = 0; i < branches; i++) nir_pop_if(b, NULL);
}
static void trace(nir_builder *b, nir_intrinsic_instr *in,
                  const abi_pipeline *p, int extent) {
  unsigned site = nir_intrinsic_call_idx(in),
           frame = nir_intrinsic_stack_size(in);
  nir_def *ctx = child_context(b), *zero = nir_imm_int(b, 0),
          *payload = in->src[10].ssa;
  /* Opaque per-lane binding token in the traversal request ABI.
   * Private139 is owned by the RT unit. */
  nir_def *priv = nir_u2u64(
      b, nir_iadd_imm(b, nir_imul_imm(b, input(b, ABI_LANE, 32), 352), 4096));
  nir_def *bytes = extent < 0 ? word(b, input(b, ABI_CONTEXT, 64), 104)
                              : nir_imm_int(b, extent);
  publish(b, in, ctx, priv, bytes);
  nir_vsim_abi_frame(b, .call_idx = site, .stack_size = frame, .base = 0);
  nir_push_loop(b);
  nir_def *result = nir_vsim_abi_traverse(b, ctx, priv, .call_idx = site),
          *reason = nir_iand_imm(b, result, 255);
  nir_break_if(b, nir_ior(b, nir_ieq_imm(b, reason, 0),
                          nir_ult(b, nir_imm_int(b, 4), reason)));
  nir_def *selector = NULL;
  nir_def *rec = record(b, ctx, reason, &selector);
  nir_def *offset =
      nir_bcsel(b, nir_ieq_imm(b, reason, ABI_ANY), nir_imm_int(b, 8),
                nir_bcsel(b, nir_ieq_imm(b, reason, ABI_INTERSECT),
                          nir_imm_int(b, 4), zero));
  nir_def *id = word(b, nir_iadd(b, rec, nir_u2u64(b, offset)), 0);
  nir_def *final_id = word(b, rec, 0);
  /* A traversal can finish directly or after resuming Any-Hit. Skip
   * Closest-Hit on both paths without suppressing a Miss or callback. */
  nir_def *skip_hit = nir_ine_imm(b, nir_iand_imm(b, in->src[1].ssa, 8), 0);
  id = nir_bcsel(b, nir_iand(b, nir_ieq_imm(b, reason, ABI_FINAL_HIT), skip_hit),
                 nir_imm_int(b, UINT32_MAX), id);
  nir_vsim_abi_selection(b, reason, selector, id, nir_ushr_imm(b, offset, 2),
                         rec, final_id, .call_idx = site);
  for (unsigned r = 1; r <= 4; r++) {
    nir_push_if(b, nir_ieq_imm(b, reason, r));
    nir_def *saved[16], *prior = NULL, *attr = NULL;
    if (r == ABI_ANY && p->attr_bytes) {
      attr = attribute(b, p->attr_bytes);
      prior =
          nir_iand(b, nir_ine_imm(b, nir_iand_imm(b, word(b, ctx, 128), 1), 0),
                   nir_ieq_imm(b, nir_iand_imm(b, word(b, ctx, 184), 255), 2));
      for (unsigned w = 0; w < p->attr_bytes / 4; w++)
        saved[w] = word(b, attr, 4 * w);
    }
    invoke(b, p, r, id, ctx, payload, zero, zero, selector);
    if (prior) {
      nir_push_if(
          b,
          nir_iand(b, prior,
                   nir_ieq_imm(b, nir_iand_imm(b, word(b, ctx, 128), 16), 0)));
      for (unsigned w = 0; w < p->attr_bytes / 4; w++)
        store(b, attr, 4 * w, saved[w]);
      nir_pop_if(b, NULL);
    }
    nir_pop_if(b, NULL);
  }
  nir_def *callback =
      nir_ior(b, nir_ieq_imm(b, reason, 3), nir_ieq_imm(b, reason, 4));
  nir_def *term = nir_ine_imm(b, nir_iand_imm(b, word(b, ctx, 128), 64), 0);
  nir_push_if(b, nir_iand(b, callback, term));
  nir_def *final =
      nir_bcsel(b, skip_hit, nir_imm_int(b, UINT32_MAX), final_id);
  nir_vsim_abi_selection(b, nir_imm_int(b, 2), selector, final, zero, rec,
                         final_id, .call_idx = site);
  invoke(b, p, ABI_FINAL_HIT, final, ctx, payload, zero, zero, selector);
  nir_pop_if(b, NULL);
  nir_vsim_abi_fence(b, .base = 0);
  nir_def *again = nir_iand(
      b, callback,
      nir_iand(b, nir_inot(b, term),
               nir_ine_imm(b, nir_iand_imm(b, result, 0x80000000), 0)));
  nir_break_if(b, nir_inot(b, again));
  nir_pop_loop(b, NULL);
  nir_vsim_abi_release(b, ctx);
  nir_vsim_abi_frame(b, .call_idx = site, .stack_size = frame, .base = 1);
  nir_vsim_abi_resume(b, .call_idx = site);
}
static void restore_attributes(nir_builder *b, nir_def *attr, unsigned bytes) {
  nir_push_if(b, nir_ine_imm(b, input(b, ABI_COMMITTED, 32), 0));
  for (unsigned w = 0; w < bytes / 4; w++)
    store(b, attr, 4 * w, input(b, ABI_SAVED_ATTR + w, 32));
  nir_pop_if(b, NULL);
}
static void report(nir_builder *b, nir_intrinsic_instr *in,
                   const abi_pipeline *p) {
  nir_def *ctx = input(b, ABI_CONTEXT, 64), *attr = attribute(b, p->attr_bytes);
  nir_def *t = in->src[0].ssa, *kind = in->src[1].ssa;
  unsigned site = nir_intrinsic_call_idx(in),
           frame = nir_intrinsic_stack_size(in);
  state(b, ABI_REPORT_RESULT, nir_imm_int(b, 0));
  nir_def *valid = nir_ult_imm(b, nir_iand_imm(b, t, 0x7f800000), 0x7f800000);
  valid = nir_iand(b, valid, nir_fge(b, t, word(b, ctx, 56)));
  valid = nir_iand(b, valid, nir_fge(b, input(b, ABI_REPORT_BOUND, 32), t));
  valid = nir_iand(b, valid, nir_ieq_imm(b, input(b, ABI_TERMINATED, 32), 0));
  nir_push_if(b, valid);
  nir_def *saved[16];
  for (unsigned w = 0; w < p->attr_bytes / 4; w++)
    saved[w] = word(b, attr, 4 * w);
  nir_def *selector = NULL;
  nir_def *id = word(b, record(b, ctx, nir_imm_int(b, ABI_INTERSECT), &selector), 8);
  nir_vsim_abi_frame(b, .call_idx = site, .stack_size = frame, .base = 2);
  invoke(b, p, ABI_REPORT_ANY, id, ctx, input(b, ABI_PAYLOAD, 64), t, kind, selector);
  nir_vsim_abi_frame(b, .call_idx = site, .stack_size = frame, .base = 3);
  nir_def *decision = input(b, ABI_CALL_DECISION, 32);
  nir_push_if(b, nir_ine_imm(b, decision, 3));
  nir_def *term = nir_ieq_imm(b, decision, 5);
  state(b, ABI_TERMINATED, nir_b2i32(b, term));
  state(b, ABI_EFFECT,
        nir_bcsel(b, term, nir_imm_int(b, 6), nir_imm_int(b, 2)));
  state(b, ABI_REPORT_T, t);
  state(b, ABI_REPORT_BOUND, t);
  state(b, ABI_REPORT_KIND, kind);
  state(b, ABI_REPORT_RESULT, nir_imm_int(b, 1));
  state(b, ABI_COMMITTED, nir_imm_int(b, 1));
  for (unsigned w = 0; w < p->attr_bytes / 4; w++)
    state(b, ABI_SAVED_ATTR + w, saved[w]);
  nir_pop_if(b, NULL);
  nir_pop_if(b, NULL);
  restore_attributes(b, attr, p->attr_bytes);
  nir_vsim_abi_resume(b, .call_idx = site);
}
static void callable(nir_builder *b, nir_intrinsic_instr *in,
                     const abi_pipeline *p) {
  nir_def *launch = input(b, ABI_LAUNCH, 64), *zero = nir_imm_int(b, 0);
  nir_def *rec =
      nir_iadd(b, wide(b, launch, 32),
               nir_imul(b, wide(b, launch, 40), nir_u2u64(b, in->src[0].ssa)));
  nir_def *id = word(b, rec, 0);
  unsigned site = nir_intrinsic_call_idx(in),
           frame = nir_intrinsic_stack_size(in);
  nir_vsim_abi_frame(b, .call_idx = site, .stack_size = frame, .base = 4);
  /* The ICD validates all Callable handles and translates a Vulkan null
   * group to UINT32_MAX before the SM fetch. ID zero is a real stage.
   * invoke() accepts that sentinel without emitting a Callable edge. */
  invoke(b, p, ABI_CALLABLE, id, input(b, ABI_CONTEXT, 64), in->src[1].ssa,
         zero, zero, in->src[0].ssa);
  nir_vsim_abi_frame(b, .call_idx = site, .stack_size = frame, .base = 5);
  nir_vsim_abi_resume(b, .call_idx = site);
}

void vsim_nir_shader_abi(nir_shader *nir, const abi_pipeline *p) {
  gl_shader_stage st = nir->info.stage;
  nir_function_impl *impl = nir_shader_get_entrypoint(nir);
  nir_builder b = nir_builder_at(nir_before_impl(impl));
  nir_def *ctx = NULL, *attr = NULL;
  if (st == MESA_SHADER_ANY_HIT || st == MESA_SHADER_INTERSECTION ||
      st == MESA_SHADER_CLOSEST_HIT) {
    ctx = input(&b, ABI_CONTEXT, 64);
    attr = attribute(&b, p->attr_bytes);
  }
  if (st == MESA_SHADER_ANY_HIT || st == MESA_SHADER_CLOSEST_HIT) {
    bool any = st == MESA_SHADER_ANY_HIT;
    nir_def *count =
        any ? nir_bcsel(&b, nir_ieq_imm(&b, word(&b, ctx, 384), 1),
                        nir_imm_int(&b, 2), nir_imm_int(&b, 0))
            : nir_iand_imm(&b, nir_ushr_imm(&b, word(&b, ctx, 184), 8), 255);
    nir_def *import = nir_ine_imm(&b, count, 0);
    if (any)
      import = nir_iand(&b, import,
                        nir_ieq_imm(&b, input(&b, ABI_REPORT_MODE, 32), 0));
    nir_push_if(&b, import);
    for (unsigned w = 0; w < p->attr_bytes / 4; w++) {
      nir_def *v = nir_imm_int(&b, 0);
      if (w < (any ? 2 : 4))
        v = nir_bcsel(&b, nir_ult(&b, nir_imm_int(&b, w), count),
                      word(&b, ctx, (any ? 432 : 168) + 4 * w), v);
      store(&b, attr, 4 * w, v);
    }
    nir_pop_if(&b, NULL);
  }
  if (st == MESA_SHADER_INTERSECTION) {
    state(&b, ABI_EFFECT, nir_imm_int(&b, 0));
    state(&b, ABI_REPORT_T, nir_imm_int(&b, 0));
    state(&b, ABI_REPORT_KIND, nir_imm_int(&b, 0));
    state(&b, ABI_TERMINATED, nir_imm_int(&b, 0));
    state(&b, ABI_REPORT_BOUND, word(&b, ctx, 240));
    nir_def *prior = nir_iand(
        &b, nir_ine_imm(&b, nir_iand_imm(&b, word(&b, ctx, 128), 1), 0),
        nir_ieq_imm(&b, nir_iand_imm(&b, word(&b, ctx, 184), 255), 2));
    state(&b, ABI_COMMITTED, nir_b2i32(&b, prior));
    for (unsigned w = 0; w < p->attr_bytes / 4; w++)
      state(&b, ABI_SAVED_ATTR + w, word(&b, attr, 4 * w));
  }
  if (st == MESA_SHADER_ANY_HIT) state(&b, ABI_EFFECT, nir_imm_int(&b, 1));
  if (st == MESA_SHADER_ANY_HIT || st == MESA_SHADER_INTERSECTION) {
    struct util_dynarray ends;
    util_dynarray_init(&ends, NULL);
    nir_foreach_block(bl, impl) {
      if (bl->successors[0] == impl->end_block)
        util_dynarray_append(&ends, nir_block *, bl);
    }
    util_dynarray_foreach(&ends, nir_block *, bl) {
      b.cursor = nir_after_block_before_jump(*bl);
      nir_def *effect = input(&b, ABI_EFFECT, 32);
      if (st == MESA_SHADER_ANY_HIT) {
        nir_push_if(&b, nir_ieq_imm(&b, input(&b, ABI_REPORT_MODE, 32), 0));
        commit(&b, input(&b, ABI_CONTEXT, 64), effect, false);
        nir_push_else(&b, NULL);
        nir_def *decision = nir_bcsel(&b, nir_ieq_imm(&b, effect, 0),
                                      nir_imm_int(&b, 3), nir_imm_int(&b, 2));
        state(&b, ABI_CALL_DECISION,
              nir_bcsel(&b, nir_ieq_imm(&b, effect, 5), nir_imm_int(&b, 5),
                        decision));
        nir_pop_if(&b, NULL);
      } else {
        commit(&b, input(&b, ABI_CONTEXT, 64), effect, true);
        restore_attributes(&b, attribute(&b, p->attr_bytes), p->attr_bytes);
      }
    }
    util_dynarray_fini(&ends);
  }
  nir_progress(true, impl, nir_metadata_none);
}

bool vsim_nir_lower_abi_part(nir_shader *nir, const abi_pipeline *p,
                             const vsim_rt_interface *iface) {
  nir_function_impl *impl = nir_shader_get_entrypoint(nir);
  struct util_dynarray ops;
  util_dynarray_init(&ops, NULL);
  nir_foreach_block(block, impl) {
    nir_foreach_instr(i, block) {
      if (i->type == nir_instr_type_intrinsic)
        util_dynarray_append(&ops, nir_intrinsic_instr *,
                             nir_instr_as_intrinsic(i));
    }
  }
  nir_builder b = nir_builder_create(impl);
  util_dynarray_foreach(&ops, nir_intrinsic_instr *, ip) {
    nir_intrinsic_instr *in = *ip;
    b.cursor = nir_before_instr(&in->instr);
    nir_def *v = NULL;
    switch (in->intrinsic) {
      case nir_intrinsic_vsim_rt_trace: {
        unsigned site = nir_intrinsic_call_idx(in);
        if (site >= iface->call_count) {
          util_dynarray_fini(&ops);
          return false;
        }
        trace(&b, in, p, iface->payload_extent[site]);
        break;
      }
      case nir_intrinsic_vsim_rt_report:
        report(&b, in, p);
        break;
      case nir_intrinsic_vsim_rt_callable:
        callable(&b, in, p);
        break;
      case nir_intrinsic_vsim_report_result:
        v = input(&b, ABI_REPORT_RESULT, 32);
        break;
      case nir_intrinsic_vsim_incoming_payload:
        v = input(&b, ABI_PAYLOAD, 64);
        break;
      case nir_intrinsic_vsim_hit_attr_base:
        v = attribute(&b, p->attr_bytes);
        break;
      case nir_intrinsic_load_shader_record_ptr: {
        /* The Local input belongs to this activation, including after
         * ExecuteCallable/TraceRay. Only RayGen needs a descriptor for
         * its SBT base. The other three tables are already in launch. */
        if (!iface->record_bytes) return false;
        gl_shader_stage st = nir->info.stage;
        if (st == MESA_SHADER_RAYGEN) {
          nir_def *table = input(&b, ABI_DESCRIPTOR, 64);
          v = wide(&b, wide(&b, table, VSIM_RAYGEN_SLOT * 8), 0);
        } else {
          unsigned off = st == MESA_SHADER_MISS ? 16 :
                         st == MESA_SHADER_CALLABLE ? 32 : 0;
          nir_def *launch = input(&b, ABI_LAUNCH, 64);
          nir_def *index = nir_u2u64(&b, input(&b, ABI_RECORD_INDEX, 32));
          v = nir_iadd(&b, wide(&b, launch, off),
                       nir_imul(&b, index, wide(&b, launch, off + 8)));
        }
        v = nir_iadd_imm(&b, v, 32);
        break;
      }
      case nir_intrinsic_load_instance_id:
        /* Context480 keeps the TLAS ordinal immediately before the
         * application custom index. Callbacks read the current candidate. */
        v = word(&b, input(&b, ABI_CONTEXT, 64),
                 nir->info.stage == MESA_SHADER_CLOSEST_HIT ? 148 : 404);
        break;
      case nir_intrinsic_vsim_payload_base:
        v = object_addr(&b, nir_intrinsic_base(in), nir_intrinsic_range(in));
        break;
      case nir_intrinsic_ignore_ray_intersection:
        state(&b, ABI_EFFECT, nir_imm_int(&b, 0));
        break;
      case nir_intrinsic_terminate_ray:
        state(&b, ABI_EFFECT, nir_imm_int(&b, 5));
        break;
      default:
        continue;
    }
    if (v) nir_def_rewrite_uses(&in->def, v);
    nir_instr_remove(&in->instr);
  }
  util_dynarray_fini(&ops);
  nir_progress(true, impl, nir_metadata_none);
  nir_validate_shader(nir, "resident RT ABI");
  return true;
}

nir_shader *vsim_nir_null_shader(const nir_shader_compiler_options *options,
                                 bool procedural) {
  nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                 "null RT target");
  nir_def *ctx = input(&b, ABI_CONTEXT, 64);
  if (procedural)
    store(&b, ctx, 128, nir_iand_imm(&b, word(&b, ctx, 128), 7));
  else
    commit(&b, ctx, nir_imm_int(&b, 1), false);
  return b.shader;
}
