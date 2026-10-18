#include "host_multi_sm_shadow.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <vector>

#include "icnt_wrapper.h"

namespace host_multi_sm_shadow {
namespace {

enum effect_kind {
  EFFECT_ICNT_FULL = 0,
  EFFECT_ICNT_PUSH,
  EFFECT_MEM_FETCH_UID,
  EFFECT_GLOBAL_INSTRUCTION_DELTA,
  EFFECT_GLOBAL_INSTRUCTION_LAST_UPDATE,
  EFFECT_NON_INSTRUCTION_PROGRESS,
  EFFECT_KIND_COUNT
};

struct effect_record {
  uint64_t cycle;
  unsigned cluster_order_rank;
  unsigned core_order_rank;
  unsigned sid;
  uint64_t local_sequence;
  effect_kind kind;
  uint64_t fields[5];
};

struct sm_context {
  sm_context()
      : active(false), cycle(0), cluster_order_rank(0), core_order_rank(0),
        sid(0), next_sequence(0) {}

  bool active;
  uint64_t cycle;
  unsigned cluster_order_rank;
  unsigned core_order_rank;
  unsigned sid;
  uint64_t next_sequence;
};

struct icnt_input_mirror {
  icnt_input_mirror() : free_units(0), unit_bytes(0) {}

  uint64_t free_units;
  unsigned unit_bytes;
};

struct recorder_state {
  recorder_state()
      : generation(0), tick_open(false), tick_cycle(0), ticks(0), sm_tasks(0),
        effects(0), coordinator_mem_fetch_uids(0), context_errors(0),
        order_errors(0), buffer_high_watermark(0),
        icnt_mirror_queries(0), icnt_mirror_pushes(0),
        icnt_mirror_decision_errors(0), icnt_mirror_state_errors(0),
        uid_sequence_errors(0), uid_sequence_initialized(false),
        next_expected_uid(0), digest(UINT64_C(14695981039346656037)),
        reports(0) {
    memset(effect_counts, 0, sizeof(effect_counts));
  }

  unsigned generation;
  bool tick_open;
  uint64_t tick_cycle;
  uint64_t ticks;
  uint64_t sm_tasks;
  uint64_t effects;
  uint64_t coordinator_mem_fetch_uids;
  uint64_t context_errors;
  uint64_t order_errors;
  uint64_t buffer_high_watermark;
  uint64_t icnt_mirror_queries;
  uint64_t icnt_mirror_pushes;
  uint64_t icnt_mirror_decision_errors;
  uint64_t icnt_mirror_state_errors;
  uint64_t uid_sequence_errors;
  bool uid_sequence_initialized;
  unsigned next_expected_uid;
  uint64_t effect_counts[EFFECT_KIND_COUNT];
  uint64_t digest;
  unsigned reports;
  std::vector<effect_record> tick_effects;
  std::vector<icnt_input_mirror> icnt_inputs;
};

recorder_state g_state;
thread_local sm_context g_context;

bool read_enabled_once() {
  const char *value = getenv("VULKAN_SIM_HOST_MULTI_SM_SHADOW_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

void mix_u64(uint64_t value) {
  for (unsigned i = 0; i < 8; ++i) {
    g_state.digest ^= value & UINT64_C(0xff);
    g_state.digest *= UINT64_C(1099511628211);
    value >>= 8;
  }
}

void mix_effect(const effect_record &effect) {
  mix_u64(effect.cycle);
  mix_u64(effect.cluster_order_rank);
  mix_u64(effect.core_order_rank);
  mix_u64(effect.sid);
  mix_u64(effect.local_sequence);
  mix_u64(static_cast<unsigned>(effect.kind));
  for (unsigned i = 0; i < 5; ++i) mix_u64(effect.fields[i]);
}

void record_sm_effect(effect_kind kind, uint64_t field0, uint64_t field1,
                      uint64_t field2, uint64_t field3, uint64_t field4) {
  if (!enabled()) return;
  if (!g_state.tick_open || !g_context.active ||
      g_context.cycle != g_state.tick_cycle) {
    g_state.context_errors++;
    return;
  }

  effect_record effect = {};
  effect.cycle = g_context.cycle;
  effect.cluster_order_rank = g_context.cluster_order_rank;
  effect.core_order_rank = g_context.core_order_rank;
  effect.sid = g_context.sid;
  effect.local_sequence = g_context.next_sequence++;
  effect.kind = kind;
  effect.fields[0] = field0;
  effect.fields[1] = field1;
  effect.fields[2] = field2;
  effect.fields[3] = field3;
  effect.fields[4] = field4;
  g_state.tick_effects.push_back(effect);
  g_state.effects++;
  g_state.effect_counts[kind]++;
  if (g_state.tick_effects.size() > g_state.buffer_high_watermark)
    g_state.buffer_high_watermark = g_state.tick_effects.size();
}

bool ordered_after(const effect_record &previous,
                   const effect_record &current) {
  if (previous.cluster_order_rank != current.cluster_order_rank)
    return previous.cluster_order_rank < current.cluster_order_rank;
  if (previous.core_order_rank != current.core_order_rank)
    return previous.core_order_rank < current.core_order_rank;
  return previous.local_sequence < current.local_sequence;
}

uint64_t icnt_units(unsigned packet_size, unsigned unit_bytes) {
  if (unit_bytes == 0) return 1;
  return packet_size / unit_bytes + ((packet_size % unit_bytes) ? 1 : 0);
}

}  // namespace

const bool g_enabled = read_enabled_once();

void reset() {
  if (!enabled()) return;
  const unsigned next_generation = g_state.generation + 1;
  g_state = recorder_state();
  g_state.generation = next_generation;
  g_context = sm_context();
}

void begin_core_tick(uint64_t cycle, unsigned cluster_count) {
  if (!enabled()) return;
  if (g_state.tick_open || g_context.active) g_state.context_errors++;
  g_state.tick_open = true;
  g_state.tick_cycle = cycle;
  g_state.tick_effects.clear();
  g_state.icnt_inputs.assign(cluster_count, icnt_input_mirror());
  for (unsigned cluster = 0; cluster < cluster_count; ++cluster) {
    unsigned free_units = 0;
    unsigned unit_bytes = 0;
    icnt_get_input_buffer_snapshot(cluster, &free_units, &unit_bytes);
    g_state.icnt_inputs[cluster].free_units = free_units;
    g_state.icnt_inputs[cluster].unit_bytes = unit_bytes;
  }
  g_state.ticks++;
}

void end_core_tick() {
  if (!enabled()) return;
  if (!g_state.tick_open || g_context.active) g_state.context_errors++;
  for (size_t i = 0; i < g_state.tick_effects.size(); ++i) {
    if (i != 0 && !ordered_after(g_state.tick_effects[i - 1],
                                 g_state.tick_effects[i]))
      g_state.order_errors++;
    mix_effect(g_state.tick_effects[i]);
  }
  for (unsigned cluster = 0; cluster < g_state.icnt_inputs.size(); ++cluster) {
    unsigned free_units = 0;
    unsigned unit_bytes = 0;
    icnt_get_input_buffer_snapshot(cluster, &free_units, &unit_bytes);
    if (g_state.icnt_inputs[cluster].free_units != free_units ||
        g_state.icnt_inputs[cluster].unit_bytes != unit_bytes)
      g_state.icnt_mirror_state_errors++;
  }
  g_state.tick_effects.clear();
  g_state.icnt_inputs.clear();
  g_state.tick_open = false;
}

void begin_sm(unsigned cluster_order_rank, unsigned core_order_rank,
              unsigned sid) {
  if (!enabled()) return;
  if (!g_state.tick_open || g_context.active) g_state.context_errors++;
  g_context.active = true;
  g_context.cycle = g_state.tick_cycle;
  g_context.cluster_order_rank = cluster_order_rank;
  g_context.core_order_rank = core_order_rank;
  g_context.sid = sid;
  g_context.next_sequence = 0;
  g_state.sm_tasks++;
}

void end_sm() {
  if (!enabled()) return;
  if (!g_context.active) g_state.context_errors++;
  g_context = sm_context();
}

void record_icnt_full(unsigned request_size, bool write, bool full) {
  if (enabled()) {
    g_state.icnt_mirror_queries++;
    if (!g_context.active ||
        g_context.cluster_order_rank >= g_state.icnt_inputs.size()) {
      g_state.icnt_mirror_state_errors++;
    } else {
      const icnt_input_mirror &mirror =
          g_state.icnt_inputs[g_context.cluster_order_rank];
      const bool predicted_full =
          icnt_units(request_size, mirror.unit_bytes) > mirror.free_units;
      if (predicted_full != full) g_state.icnt_mirror_decision_errors++;
    }
  }
  record_sm_effect(EFFECT_ICNT_FULL, request_size, write ? 1u : 0u,
                   full ? 1u : 0u, 0, 0);
}

void record_icnt_push(unsigned request_uid, unsigned access_type,
                      unsigned destination, unsigned packet_size,
                      uint64_t address) {
  if (enabled()) {
    g_state.icnt_mirror_pushes++;
    if (!g_context.active ||
        g_context.cluster_order_rank >= g_state.icnt_inputs.size()) {
      g_state.icnt_mirror_state_errors++;
    } else {
      icnt_input_mirror &mirror =
          g_state.icnt_inputs[g_context.cluster_order_rank];
      const uint64_t units = icnt_units(packet_size, mirror.unit_bytes);
      if (units > mirror.free_units)
        g_state.icnt_mirror_state_errors++;
      else
        mirror.free_units -= units;
    }
  }
  record_sm_effect(EFFECT_ICNT_PUSH, request_uid, access_type, destination,
                   packet_size, address);
}

void record_mem_fetch_uid(unsigned request_uid, unsigned sid, unsigned wid,
                          unsigned access_type, uint64_t address) {
  if (!enabled()) return;
  if (g_state.uid_sequence_initialized &&
      request_uid != g_state.next_expected_uid)
    g_state.uid_sequence_errors++;
  g_state.uid_sequence_initialized = true;
  g_state.next_expected_uid = request_uid + 1;
  if (g_state.tick_open && g_context.active) {
    record_sm_effect(EFFECT_MEM_FETCH_UID, request_uid, sid, wid, access_type,
                     address);
    return;
  }

  // Memory-system and setup allocations are coordinator-owned in the target
  // protocol. Retain them in the digest without pretending they are SM work.
  effect_record effect = {};
  effect.cycle = g_state.tick_open ? g_state.tick_cycle : 0;
  effect.cluster_order_rank = ~0u;
  effect.core_order_rank = ~0u;
  effect.sid = sid;
  effect.local_sequence = g_state.coordinator_mem_fetch_uids;
  effect.kind = EFFECT_MEM_FETCH_UID;
  effect.fields[0] = request_uid;
  effect.fields[1] = sid;
  effect.fields[2] = wid;
  effect.fields[3] = access_type;
  effect.fields[4] = address;
  mix_effect(effect);
  g_state.effects++;
  g_state.effect_counts[EFFECT_MEM_FETCH_UID]++;
  g_state.coordinator_mem_fetch_uids++;
}

void record_global_instruction_delta(unsigned sid, unsigned active_count) {
  record_sm_effect(EFFECT_GLOBAL_INSTRUCTION_DELTA, sid, active_count, 0, 0,
                   0);
}

void record_global_instruction_last_update(unsigned sid) {
  record_sm_effect(EFFECT_GLOBAL_INSTRUCTION_LAST_UPDATE, sid, 0, 0, 0, 0);
}

void record_non_instruction_progress(unsigned sid) {
  record_sm_effect(EFFECT_NON_INSTRUCTION_PROGRESS, sid, 1, 0, 0, 0);
}

void report(FILE *output) {
  if (!enabled() || output == NULL) return;
  if (g_state.tick_open || g_context.active) g_state.context_errors++;
  g_state.reports++;
  fprintf(output,
          "VULKAN_SIM_HOST_MULTI_SM_SHADOW schema=1 mode=observe_only "
          "generation=%u report=%u ticks=%" PRIu64 " sm_tasks=%" PRIu64
          " effects=%" PRIu64 " icnt_full=%" PRIu64
          " icnt_push=%" PRIu64 " mem_fetch_uid=%" PRIu64
          " global_instruction_delta=%" PRIu64
          " global_instruction_last_update=%" PRIu64
          " non_instruction_progress=%" PRIu64
          " coordinator_mem_fetch_uid=%" PRIu64
          " icnt_mirror_queries=%" PRIu64
          " icnt_mirror_pushes=%" PRIu64
          " icnt_mirror_decision_errors=%" PRIu64
          " icnt_mirror_state_errors=%" PRIu64
          " uid_sequence_errors=%" PRIu64
          " buffer_high_watermark=%" PRIu64 " context_errors=%" PRIu64
          " order_errors=%" PRIu64 " digest=0x%016" PRIx64 "\n",
          g_state.generation, g_state.reports, g_state.ticks,
          g_state.sm_tasks, g_state.effects,
          g_state.effect_counts[EFFECT_ICNT_FULL],
          g_state.effect_counts[EFFECT_ICNT_PUSH],
          g_state.effect_counts[EFFECT_MEM_FETCH_UID],
          g_state.effect_counts[EFFECT_GLOBAL_INSTRUCTION_DELTA],
          g_state.effect_counts[EFFECT_GLOBAL_INSTRUCTION_LAST_UPDATE],
          g_state.effect_counts[EFFECT_NON_INSTRUCTION_PROGRESS],
          g_state.coordinator_mem_fetch_uids, g_state.icnt_mirror_queries,
          g_state.icnt_mirror_pushes, g_state.icnt_mirror_decision_errors,
          g_state.icnt_mirror_state_errors, g_state.uid_sequence_errors,
          g_state.buffer_high_watermark,
          g_state.context_errors, g_state.order_errors, g_state.digest);
}

}  // namespace host_multi_sm_shadow
