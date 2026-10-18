#include "host_sim_profile.h"

#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include <algorithm>
#include <vector>

namespace host_sim_profile {
namespace {

struct counter {
  counter() : calls(0), total_ns(0), min_ns(0), max_ns(0) {}

  void add(uint64_t elapsed_ns) {
    calls++;
    total_ns += elapsed_ns;
    if (calls == 1 || elapsed_ns < min_ns) min_ns = elapsed_ns;
    if (elapsed_ns > max_ns) max_ns = elapsed_ns;
  }

  uint64_t calls;
  uint64_t total_ns;
  uint64_t min_ns;
  uint64_t max_ns;
};

struct dual_counter {
  dual_counter() : calls(0), cpu_ns(0), wall_ns(0), min_wall_ns(0),
                   max_wall_ns(0) {}

  void add(uint64_t elapsed_cpu_ns, uint64_t elapsed_wall_ns,
           uint64_t added_calls = 1) {
    if (added_calls == 0) return;
    // A coordinator substage may batch many modeled calls into one timed
    // interval.  Its total and modeled-call count remain exact, but that
    // interval cannot provide a meaningful per-call minimum or maximum.
    if (added_calls == 1) {
      if (calls == 0 || elapsed_wall_ns < min_wall_ns)
        min_wall_ns = elapsed_wall_ns;
      if (elapsed_wall_ns > max_wall_ns) max_wall_ns = elapsed_wall_ns;
    }
    calls += added_calls;
    cpu_ns += elapsed_cpu_ns;
    wall_ns += elapsed_wall_ns;
  }

  uint64_t calls;
  uint64_t cpu_ns;
  uint64_t wall_ns;
  uint64_t min_wall_ns;
  uint64_t max_wall_ns;
};

struct window_sm_counter {
  window_sm_counter() : logical_cycles(0), active_calls(0) {
    for (unsigned i = 0; i < SAMPLE_SCOPE_COUNT; ++i) scope_samples[i] = 0;
  }
  uint64_t logical_cycles;
  uint64_t scope_samples[SAMPLE_SCOPE_COUNT];
  counter worker[WINDOW_WORKER_STAGE_COUNT];
  counter scan;
  uint64_t active_calls;
  counter shader[SHADER_STAGE_COUNT];
  counter rt[RT_STAGE_COUNT];
  counter replay[REPLAY_STAGE_COUNT];
  counter rt_detail[RT_DETAIL_STAGE_COUNT];
  counter replay_consume[REPLAY_CONSUME_STAGE_COUNT];
  counter replay_component_progress[REPLAY_COMPONENT_COUNT];
  counter replay_component_no_progress[REPLAY_COMPONENT_COUNT];
};

struct shared_layer_item_counter {
  shared_layer_item_counter()
      : sampled_calls(0), cpu_ns(0), active_calls(0), work_units(0) {}
  uint64_t sampled_calls;
  uint64_t cpu_ns;
  uint64_t active_calls;
  uint64_t work_units;
};

struct shared_layer_group_counter {
  shared_layer_group_counter()
      : events(0), sampled_events(0), workers(0), sampled_item_cpu_ns(0),
        sampled_event_cpu_ns(0), sampled_critical_cpu_ns(0),
        sampled_lpt_cpu_ns(0), sample_open(false) {}

  void clear(unsigned items) {
    events = 0;
    sampled_events = 0;
    workers = 0;
    sampled_item_cpu_ns = 0;
    sampled_event_cpu_ns = 0;
    sampled_critical_cpu_ns = 0;
    sampled_lpt_cpu_ns = 0;
    sample_open = false;
    item.assign(items, shared_layer_item_counter());
    current_duration_ns.assign(items, 0);
    current_recorded.assign(items, 0);
  }

  uint64_t events;
  uint64_t sampled_events;
  unsigned workers;
  uint64_t sampled_item_cpu_ns;
  uint64_t sampled_event_cpu_ns;
  uint64_t sampled_critical_cpu_ns;
  uint64_t sampled_lpt_cpu_ns;
  bool sample_open;
  std::vector<shared_layer_item_counter> item;
  std::vector<uint64_t> current_duration_ns;
  std::vector<unsigned char> current_recorded;
};

struct sm_counter {
  sm_counter() : active_calls(0) {}
  counter scan;
  uint64_t active_calls;
  counter shader[SHADER_STAGE_COUNT];
  counter rt[RT_STAGE_COUNT];
  counter replay[REPLAY_STAGE_COUNT];
  counter rt_detail[RT_DETAIL_STAGE_COUNT];
  counter replay_consume[REPLAY_CONSUME_STAGE_COUNT];
  counter replay_component_progress[REPLAY_COMPONENT_COUNT];
  counter replay_component_no_progress[REPLAY_COMPONENT_COUNT];
};

struct profile_state {
  profile_state()
      : generation(0), configured_sms(0), active_sm_samples(0),
        active_sm_sum(0), configured_sm_sum(0), cycle_calls_seen(0),
        current_sample_mask(0), window_fallback_cycles(0),
        window_accepted(0), window_logical_core_ticks(0),
        driver_first_wall_start_ns(0), driver_last_wall_end_ns(0),
        report_count(0) {
    for (unsigned i = 0; i < SAMPLE_SCOPE_COUNT; ++i) scope_samples[i] = 0;
  }

  void clear(unsigned sm_count, unsigned cluster_count,
             unsigned l2_partition_count, unsigned dram_channel_count) {
    generation++;
    configured_sms = sm_count;
    active_sm_samples = 0;
    active_sm_sum = 0;
    configured_sm_sum = 0;
    cycle_calls_seen = 0;
    current_sample_mask = 0;
    window_fallback_cycles = 0;
    window_accepted = 0;
    window_logical_core_ticks = 0;
    driver_first_wall_start_ns = 0;
    driver_last_wall_end_ns = 0;
    for (unsigned i = 0; i < SAMPLE_SCOPE_COUNT; ++i) scope_samples[i] = 0;
    report_count = 0;
    for (unsigned i = 0; i < CYCLE_STAGE_COUNT; ++i) cycle[i] = counter();
    driver_loop = counter();
    driver_loop_wall = counter();
    for (unsigned i = 0; i < WINDOW_STAGE_COUNT; ++i)
      window[i] = dual_counter();
    for (unsigned i = 0; i < WINDOW_COORDINATOR_SUBSTAGE_COUNT; ++i)
      window_coordinator[i] = dual_counter();
    shared_layer[SHARED_LAYER_DRAM].clear(dram_channel_count);
    shared_layer[SHARED_LAYER_L2].clear(l2_partition_count);
    shared_layer[SHARED_LAYER_ICNT_REPLY_SOURCE].clear(l2_partition_count);
    shared_layer[SHARED_LAYER_ICNT_REQUEST_SOURCE].clear(cluster_count);
    sms.assign(sm_count, sm_counter());
    window_sms.assign(sm_count, window_sm_counter());
    cluster_ingress.assign(cluster_count, counter());
    cluster_core.assign(cluster_count, counter());
    l2_partitions.assign(l2_partition_count, counter());
    dram_channels.assign(dram_channel_count, counter());
    active_sm_histogram.assign(sm_count + 1, 0);
  }

  unsigned generation;
  unsigned configured_sms;
  counter cycle[CYCLE_STAGE_COUNT];
  counter driver_loop;
  counter driver_loop_wall;
  dual_counter window[WINDOW_STAGE_COUNT];
  dual_counter window_coordinator[WINDOW_COORDINATOR_SUBSTAGE_COUNT];
  shared_layer_group_counter shared_layer[SHARED_LAYER_GROUP_COUNT];
  std::vector<sm_counter> sms;
  std::vector<window_sm_counter> window_sms;
  std::vector<counter> cluster_ingress;
  std::vector<counter> cluster_core;
  std::vector<counter> l2_partitions;
  std::vector<counter> dram_channels;
  std::vector<uint64_t> active_sm_histogram;
  uint64_t active_sm_samples;
  uint64_t active_sm_sum;
  uint64_t configured_sm_sum;
  uint64_t cycle_calls_seen;
  unsigned current_sample_mask;
  uint64_t window_fallback_cycles;
  uint64_t window_accepted;
  uint64_t window_logical_core_ticks;
  uint64_t driver_first_wall_start_ns;
  uint64_t driver_last_wall_end_ns;
  uint64_t scope_samples[SAMPLE_SCOPE_COUNT];
  unsigned report_count;
};

enum profile_mode { PROFILE_MODE_CYCLE = 0, PROFILE_MODE_WINDOW };

bool read_enabled_once() {
  const char *value = getenv("VULKAN_SIM_HOST_PROFILE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_shared_layer_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_SHARED_LAYER_PROFILE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

profile_mode read_mode_once(bool enabled) {
  const char *value = getenv("VULKAN_SIM_HOST_PROFILE_MODE");
  if (value == NULL || value[0] == '\0' || strcasecmp(value, "cycle") == 0)
    return PROFILE_MODE_CYCLE;
  if (strcasecmp(value, "window") == 0) return PROFILE_MODE_WINDOW;
  if (enabled) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_PROFILE_MODE must be cycle or window when "
            "VULKAN_SIM_HOST_PROFILE is enabled\n");
    abort();
  }
  return PROFILE_MODE_CYCLE;
}

unsigned read_sample_period_once() {
  const char *value = getenv("VULKAN_SIM_HOST_PROFILE_PERIOD");
  if (value == NULL || value[0] == '\0') return 256;
  char *end = NULL;
  const unsigned long parsed = strtoul(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0) return 256;
  if (parsed < SAMPLE_SCOPE_COUNT) return SAMPLE_SCOPE_COUNT;
  return parsed > 1000000UL ? 1000000U : static_cast<unsigned>(parsed);
}

const char *read_output_path_once() {
  const char *value = getenv("VULKAN_SIM_HOST_PROFILE_OUTPUT");
  return value == NULL || value[0] == '\0' ? NULL : value;
}

uint64_t sample_hash(uint64_t sequence) {
  uint64_t value = sequence + 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

const bool g_enabled = read_enabled_once();
const profile_mode g_mode = read_mode_once(g_enabled);
const unsigned g_sample_period = read_sample_period_once();
const char *const g_output_path = read_output_path_once();
const bool g_shared_layer_enabled = read_shared_layer_enabled_once();
const uint64_t g_shared_layer_sample_period = 4096;
profile_state g_state;

thread_local bool g_window_worker_context_valid = false;
thread_local unsigned g_window_worker_sid = 0;
thread_local unsigned g_window_worker_sample_mask = 0;

const char *cycle_stage_name(cycle_stage stage) {
  static const char *names[CYCLE_STAGE_COUNT] = {
      "total",         "clock_select", "core_ingress",
      "icnt_reply",    "dram",         "l2",
      "icnt_transfer", "core",         "detailed_observation"};
  return names[stage];
}

const char *shader_stage_name(shader_stage stage) {
  static const char *names[SHADER_STAGE_COUNT] = {
      "total",         "writeback", "execute",
      "read_operands", "issue",     "frontend",
      "rt_unit",       "ldst_unit", "other_unit"};
  return names[stage];
}

const char *rt_stage_name(rt_stage stage) {
  static const char *names[RT_STAGE_COUNT] = {
      "replay_prepare",     "replay_advance",   "replay_consume",
      "ingress_retire",     "request_state",    "response_writeback",
      "memory_schedule",    "completion"};
  return names[stage];
}

const char *replay_stage_name(replay_stage stage) {
  static const char *names[REPLAY_STAGE_COUNT] = {
      "scheduler_begin",   "base_tick",        "private139",
      "root_control",      "node",             "stacks",
      "instance",          "primitive",        "complex",
      "boundary_recovery", "runtime_writes",   "sideband",
      "pmu_finalize",      "node_order",       "node_service",
      "node_pmu",          "node_log",         "node_result_commit",
      "result_address",    "result_collect",   "result_arbitrate",
      "result_apply"};
  return names[stage];
}

const char *rt_detail_stage_name(rt_detail_stage stage) {
  static const char *names[RT_DETAIL_STAGE_COUNT] = {
      "node_accept",
      "instance_enter_accept",
      "instance_restore_accept",
      "primitive_accept",
      "complex_result",
      "native_accept",
      "context_ack_handler",
      "pds_ack_handler",
      "common_call",
      "common_body",
      "common_setup", "context_ack_offer", "pds_ack_offer"};
  return names[stage];
}

const char *replay_consume_stage_name(replay_consume_stage stage) {
  static const char *names[REPLAY_CONSUME_STAGE_COUNT] = {
      "setup",          "ready_accounting", "direct_offers",
      "queue_policy",   "queue_offers",     "deferred_accounting",
      "pmu",            "shared_offer",     "global_offer",
      "offer_accounting", "l1d_prepare",     "l1d_route",
      "l1d_frontend",   "l1d_backend",       "l1d_memfetch_prepare",
      "l1d_cache_access"};
  return names[stage];
}

const char *replay_component_name(replay_component component) {
  static const char *names[REPLAY_COMPONENT_COUNT] = {
      "private139", "root_control", "node", "instance",
      "primitive", "complex", "boundary_recovery", "runtime_writes"};
  return names[component];
}

const char *window_stage_name(window_stage stage) {
  static const char *names[WINDOW_STAGE_COUNT] = {
      "total", "pre", "worker_scheduler", "owner_commit", "post",
      "tail"};
  return names[stage];
}

const char *window_coordinator_substage_name(
    window_coordinator_substage stage) {
  static const char *names[WINDOW_COORDINATOR_SUBSTAGE_COUNT] = {
      "pre_owner_ingress",       "pre_icnt_reply", "pre_dram",
      "pre_l2",                  "pre_reply_transfer",
      "post_l2_ingress",         "post_request_transfer"};
  return names[stage];
}

const char *window_worker_stage_name(window_worker_stage stage) {
  static const char *names[WINDOW_WORKER_STAGE_COUNT] = {
      "ingress_local", "ingress_accept", "core"};
  return names[stage];
}

const char *shared_layer_group_name(shared_layer_group group) {
  static const char *names[SHARED_LAYER_GROUP_COUNT] = {
      "dram", "l2", "icnt_reply_source", "icnt_request_source"};
  return names[group];
}

void print_counter(FILE *output, const char *kind, const char *name,
                   int id, const counter &value, uint64_t scope_samples,
                   uint64_t denominator_ns, uint64_t cycle_calls_seen) {
  const long double estimated_ns =
      scope_samples == 0
          ? 0.0L
          : static_cast<long double>(value.total_ns) *
                static_cast<long double>(cycle_calls_seen) /
                static_cast<long double>(scope_samples);
  const double share = denominator_ns == 0
                           ? 0.0
                           : static_cast<double>(
                                 100.0L * estimated_ns /
                                 static_cast<long double>(denominator_ns));
  fprintf(output,
          "VULKAN_SIM_HOST_PROFILE kind=%s name=%s id=%d calls=%llu "
          "cpu_ns=%llu estimated_cpu_ns=%.0Lf min_ns=%llu max_ns=%llu "
          "share_total_pct=%.6f\n",
          kind, name, id, static_cast<unsigned long long>(value.calls),
          static_cast<unsigned long long>(value.total_ns),
          estimated_ns,
          static_cast<unsigned long long>(value.min_ns),
          static_cast<unsigned long long>(value.max_ns), share);
}

void print_dual_counter(FILE *output, const char *kind, const char *name,
                        const dual_counter &value,
                        uint64_t denominator_wall_ns) {
  const double share =
      denominator_wall_ns == 0
          ? 0.0
          : 100.0 * static_cast<double>(value.wall_ns) /
                static_cast<double>(denominator_wall_ns);
  fprintf(output,
          "VULKAN_SIM_HOST_PROFILE kind=%s name=%s calls=%llu cpu_ns=%llu "
          "wall_ns=%llu min_wall_ns=%llu max_wall_ns=%llu "
          "share_window_wall_pct=%.6f\n",
          kind, name, static_cast<unsigned long long>(value.calls),
          static_cast<unsigned long long>(value.cpu_ns),
          static_cast<unsigned long long>(value.wall_ns),
          static_cast<unsigned long long>(value.min_wall_ns),
          static_cast<unsigned long long>(value.max_wall_ns), share);
}

void print_window_counter(FILE *output, const char *kind, const char *name,
                          int id, const counter &value,
                          uint64_t scope_samples,
                          uint64_t logical_cycles) {
  const long double estimated_ns =
      scope_samples == 0
          ? 0.0L
          : static_cast<long double>(value.total_ns) *
                static_cast<long double>(logical_cycles) /
                static_cast<long double>(scope_samples);
  fprintf(output,
          "VULKAN_SIM_HOST_PROFILE kind=%s name=%s id=%d calls=%llu "
          "cpu_ns=%llu estimated_cpu_ns=%.0Lf logical_cycles=%llu "
          "scope_samples=%llu min_ns=%llu max_ns=%llu\n",
          kind, name, id, static_cast<unsigned long long>(value.calls),
          static_cast<unsigned long long>(value.total_ns), estimated_ns,
          static_cast<unsigned long long>(logical_cycles),
          static_cast<unsigned long long>(scope_samples),
          static_cast<unsigned long long>(value.min_ns),
          static_cast<unsigned long long>(value.max_ns));
}

}  // namespace

const bool rt_detail_gate = g_enabled && [] {
  const char *value = getenv("VULKAN_SIM_HOST_RT_DETAIL");
  return value != NULL && strcmp(value, "1") == 0;
}();
thread_local unsigned rt_detail_offer_depth = 0;

bool enabled() { return g_enabled; }

bool window_mode_enabled() {
  return g_enabled && g_mode == PROFILE_MODE_WINDOW;
}

bool causal_window_compatible() { return window_mode_enabled(); }

bool shared_layer_profile_enabled() { return g_shared_layer_enabled; }

bool begin_shared_layer_sample(shared_layer_group group) {
  if (!g_shared_layer_enabled) return false;
  assert(group < SHARED_LAYER_GROUP_COUNT);
  shared_layer_group_counter &value = g_state.shared_layer[group];
  assert(!value.sample_open);
  const bool sampled =
      (value.events++ % g_shared_layer_sample_period) == 0;
  if (!sampled) return false;
  value.sampled_events++;
  value.sample_open = true;
  std::fill(value.current_duration_ns.begin(),
            value.current_duration_ns.end(), 0);
  std::fill(value.current_recorded.begin(), value.current_recorded.end(), 0);
  return true;
}

void record_shared_layer_item(shared_layer_group group, unsigned id,
                              uint64_t elapsed_cpu_ns, bool active,
                              uint64_t work_units) {
  if (!g_shared_layer_enabled) return;
  assert(group < SHARED_LAYER_GROUP_COUNT);
  shared_layer_group_counter &value = g_state.shared_layer[group];
  assert(value.sample_open && id < value.item.size());
  assert(value.current_recorded[id] == 0);
  value.current_recorded[id] = 1;
  value.current_duration_ns[id] = elapsed_cpu_ns;
  shared_layer_item_counter &item = value.item[id];
  item.sampled_calls++;
  item.cpu_ns += elapsed_cpu_ns;
  if (active) item.active_calls++;
  item.work_units += work_units;
}

void end_shared_layer_sample(shared_layer_group group, unsigned workers,
                             uint64_t event_cpu_ns) {
  if (!g_shared_layer_enabled) return;
  assert(group < SHARED_LAYER_GROUP_COUNT && workers != 0);
  shared_layer_group_counter &value = g_state.shared_layer[group];
  assert(value.sample_open);
  for (unsigned id = 0; id < value.item.size(); ++id)
    assert(value.current_recorded[id] != 0);

  uint64_t serial_ns = 0;
  uint64_t critical_ns = 0;
  for (unsigned id = 0; id < value.current_duration_ns.size(); ++id) {
    serial_ns += value.current_duration_ns[id];
    critical_ns = std::max(critical_ns, value.current_duration_ns[id]);
  }
  const unsigned active_workers =
      std::min(workers,
               std::max(1u,
                        static_cast<unsigned>(value.current_duration_ns.size())));
  std::vector<uint64_t> sorted = value.current_duration_ns;
  std::sort(sorted.begin(), sorted.end(), std::greater<uint64_t>());
  std::vector<uint64_t> loads(active_workers, 0);
  for (size_t item = 0; item < sorted.size(); ++item) {
    const size_t target =
        std::min_element(loads.begin(), loads.end()) - loads.begin();
    loads[target] += sorted[item];
  }
  const uint64_t lpt_ns = *std::max_element(loads.begin(), loads.end());
  assert(critical_ns <= lpt_ns && lpt_ns <= serial_ns);
  value.workers = workers;
  value.sampled_item_cpu_ns += serial_ns;
  value.sampled_event_cpu_ns += event_cpu_ns;
  value.sampled_critical_cpu_ns += critical_ns;
  value.sampled_lpt_cpu_ns += lpt_ns;
  value.sample_open = false;
}

void begin_cycle() {
  if (!g_enabled) return;
  const uint64_t sequence = g_state.cycle_calls_seen++;
  g_state.current_sample_mask = 0;
  const unsigned bucket = sample_hash(sequence) % g_sample_period;
  if (bucket < SAMPLE_SCOPE_COUNT)
    g_state.current_sample_mask = 1U << bucket;
  for (unsigned scope = 0; scope < SAMPLE_SCOPE_COUNT; ++scope) {
    if (g_state.current_sample_mask & (1U << scope))
      g_state.scope_samples[scope]++;
  }
}

bool sample_scope_active(sample_scope scope) {
  if (!g_enabled) return false;
  const unsigned mask = g_window_worker_context_valid
                            ? g_window_worker_sample_mask
                            : g_state.current_sample_mask;
  return (mask & (1U << scope)) != 0;
}

uint64_t thread_cpu_time_ns() {
  struct timespec now;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) != 0) return 0;
  return static_cast<uint64_t>(now.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(now.tv_nsec);
}

uint64_t monotonic_time_ns() {
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
  return static_cast<uint64_t>(now.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(now.tv_nsec);
}

void record_window_fallback_cycle() {
  if (window_mode_enabled()) ++g_state.window_fallback_cycles;
}

void record_window_accept(unsigned logical_core_ticks) {
  if (!window_mode_enabled()) return;
  ++g_state.window_accepted;
  g_state.window_logical_core_ticks += logical_core_ticks;
}

void record_window_stage(window_stage stage, uint64_t elapsed_cpu_ns,
                         uint64_t elapsed_wall_ns) {
  if (!window_mode_enabled() || stage >= WINDOW_STAGE_COUNT) return;
  g_state.window[stage].add(elapsed_cpu_ns, elapsed_wall_ns);
}

void record_window_coordinator_substage(window_coordinator_substage stage,
                                        uint64_t calls,
                                        uint64_t elapsed_cpu_ns,
                                        uint64_t elapsed_wall_ns) {
  if (!window_mode_enabled() ||
      stage >= WINDOW_COORDINATOR_SUBSTAGE_COUNT)
    return;
  g_state.window_coordinator[stage].add(elapsed_cpu_ns, elapsed_wall_ns,
                                        calls);
}

void begin_window_worker_cycle(unsigned sid, uint64_t logical_cycle) {
  if (!window_mode_enabled()) return;
  assert(!g_window_worker_context_valid);
  assert(sid < g_state.window_sms.size());
  g_window_worker_context_valid = true;
  g_window_worker_sid = sid;
  g_window_worker_sample_mask = 0;
  // Stagger the scopes across owners while keeping the choice independent of
  // host scheduling and repeatable for a given (owner, logical cycle).
  const uint64_t sample_sequence =
      logical_cycle ^ (0x9e3779b97f4a7c15ULL * (sid + 1ULL));
  const unsigned bucket = sample_hash(sample_sequence) % g_sample_period;
  if (bucket < SAMPLE_SCOPE_COUNT)
    g_window_worker_sample_mask = 1U << bucket;
  window_sm_counter &sm = g_state.window_sms[sid];
  ++sm.logical_cycles;
  for (unsigned scope = 0; scope < SAMPLE_SCOPE_COUNT; ++scope) {
    if (g_window_worker_sample_mask & (1U << scope))
      ++sm.scope_samples[scope];
  }
}

void end_window_worker_cycle() {
  if (!window_mode_enabled()) return;
  assert(g_window_worker_context_valid);
  g_window_worker_context_valid = false;
  g_window_worker_sample_mask = 0;
}

void record_window_worker_stage(unsigned sid, window_worker_stage stage,
                                uint64_t elapsed_cpu_ns) {
  if (!window_mode_enabled() || !g_window_worker_context_valid ||
      sid >= g_state.window_sms.size() || stage >= WINDOW_WORKER_STAGE_COUNT)
    return;
  assert(sid == g_window_worker_sid);
  g_state.window_sms[sid].worker[stage].add(elapsed_cpu_ns);
}

void reset(unsigned sm_count, unsigned cluster_count,
           unsigned l2_partition_count, unsigned dram_channel_count) {
  if (g_shared_layer_enabled &&
      (!g_enabled || g_mode != PROFILE_MODE_WINDOW)) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_SHARED_LAYER_PROFILE requires "
            "VULKAN_SIM_HOST_PROFILE=1 and "
            "VULKAN_SIM_HOST_PROFILE_MODE=window\n");
    abort();
  }
  if (!g_enabled) return;
  if (g_output_path != NULL) {
    FILE *probe = fopen(g_output_path, "w");
    if (probe == NULL) {
      fprintf(stderr,
              "VULKAN_SIM_HOST_PROFILE_OUTPUT cannot open %s: %s\n",
              g_output_path, strerror(errno));
      abort();
    }
    fclose(probe);
  }
  g_state.clear(sm_count, cluster_count, l2_partition_count,
                dram_channel_count);
}

void record_cycle_stage(cycle_stage stage, uint64_t elapsed_ns) {
  g_state.cycle[stage].add(elapsed_ns);
}

void record_shader_stage(unsigned sid, shader_stage stage,
                         uint64_t elapsed_ns) {
  if (g_window_worker_context_valid) {
    assert(sid == g_window_worker_sid);
    if (sid < g_state.window_sms.size())
      g_state.window_sms[sid].shader[stage].add(elapsed_ns);
  } else if (sid < g_state.sms.size()) {
    g_state.sms[sid].shader[stage].add(elapsed_ns);
  }
}

void record_rt_stage(unsigned sid, rt_stage stage, uint64_t elapsed_ns) {
  if (g_window_worker_context_valid) {
    assert(sid == g_window_worker_sid);
    if (sid < g_state.window_sms.size())
      g_state.window_sms[sid].rt[stage].add(elapsed_ns);
  } else if (sid < g_state.sms.size()) {
    g_state.sms[sid].rt[stage].add(elapsed_ns);
  }
}

void record_replay_stage(unsigned sid, replay_stage stage,
                         uint64_t elapsed_ns) {
  if (g_window_worker_context_valid) {
    assert(sid == g_window_worker_sid);
    if (sid < g_state.window_sms.size())
      g_state.window_sms[sid].replay[stage].add(elapsed_ns);
  } else if (sid < g_state.sms.size())
    g_state.sms[sid].replay[stage].add(elapsed_ns);
}

void record_rt_detail_stage(unsigned sid, rt_detail_stage stage,
                            uint64_t elapsed_ns) {
  if (g_window_worker_context_valid) {
    assert(sid == g_window_worker_sid);
    if (sid < g_state.window_sms.size())
      g_state.window_sms[sid].rt_detail[stage].add(elapsed_ns);
  } else if (sid < g_state.sms.size())
    g_state.sms[sid].rt_detail[stage].add(elapsed_ns);
}

bool rt_detail_owner_valid(unsigned sid) {
  return g_window_worker_context_valid
      ? sid == g_window_worker_sid && sid < g_state.window_sms.size()
      : sid < g_state.sms.size();
}

void record_replay_consume_stage(unsigned sid, replay_consume_stage stage,
                                 uint64_t elapsed_ns) {
  if (g_window_worker_context_valid) {
    assert(sid == g_window_worker_sid);
    if (sid < g_state.window_sms.size())
      g_state.window_sms[sid].replay_consume[stage].add(elapsed_ns);
  } else if (sid < g_state.sms.size())
    g_state.sms[sid].replay_consume[stage].add(elapsed_ns);
}

void record_replay_component_activity(unsigned sid,
                                      replay_component component,
                                      bool progressed,
                                      uint64_t elapsed_ns) {
  if (sid >= g_state.sms.size()) return;
  counter *target = NULL;
  if (g_window_worker_context_valid) {
    assert(sid == g_window_worker_sid);
    target = progressed
                 ? g_state.window_sms[sid].replay_component_progress
                 : g_state.window_sms[sid].replay_component_no_progress;
  } else {
    target = progressed ? g_state.sms[sid].replay_component_progress
                        : g_state.sms[sid].replay_component_no_progress;
  }
  target[component].add(elapsed_ns);
}

void record_sm_scan(unsigned sid, bool active, uint64_t elapsed_ns) {
  if (sid >= g_state.sms.size()) return;
  if (g_window_worker_context_valid) {
    assert(sid == g_window_worker_sid);
    g_state.window_sms[sid].scan.add(elapsed_ns);
    if (active) g_state.window_sms[sid].active_calls++;
  } else {
    g_state.sms[sid].scan.add(elapsed_ns);
    if (active) g_state.sms[sid].active_calls++;
  }
}

void record_cluster_ingress(unsigned cluster_id, uint64_t elapsed_ns) {
  if (cluster_id < g_state.cluster_ingress.size())
    g_state.cluster_ingress[cluster_id].add(elapsed_ns);
}

void record_cluster_core(unsigned cluster_id, uint64_t elapsed_ns) {
  if (cluster_id < g_state.cluster_core.size())
    g_state.cluster_core[cluster_id].add(elapsed_ns);
}

void record_l2_partition(unsigned partition_id, uint64_t elapsed_ns) {
  if (partition_id < g_state.l2_partitions.size())
    g_state.l2_partitions[partition_id].add(elapsed_ns);
}

void record_dram_channel(unsigned channel_id, uint64_t elapsed_ns) {
  if (channel_id < g_state.dram_channels.size())
    g_state.dram_channels[channel_id].add(elapsed_ns);
}

void record_active_sms(unsigned active_sms, unsigned configured_sms) {
  g_state.active_sm_samples++;
  g_state.active_sm_sum += active_sms;
  g_state.configured_sm_sum += configured_sms;
  if (active_sms < g_state.active_sm_histogram.size())
    g_state.active_sm_histogram[active_sms]++;
}

void record_driver_loop(uint64_t elapsed_cpu_ns, uint64_t elapsed_wall_ns) {
  g_state.driver_loop.add(elapsed_cpu_ns);
  g_state.driver_loop_wall.add(elapsed_wall_ns);
}

void record_driver_interval(uint64_t elapsed_cpu_ns,
                            uint64_t wall_start_ns,
                            uint64_t wall_end_ns) {
  const uint64_t elapsed_wall_ns =
      wall_end_ns >= wall_start_ns ? wall_end_ns - wall_start_ns : 0;
  record_driver_loop(elapsed_cpu_ns, elapsed_wall_ns);
  if (g_state.driver_first_wall_start_ns == 0 ||
      wall_start_ns < g_state.driver_first_wall_start_ns)
    g_state.driver_first_wall_start_ns = wall_start_ns;
  if (wall_end_ns > g_state.driver_last_wall_end_ns)
    g_state.driver_last_wall_end_ns = wall_end_ns;
}

FILE *open_report_output(FILE *fallback, bool *must_close) {
  if (must_close != NULL) *must_close = false;
  if (!g_enabled || g_output_path == NULL) return fallback;
  FILE *output = fopen(g_output_path, "w");
  if (output == NULL) {
    fprintf(stderr, "VULKAN_SIM_HOST_PROFILE_OUTPUT cannot open %s: %s\n",
            g_output_path, strerror(errno));
    abort();
  }
  if (must_close != NULL) *must_close = true;
  return output;
}

void report(FILE *output) {
  if (!g_enabled || output == NULL) return;
  g_state.report_count++;
  const uint64_t total_ns = g_state.cycle[CYCLE_TOTAL].total_ns;
  const uint64_t window_cpu_ns = g_state.window[WINDOW_TOTAL].cpu_ns;
  const uint64_t window_wall_ns = g_state.window[WINDOW_TOTAL].wall_ns;
  const uint64_t top_samples = g_state.scope_samples[SAMPLE_TOP_LEVEL];
  long double outside_accounted_ns =
      static_cast<long double>(g_state.driver_loop.total_ns) -
      static_cast<long double>(total_ns) -
      static_cast<long double>(window_cpu_ns);
  const bool driver_accounting_negative = outside_accounted_ns < 0.0L;
  if (driver_accounting_negative) outside_accounted_ns = 0.0L;
  const double accounted_share_driver =
      g_state.driver_loop.total_ns == 0
          ? 0.0
          : static_cast<double>(
                100.0L *
                (static_cast<long double>(total_ns) +
                 static_cast<long double>(window_cpu_ns)) /
                static_cast<long double>(g_state.driver_loop.total_ns));
  const double average_active_sms =
      g_state.active_sm_samples == 0
          ? 0.0
          : static_cast<double>(g_state.active_sm_sum) /
                static_cast<double>(g_state.active_sm_samples);
  const double active_fraction =
      g_state.configured_sm_sum == 0
          ? 0.0
          : 100.0 * static_cast<double>(g_state.active_sm_sum) /
                static_cast<double>(g_state.configured_sm_sum);

  fprintf(output,
          "VULKAN_SIM_HOST_PROFILE kind=summary version=%u mode=%s "
          "generation=%u "
          "report=%u configured_sms=%u sample_period=%u "
          "cycle_calls_seen=%llu top_samples=%llu shader_samples=%llu "
          "unit_samples=%llu resource_samples=%llu "
          "active_samples=%llu "
          "active_sm_sum=%llu average_active_sms=%.6f "
          "active_fraction_pct=%.6f\n",
          window_mode_enabled() ? 2u : 1u,
          window_mode_enabled() ? "window" : "cycle", g_state.generation,
          g_state.report_count, g_state.configured_sms,
          g_sample_period,
          static_cast<unsigned long long>(g_state.cycle_calls_seen),
          static_cast<unsigned long long>(
              g_state.scope_samples[SAMPLE_TOP_LEVEL]),
          static_cast<unsigned long long>(
              g_state.scope_samples[SAMPLE_SHADER_STAGE]),
          static_cast<unsigned long long>(
              g_state.scope_samples[SAMPLE_FUNCTION_UNIT]),
          static_cast<unsigned long long>(
              g_state.scope_samples[SAMPLE_RESOURCE]),
          static_cast<unsigned long long>(g_state.active_sm_samples),
          static_cast<unsigned long long>(g_state.active_sm_sum),
          average_active_sms, active_fraction);
  fprintf(output,
          "VULKAN_SIM_HOST_PROFILE kind=driver name=simulation_loop "
          "calls=%llu cpu_ns=%llu wall_ns=%llu cycle_cpu_ns=%.0Lf "
          "window_cpu_ns=%llu outside_accounted_cpu_ns_estimate=%.0Lf "
          "accounting_negative=%u accounted_share_driver_pct=%.6f "
          "first_wall_start_ns=%llu last_wall_end_ns=%llu\n",
          static_cast<unsigned long long>(g_state.driver_loop.calls),
          static_cast<unsigned long long>(g_state.driver_loop.total_ns),
          static_cast<unsigned long long>(g_state.driver_loop_wall.total_ns),
          static_cast<long double>(total_ns),
          static_cast<unsigned long long>(window_cpu_ns),
          outside_accounted_ns, driver_accounting_negative ? 1u : 0u,
          accounted_share_driver,
          static_cast<unsigned long long>(
              g_state.driver_first_wall_start_ns),
          static_cast<unsigned long long>(g_state.driver_last_wall_end_ns));

  if (window_mode_enabled()) {
    uint64_t child_cpu_ns = 0;
    uint64_t child_wall_ns = 0;
    for (unsigned stage = WINDOW_PRE; stage < WINDOW_STAGE_COUNT; ++stage) {
      child_cpu_ns += g_state.window[stage].cpu_ns;
      child_wall_ns += g_state.window[stage].wall_ns;
    }
    const int64_t cpu_residual =
        static_cast<int64_t>(window_cpu_ns) -
        static_cast<int64_t>(child_cpu_ns);
    const int64_t wall_residual =
        static_cast<int64_t>(window_wall_ns) -
        static_cast<int64_t>(child_wall_ns);
    fprintf(output,
            "VULKAN_SIM_HOST_PROFILE kind=window_summary version=1 "
            "accepted_windows=%llu logical_core_ticks=%llu "
            "fallback_cycle_calls=%llu child_cpu_ns=%llu "
            "child_wall_ns=%llu cpu_residual_ns=%lld "
            "wall_residual_ns=%lld closure_ok=%u\n",
            static_cast<unsigned long long>(g_state.window_accepted),
            static_cast<unsigned long long>(
                g_state.window_logical_core_ticks),
            static_cast<unsigned long long>(g_state.window_fallback_cycles),
            static_cast<unsigned long long>(child_cpu_ns),
            static_cast<unsigned long long>(child_wall_ns),
            static_cast<long long>(cpu_residual),
            static_cast<long long>(wall_residual),
            cpu_residual >= 0 && wall_residual >= 0 ? 1u : 0u);
    for (unsigned stage = 0; stage < WINDOW_STAGE_COUNT; ++stage)
      print_dual_counter(
          output, "window_stage",
          window_stage_name(static_cast<window_stage>(stage)),
          g_state.window[stage], window_wall_ns);
    for (unsigned stage = 0; stage < WINDOW_COORDINATOR_SUBSTAGE_COUNT;
         ++stage)
      print_dual_counter(
          output, "window_coordinator_substage",
          window_coordinator_substage_name(
              static_cast<window_coordinator_substage>(stage)),
          g_state.window_coordinator[stage], window_wall_ns);
  }

  if (g_shared_layer_enabled) {
    for (unsigned group = 0; group < SHARED_LAYER_GROUP_COUNT; ++group) {
      const shared_layer_group_counter &value = g_state.shared_layer[group];
      const double critical_ratio =
          value.sampled_item_cpu_ns == 0
              ? 0.0
              : 100.0 * static_cast<double>(value.sampled_critical_cpu_ns) /
                    static_cast<double>(value.sampled_item_cpu_ns);
      const double lpt_ratio =
          value.sampled_item_cpu_ns == 0
              ? 0.0
              : 100.0 * static_cast<double>(value.sampled_lpt_cpu_ns) /
                    static_cast<double>(value.sampled_item_cpu_ns);
      fprintf(output,
              "VULKAN_SIM_HOST_PROFILE kind=window_shared_layer_summary "
              "name=%s events=%llu sampled_events=%llu sample_period=%llu "
              "items=%zu workers=%u sampled_item_cpu_ns=%llu "
              "sampled_event_cpu_ns=%llu sampled_critical_cpu_ns=%llu "
              "sampled_lpt_cpu_ns=%llu critical_ratio_pct=%.6f "
              "lpt_ratio_pct=%.6f\n",
              shared_layer_group_name(
                  static_cast<shared_layer_group>(group)),
              static_cast<unsigned long long>(value.events),
              static_cast<unsigned long long>(value.sampled_events),
              static_cast<unsigned long long>(g_shared_layer_sample_period),
              value.item.size(), value.workers,
              static_cast<unsigned long long>(value.sampled_item_cpu_ns),
              static_cast<unsigned long long>(value.sampled_event_cpu_ns),
              static_cast<unsigned long long>(
                  value.sampled_critical_cpu_ns),
              static_cast<unsigned long long>(value.sampled_lpt_cpu_ns),
              critical_ratio, lpt_ratio);
      for (unsigned id = 0; id < value.item.size(); ++id) {
        const shared_layer_item_counter &item = value.item[id];
        fprintf(output,
                "VULKAN_SIM_HOST_PROFILE kind=window_shared_layer_item "
                "name=%s id=%u sampled_calls=%llu cpu_ns=%llu "
                "active_calls=%llu idle_calls=%llu work_units=%llu\n",
                shared_layer_group_name(
                    static_cast<shared_layer_group>(group)),
                id, static_cast<unsigned long long>(item.sampled_calls),
                static_cast<unsigned long long>(item.cpu_ns),
                static_cast<unsigned long long>(item.active_calls),
                static_cast<unsigned long long>(item.sampled_calls -
                                                item.active_calls),
                static_cast<unsigned long long>(item.work_units));
      }
    }
  }

  for (unsigned i = 0; i < CYCLE_STAGE_COUNT; ++i) {
    const uint64_t scope_samples =
        i == CYCLE_TOTAL
            ? g_state.cycle_calls_seen
            : (i == CYCLE_DETAILED_OBSERVATION
                   ? g_state.scope_samples[SAMPLE_RESOURCE]
                   : top_samples);
    print_counter(output, "cycle_stage",
                  cycle_stage_name(static_cast<cycle_stage>(i)), -1,
                  g_state.cycle[i], scope_samples, total_ns,
                  g_state.cycle_calls_seen);
  }

  for (unsigned sid = 0; sid < g_state.sms.size(); ++sid) {
    const sm_counter &sm = g_state.sms[sid];
    print_counter(output, "sm_scan", "total", sid, sm.scan,
                  g_state.scope_samples[SAMPLE_RESOURCE], total_ns,
                  g_state.cycle_calls_seen);
    fprintf(output,
            "VULKAN_SIM_HOST_PROFILE kind=sm_activity name=active id=%u "
            "scan_calls=%llu active_calls=%llu active_fraction_pct=%.6f\n",
            sid, static_cast<unsigned long long>(sm.scan.calls),
            static_cast<unsigned long long>(sm.active_calls),
            sm.scan.calls == 0
                ? 0.0
                : 100.0 * static_cast<double>(sm.active_calls) /
                      static_cast<double>(sm.scan.calls));
    for (unsigned stage = 0; stage < SHADER_STAGE_COUNT; ++stage) {
      const uint64_t scope_samples =
          stage >= SHADER_RT_UNIT
              ? g_state.scope_samples[SAMPLE_FUNCTION_UNIT]
              : g_state.scope_samples[SAMPLE_SHADER_STAGE];
      print_counter(output, "shader_stage",
                    shader_stage_name(static_cast<shader_stage>(stage)), sid,
                    sm.shader[stage], scope_samples, total_ns,
                    g_state.cycle_calls_seen);
    }
    for (unsigned stage = 0; stage < RT_STAGE_COUNT; ++stage) {
      print_counter(output, "rt_stage",
                    rt_stage_name(static_cast<rt_stage>(stage)), sid,
                    sm.rt[stage],
                    g_state.scope_samples[SAMPLE_FUNCTION_UNIT], total_ns,
                    g_state.cycle_calls_seen);
    }
    for (unsigned stage = 0; stage < REPLAY_STAGE_COUNT; ++stage) {
      print_counter(output, "replay_stage",
                    replay_stage_name(static_cast<replay_stage>(stage)), sid,
                    sm.replay[stage],
                    g_state.scope_samples[SAMPLE_FUNCTION_UNIT], total_ns,
                    g_state.cycle_calls_seen);
    }
    if (rt_detail_gate) {
      for (unsigned stage = 0; stage < RT_DETAIL_STAGE_COUNT; ++stage)
        print_counter(output, "rt_detail_stage",
                      rt_detail_stage_name(static_cast<rt_detail_stage>(stage)),
                      sid, sm.rt_detail[stage],
                      g_state.scope_samples[SAMPLE_FUNCTION_UNIT], total_ns,
                      g_state.cycle_calls_seen);
    }
    for (unsigned stage = 0; stage < REPLAY_CONSUME_STAGE_COUNT; ++stage) {
      print_counter(
          output, "replay_consume_stage",
          replay_consume_stage_name(static_cast<replay_consume_stage>(stage)),
          sid, sm.replay_consume[stage],
          g_state.scope_samples[SAMPLE_FUNCTION_UNIT], total_ns,
          g_state.cycle_calls_seen);
    }
    for (unsigned component = 0; component < REPLAY_COMPONENT_COUNT;
         ++component) {
      char progress_name[96];
      char no_progress_name[96];
      snprintf(progress_name, sizeof(progress_name), "%s_progressed",
               replay_component_name(
                   static_cast<replay_component>(component)));
      snprintf(no_progress_name, sizeof(no_progress_name), "%s_no_progress",
               replay_component_name(
                   static_cast<replay_component>(component)));
      print_counter(
          output, "replay_component_activity", progress_name, sid,
          sm.replay_component_progress[component],
          g_state.scope_samples[SAMPLE_FUNCTION_UNIT], total_ns,
          g_state.cycle_calls_seen);
      print_counter(
          output, "replay_component_activity", no_progress_name, sid,
          sm.replay_component_no_progress[component],
          g_state.scope_samples[SAMPLE_FUNCTION_UNIT], total_ns,
          g_state.cycle_calls_seen);
    }
  }

  if (window_mode_enabled()) {
    for (unsigned sid = 0; sid < g_state.window_sms.size(); ++sid) {
      const window_sm_counter &sm = g_state.window_sms[sid];
      fprintf(output,
              "VULKAN_SIM_HOST_PROFILE kind=window_worker_summary id=%u "
              "logical_cycles=%llu top_samples=%llu shader_samples=%llu "
              "unit_samples=%llu resource_samples=%llu active_calls=%llu\n",
              sid, static_cast<unsigned long long>(sm.logical_cycles),
              static_cast<unsigned long long>(
                  sm.scope_samples[SAMPLE_TOP_LEVEL]),
              static_cast<unsigned long long>(
                  sm.scope_samples[SAMPLE_SHADER_STAGE]),
              static_cast<unsigned long long>(
                  sm.scope_samples[SAMPLE_FUNCTION_UNIT]),
              static_cast<unsigned long long>(
                  sm.scope_samples[SAMPLE_RESOURCE]),
              static_cast<unsigned long long>(sm.active_calls));
      for (unsigned stage = 0; stage < WINDOW_WORKER_STAGE_COUNT; ++stage)
        print_window_counter(
            output, "window_worker_stage",
            window_worker_stage_name(static_cast<window_worker_stage>(stage)),
            sid, sm.worker[stage], sm.scope_samples[SAMPLE_RESOURCE],
            sm.logical_cycles);
      print_window_counter(output, "window_sm_scan", "total", sid, sm.scan,
                           sm.scope_samples[SAMPLE_RESOURCE],
                           sm.logical_cycles);
      for (unsigned stage = 0; stage < SHADER_STAGE_COUNT; ++stage) {
        const uint64_t samples =
            stage >= SHADER_RT_UNIT
                ? sm.scope_samples[SAMPLE_FUNCTION_UNIT]
                : sm.scope_samples[SAMPLE_SHADER_STAGE];
        print_window_counter(
            output, "window_shader_stage",
            shader_stage_name(static_cast<shader_stage>(stage)), sid,
            sm.shader[stage], samples, sm.logical_cycles);
      }
      for (unsigned stage = 0; stage < RT_STAGE_COUNT; ++stage)
        print_window_counter(
            output, "window_rt_stage",
            rt_stage_name(static_cast<rt_stage>(stage)), sid, sm.rt[stage],
            sm.scope_samples[SAMPLE_FUNCTION_UNIT], sm.logical_cycles);
      for (unsigned stage = 0; stage < REPLAY_STAGE_COUNT; ++stage)
        print_window_counter(
            output, "window_replay_stage",
            replay_stage_name(static_cast<replay_stage>(stage)), sid,
            sm.replay[stage], sm.scope_samples[SAMPLE_FUNCTION_UNIT],
            sm.logical_cycles);
      if (rt_detail_gate) {
        for (unsigned stage = 0; stage < RT_DETAIL_STAGE_COUNT; ++stage)
          print_window_counter(output, "window_rt_detail_stage",
              rt_detail_stage_name(static_cast<rt_detail_stage>(stage)), sid,
              sm.rt_detail[stage], sm.scope_samples[SAMPLE_FUNCTION_UNIT],
              sm.logical_cycles);
      }
      for (unsigned stage = 0; stage < REPLAY_CONSUME_STAGE_COUNT; ++stage)
        print_window_counter(
            output, "window_replay_consume_stage",
            replay_consume_stage_name(
                static_cast<replay_consume_stage>(stage)),
            sid, sm.replay_consume[stage],
            sm.scope_samples[SAMPLE_FUNCTION_UNIT], sm.logical_cycles);
      for (unsigned component = 0; component < REPLAY_COMPONENT_COUNT;
           ++component) {
        char progress_name[96];
        char no_progress_name[96];
        snprintf(progress_name, sizeof(progress_name), "%s_progressed",
                 replay_component_name(
                     static_cast<replay_component>(component)));
        snprintf(no_progress_name, sizeof(no_progress_name), "%s_no_progress",
                 replay_component_name(
                     static_cast<replay_component>(component)));
        print_window_counter(
            output, "window_replay_component_activity", progress_name, sid,
            sm.replay_component_progress[component],
            sm.scope_samples[SAMPLE_FUNCTION_UNIT], sm.logical_cycles);
        print_window_counter(
            output, "window_replay_component_activity", no_progress_name,
            sid, sm.replay_component_no_progress[component],
            sm.scope_samples[SAMPLE_FUNCTION_UNIT], sm.logical_cycles);
      }
    }
  }

  for (unsigned id = 0; id < g_state.cluster_ingress.size(); ++id)
    print_counter(output, "cluster_ingress", "total", id,
                  g_state.cluster_ingress[id],
                  g_state.scope_samples[SAMPLE_RESOURCE], total_ns,
                  g_state.cycle_calls_seen);
  for (unsigned id = 0; id < g_state.cluster_core.size(); ++id)
    print_counter(output, "cluster_core", "total", id,
                  g_state.cluster_core[id],
                  g_state.scope_samples[SAMPLE_RESOURCE], total_ns,
                  g_state.cycle_calls_seen);
  for (unsigned id = 0; id < g_state.l2_partitions.size(); ++id)
    print_counter(output, "l2_partition", "total", id,
                  g_state.l2_partitions[id],
                  g_state.scope_samples[SAMPLE_RESOURCE], total_ns,
                  g_state.cycle_calls_seen);
  for (unsigned id = 0; id < g_state.dram_channels.size(); ++id)
    print_counter(output, "dram_channel", "total", id,
                  g_state.dram_channels[id],
                  g_state.scope_samples[SAMPLE_RESOURCE], total_ns,
                  g_state.cycle_calls_seen);
  for (unsigned active = 0; active < g_state.active_sm_histogram.size();
       ++active) {
    if (g_state.active_sm_histogram[active] == 0) continue;
    fprintf(output,
            "VULKAN_SIM_HOST_PROFILE kind=active_sm_histogram "
            "active_sms=%u core_clock_samples=%llu\n",
            active,
            static_cast<unsigned long long>(
                g_state.active_sm_histogram[active]));
  }
  fflush(output);
}

}  // namespace host_sim_profile
