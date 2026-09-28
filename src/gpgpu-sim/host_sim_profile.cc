#include "host_sim_profile.h"

#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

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

struct sm_counter {
  sm_counter() : active_calls(0) {}
  counter scan;
  uint64_t active_calls;
  counter shader[SHADER_STAGE_COUNT];
  counter rt[RT_STAGE_COUNT];
  counter replay[REPLAY_STAGE_COUNT];
  counter replay_consume[REPLAY_CONSUME_STAGE_COUNT];
  counter replay_component_progress[REPLAY_COMPONENT_COUNT];
  counter replay_component_no_progress[REPLAY_COMPONENT_COUNT];
};

struct profile_state {
  profile_state()
      : generation(0), configured_sms(0), active_sm_samples(0),
        active_sm_sum(0), configured_sm_sum(0), cycle_calls_seen(0),
        current_sample_mask(0), report_count(0) {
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
    for (unsigned i = 0; i < SAMPLE_SCOPE_COUNT; ++i) scope_samples[i] = 0;
    report_count = 0;
    for (unsigned i = 0; i < CYCLE_STAGE_COUNT; ++i) cycle[i] = counter();
    driver_loop = counter();
    driver_loop_wall = counter();
    sms.assign(sm_count, sm_counter());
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
  std::vector<sm_counter> sms;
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
  uint64_t scope_samples[SAMPLE_SCOPE_COUNT];
  unsigned report_count;
};

bool read_enabled_once() {
  const char *value = getenv("VULKAN_SIM_HOST_PROFILE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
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

uint64_t sample_hash(uint64_t sequence) {
  uint64_t value = sequence + 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

const bool g_enabled = read_enabled_once();
const unsigned g_sample_period = read_sample_period_once();
profile_state g_state;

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

}  // namespace

bool enabled() { return g_enabled; }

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
  return g_enabled && (g_state.current_sample_mask & (1U << scope)) != 0;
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

void reset(unsigned sm_count, unsigned cluster_count,
           unsigned l2_partition_count, unsigned dram_channel_count) {
  if (!g_enabled) return;
  g_state.clear(sm_count, cluster_count, l2_partition_count,
                dram_channel_count);
}

void record_cycle_stage(cycle_stage stage, uint64_t elapsed_ns) {
  g_state.cycle[stage].add(elapsed_ns);
}

void record_shader_stage(unsigned sid, shader_stage stage,
                         uint64_t elapsed_ns) {
  if (sid < g_state.sms.size()) g_state.sms[sid].shader[stage].add(elapsed_ns);
}

void record_rt_stage(unsigned sid, rt_stage stage, uint64_t elapsed_ns) {
  if (sid < g_state.sms.size()) g_state.sms[sid].rt[stage].add(elapsed_ns);
}

void record_replay_stage(unsigned sid, replay_stage stage,
                         uint64_t elapsed_ns) {
  if (sid < g_state.sms.size())
    g_state.sms[sid].replay[stage].add(elapsed_ns);
}

void record_replay_consume_stage(unsigned sid, replay_consume_stage stage,
                                 uint64_t elapsed_ns) {
  if (sid < g_state.sms.size())
    g_state.sms[sid].replay_consume[stage].add(elapsed_ns);
}

void record_replay_component_activity(unsigned sid,
                                      replay_component component,
                                      bool progressed,
                                      uint64_t elapsed_ns) {
  if (sid >= g_state.sms.size()) return;
  counter *target =
      progressed ? g_state.sms[sid].replay_component_progress
                 : g_state.sms[sid].replay_component_no_progress;
  target[component].add(elapsed_ns);
}

void record_sm_scan(unsigned sid, bool active, uint64_t elapsed_ns) {
  if (sid >= g_state.sms.size()) return;
  g_state.sms[sid].scan.add(elapsed_ns);
  if (active) g_state.sms[sid].active_calls++;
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

void report(FILE *output) {
  if (!g_enabled || output == NULL) return;
  g_state.report_count++;
  const uint64_t total_ns = g_state.cycle[CYCLE_TOTAL].total_ns;
  const uint64_t top_samples = g_state.scope_samples[SAMPLE_TOP_LEVEL];
  const long double outside_cycle_ns =
      static_cast<long double>(g_state.driver_loop.total_ns) -
      static_cast<long double>(total_ns);
  const double cycle_share_driver =
      g_state.driver_loop.total_ns == 0
          ? 0.0
          : static_cast<double>(
                100.0L * static_cast<long double>(total_ns) /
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
          "VULKAN_SIM_HOST_PROFILE kind=summary version=1 generation=%u "
          "report=%u configured_sms=%u sample_period=%u "
          "cycle_calls_seen=%llu top_samples=%llu shader_samples=%llu "
          "unit_samples=%llu resource_samples=%llu "
          "active_samples=%llu "
          "active_sm_sum=%llu average_active_sms=%.6f "
          "active_fraction_pct=%.6f\n",
          g_state.generation, g_state.report_count, g_state.configured_sms,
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
          "outside_cycle_cpu_ns_estimate=%.0Lf "
          "cycle_share_driver_pct=%.6f\n",
          static_cast<unsigned long long>(g_state.driver_loop.calls),
          static_cast<unsigned long long>(g_state.driver_loop.total_ns),
          static_cast<unsigned long long>(g_state.driver_loop_wall.total_ns),
          static_cast<long double>(total_ns), outside_cycle_ns,
          cycle_share_driver);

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
