#include "host_multi_sm_causal_window.h"

#include <inttypes.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <atomic>

#include "icnt_wrapper.h"

namespace host_multi_sm_causal_window {
namespace {

bool read_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

unsigned read_horizon_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_CYCLES");
  if (value == NULL || value[0] == '\0') return 1;
  char *end = NULL;
  const unsigned long parsed = strtoul(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0 || parsed > UINT_MAX) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_CYCLES must be a "
            "positive unsigned integer\n");
    abort();
  }
  return static_cast<unsigned>(parsed);
}

bool g_configured = false;
uint64_t g_protocol_ticks = 0;
uint64_t g_windows = 0;
uint64_t g_window_core_ticks = 0;
uint64_t g_terminal_trimmed_core_ticks = 0;
uint64_t g_ingress_capacity_fences = 0;
uint64_t g_atomic_completion_fences = 0;
unsigned g_noc_request_latency = 0;
unsigned g_dram_latency = 0;
unsigned g_configured_horizon_limit = 0;
std::atomic<bool> g_worker_window_active(false);
const bool g_enabled_value = read_enabled_once();
const unsigned g_horizon = g_enabled_value ? read_horizon_once() : 1;
thread_local bool g_worker_cycle_valid = false;
thread_local uint64_t g_worker_cycle = 0;

}  // namespace

const bool g_enabled = g_enabled_value;

unsigned horizon() { return enabled() ? g_horizon : 1; }

bool behavior_enabled() {
  return enabled() && g_configured && g_horizon > 1;
}

bool worker_window_active() {
  return g_worker_window_active.load(std::memory_order_acquire);
}

uint64_t current_worker_cycle(uint64_t coordinator_cycle) {
  return g_worker_cycle_valid ? g_worker_cycle : coordinator_cycle;
}

void set_worker_cycle(uint64_t cycle) {
  if (!worker_window_active() || g_worker_cycle_valid) abort();
  g_worker_cycle = cycle;
  g_worker_cycle_valid = true;
}

void clear_worker_cycle() {
  if (!g_worker_cycle_valid) abort();
  g_worker_cycle_valid = false;
}

void configure(unsigned network_mode, unsigned subnet_count,
               unsigned cluster_count, unsigned cores_per_cluster,
               unsigned worker_count, unsigned noc_request_latency,
               unsigned dram_latency, bool simple_dram_model,
               bool perfect_memory, bool rt_perfect_memory,
               bool unified_texture, bool icnt_descriptors,
               bool full_core_overlap, bool owner_local_execution,
               bool static_owner_multiplex,
               bool power_enabled, bool host_profile_enabled,
               bool host_profile_window_compatible) {
  if (!enabled()) return;
  const bool qualified =
      network_mode == LOCAL_XBAR && subnet_count == 2 &&
      cores_per_cluster == 1 && noc_request_latency > 0 && dram_latency > 0 &&
      !simple_dram_model && !perfect_memory && !rt_perfect_memory &&
      unified_texture && icnt_descriptors &&
      full_core_overlap && owner_local_execution;
  if (!qualified) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL_CANDIDATE "
            "requires Local XBar with two subnets, one SM per cluster, "
            "detailed non-perfect memory with positive NoC request/DRAM latency, "
            "unified Texture, ICNT descriptors, full core overlap, and "
            "owner-local execution\n");
    abort();
  }
  g_noc_request_latency = noc_request_latency;
  g_dram_latency = dram_latency;
  g_configured_horizon_limit =
      noc_request_latency < dram_latency ? noc_request_latency : dram_latency;
  g_configured = true;
  if (g_horizon > 1) {
    const bool behavior_qualified =
        (worker_count == cluster_count ||
         (static_owner_multiplex && worker_count < cluster_count)) &&
        g_horizon <= g_configured_horizon_limit &&
        !power_enabled &&
        (!host_profile_enabled || host_profile_window_compatible);
    if (!behavior_qualified) {
      fprintf(stderr,
              "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_CYCLES > 1 requires "
              "one Worker per SM or qualified static owner multiplexing, "
              "horizon <= min(configured NoC request latency=%u, "
              "configured DRAM latency=%u)=%u, power disabled, and any "
              "enabled host profiler window-compatible (requested "
              "horizon=%u)\n",
              g_noc_request_latency, g_dram_latency, g_configured_horizon_limit,
              g_horizon);
      abort();
    }
  }
}

void reset() {
  if (!enabled()) return;
  g_protocol_ticks = 0;
  g_windows = 0;
  g_window_core_ticks = 0;
  g_terminal_trimmed_core_ticks = 0;
  g_ingress_capacity_fences = 0;
  g_atomic_completion_fences = 0;
  g_worker_window_active.store(false, std::memory_order_release);
  g_worker_cycle_valid = false;
}

void record_protocol_tick() {
  if (enabled()) ++g_protocol_ticks;
}

void record_atomic_completion_fence() {
  if (!behavior_enabled()) abort();
  ++g_atomic_completion_fences;
}

void begin_worker_window() {
  if (!behavior_enabled() ||
      g_worker_window_active.exchange(true, std::memory_order_acq_rel))
    abort();
}

void end_worker_window(unsigned granted_core_ticks, unsigned executed_core_ticks,
                       bool ingress_capacity_fenced) {
  if (!g_worker_window_active.exchange(false, std::memory_order_acq_rel))
    abort();
  if (executed_core_ticks > granted_core_ticks) abort();
  ++g_windows;
  g_window_core_ticks += executed_core_ticks;
  g_terminal_trimmed_core_ticks += granted_core_ticks - executed_core_ticks;
  if (ingress_capacity_fenced) ++g_ingress_capacity_fences;
}

void report(FILE *output) {
  if (!enabled() || output == NULL) return;
  fprintf(output,
          "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL schema=5 "
          "mode=%s configured=%u horizon=%u ticks=%" PRIu64
          " windows=%" PRIu64 " window_core_ticks=%" PRIu64
          " terminal_trimmed_core_ticks=%" PRIu64
          " ingress_capacity_fences=%" PRIu64
          " atomic_completion_fences=%" PRIu64
          " noc_request_latency=%u dram_latency=%u configured_horizon_limit=%u "
          "request_reply_subnets_split=1 owner_ingress_journal=1 "
          "behavior_changed=%u\n",
          g_horizon == 1 ? "exact_window_1" : "causal_window",
          g_configured ? 1u : 0u, g_horizon, g_protocol_ticks, g_windows,
          g_window_core_ticks, g_terminal_trimmed_core_ticks,
          g_ingress_capacity_fences, g_atomic_completion_fences,
          g_noc_request_latency, g_dram_latency,
          g_configured_horizon_limit,
          g_horizon > 1 ? 1u : 0u);
}

}  // namespace host_multi_sm_causal_window
