#include "host_multi_sm_causal_window_shadow.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <algorithm>
#include <deque>
#include <limits>
#include <vector>

#include "../abstract_hardware_model.h"
#include "icnt_wrapper.h"

namespace host_multi_sm_causal_window_shadow {
namespace {

const unsigned kWindowCount = 8;
const unsigned kWindows[kWindowCount] = {1, 8, 16, 32, 64, 80, 100, 128};

struct window_source_state {
  std::deque<uint64_t> cycles;
  uint64_t high_water;

  window_source_state() : high_water(0) {}
};

struct dynamic_window_state {
  uint64_t epochs;
  unsigned remaining;

  dynamic_window_state() : epochs(0), remaining(0) {}
};

struct recorder_state {
  recorder_state()
      : configured(false), source_count(0), cores_per_cluster(0),
        network_mode(0), subnet_count(0), input_buffer_limit(0),
        noc_request_latency(0), dram_latency(0), configured_horizon_limit(0),
        simple_dram_model(false), perfect_memory(false),
        rt_perfect_memory(false),
        unified_texture(false), icnt_descriptors(false), requests(0),
        responses(0), texture_requests(0), texture_responses(0),
        response_without_stamp(0), response_before_injection(0),
        source_errors(0), sequence_errors(0), core_ticks(0),
        reply_boundary_ticks(0),
        min_response_latency(std::numeric_limits<uint64_t>::max()),
        min_texture_response_latency(std::numeric_limits<uint64_t>::max()) {
    memset(access_requests, 0, sizeof(access_requests));
    memset(access_responses, 0, sizeof(access_responses));
    for (unsigned i = 0; i < NUM_MEM_ACCESS_TYPE; ++i)
      min_access_response_latency[i] =
          std::numeric_limits<uint64_t>::max();
  }

  bool configured;
  unsigned source_count;
  unsigned cores_per_cluster;
  unsigned network_mode;
  unsigned subnet_count;
  unsigned input_buffer_limit;
  unsigned noc_request_latency;
  unsigned dram_latency;
  unsigned configured_horizon_limit;
  bool simple_dram_model;
  bool perfect_memory;
  bool rt_perfect_memory;
  bool unified_texture;
  bool icnt_descriptors;
  uint64_t requests;
  uint64_t responses;
  uint64_t texture_requests;
  uint64_t texture_responses;
  uint64_t response_without_stamp;
  uint64_t response_before_injection;
  uint64_t source_errors;
  uint64_t sequence_errors;
  uint64_t core_ticks;
  uint64_t reply_boundary_ticks;
  uint64_t min_response_latency;
  uint64_t min_texture_response_latency;
  uint64_t access_requests[NUM_MEM_ACCESS_TYPE];
  uint64_t access_responses[NUM_MEM_ACCESS_TYPE];
  uint64_t min_access_response_latency[NUM_MEM_ACCESS_TYPE];
  std::vector<uint64_t> next_source_sequence;
  std::vector<std::vector<window_source_state> > windows;
  dynamic_window_state dynamic_windows[kWindowCount];
};

recorder_state g_state;

bool read_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_SHADOW");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

const char *latency_text(uint64_t latency, char *buffer, size_t size) {
  if (latency == std::numeric_limits<uint64_t>::max()) return "none";
  snprintf(buffer, size, "%" PRIu64, latency);
  return buffer;
}

uint64_t window_high_water(unsigned window_index) {
  uint64_t result = 0;
  for (unsigned source = 0; source < g_state.source_count; ++source)
    result = std::max(
        result, g_state.windows[window_index][source].high_water);
  return result;
}

}  // namespace

const bool g_enabled = read_enabled_once();

void configure(unsigned source_count, unsigned cores_per_cluster,
               unsigned network_mode, unsigned subnet_count,
               unsigned input_buffer_limit, unsigned noc_request_latency,
               unsigned dram_latency, bool simple_dram_model,
               bool perfect_memory, bool rt_perfect_memory,
               bool unified_texture, bool icnt_descriptors) {
  if (!enabled()) return;
  g_state.configured = true;
  g_state.source_count = source_count;
  g_state.cores_per_cluster = cores_per_cluster;
  g_state.network_mode = network_mode;
  g_state.subnet_count = subnet_count;
  g_state.input_buffer_limit = input_buffer_limit;
  g_state.noc_request_latency = noc_request_latency;
  g_state.dram_latency = dram_latency;
  g_state.configured_horizon_limit =
      std::min(g_state.noc_request_latency, g_state.dram_latency);
  g_state.simple_dram_model = simple_dram_model;
  g_state.perfect_memory = perfect_memory;
  g_state.rt_perfect_memory = rt_perfect_memory;
  g_state.unified_texture = unified_texture;
  g_state.icnt_descriptors = icnt_descriptors;
  g_state.next_source_sequence.assign(source_count, 0);
  g_state.windows.assign(
      kWindowCount, std::vector<window_source_state>(source_count));
}

void reset() {
  if (!enabled()) return;
  g_state = recorder_state();
}

uint64_t record_request(uint64_t origin_cycle, unsigned source,
                        unsigned request_uid, unsigned access_type,
                        bool texture) {
  (void)request_uid;
  if (!enabled()) return 0;
  if (!g_state.configured || source >= g_state.source_count) {
    g_state.source_errors++;
    return 0;
  }
  const uint64_t sequence = g_state.next_source_sequence[source]++;
  g_state.requests++;
  if (texture) g_state.texture_requests++;
  if (access_type < NUM_MEM_ACCESS_TYPE) g_state.access_requests[access_type]++;

  for (unsigned wi = 0; wi < kWindowCount; ++wi) {
    window_source_state &state = g_state.windows[wi][source];
    while (!state.cycles.empty() &&
           origin_cycle - state.cycles.front() >= kWindows[wi])
      state.cycles.pop_front();
    state.cycles.push_back(origin_cycle);
    state.high_water = std::max<uint64_t>(state.high_water,
                                          state.cycles.size());
  }
  return sequence;
}

void record_response(uint64_t injection_cycle, uint64_t ready_cycle,
                     unsigned source, uint64_t source_sequence,
                     unsigned request_uid, unsigned access_type,
                     bool texture) {
  (void)request_uid;
  if (!enabled()) return;
  if (!g_state.configured || source >= g_state.source_count) {
    g_state.source_errors++;
    return;
  }
  if (source_sequence >= g_state.next_source_sequence[source])
    g_state.sequence_errors++;
  if (ready_cycle < injection_cycle) {
    g_state.response_before_injection++;
    return;
  }
  const uint64_t latency = ready_cycle - injection_cycle;
  g_state.responses++;
  g_state.min_response_latency =
      std::min(g_state.min_response_latency, latency);
  if (texture) {
    g_state.texture_responses++;
    g_state.min_texture_response_latency =
        std::min(g_state.min_texture_response_latency, latency);
  }
  if (access_type < NUM_MEM_ACCESS_TYPE) {
    g_state.access_responses[access_type]++;
    g_state.min_access_response_latency[access_type] =
        std::min(g_state.min_access_response_latency[access_type], latency);
  }
}

void record_unstamped_response() {
  if (enabled()) g_state.response_without_stamp++;
}

void record_core_reply_boundary(bool reply_pending) {
  if (!enabled() || !g_state.configured) return;
  g_state.core_ticks++;
  if (reply_pending) g_state.reply_boundary_ticks++;
  for (unsigned wi = 0; wi < kWindowCount; ++wi) {
    dynamic_window_state &state = g_state.dynamic_windows[wi];
    if (reply_pending) {
      state.epochs++;
      state.remaining = 0;
      continue;
    }
    if (state.remaining == 0) {
      state.epochs++;
      state.remaining = kWindows[wi];
    }
    state.remaining--;
  }
}

void report(FILE *output) {
  if (!enabled() || output == NULL) return;
  const bool static_prerequisites =
      g_state.configured && g_state.network_mode == LOCAL_XBAR &&
      g_state.subnet_count == 2 && g_state.cores_per_cluster == 1 &&
      g_state.noc_request_latency > 0 && g_state.dram_latency > 0 &&
      !g_state.simple_dram_model && !g_state.perfect_memory &&
      !g_state.rt_perfect_memory &&
      g_state.unified_texture && g_state.icnt_descriptors;
  char min_latency_buffer[32];
  char min_texture_latency_buffer[32];
  fprintf(output,
          "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_SHADOW schema=2 "
          "mode=observe_only configured=%u static_prerequisites=%u "
          "sources=%u cores_per_cluster=%u network_mode=%u subnets=%u "
          "input_limit=%u noc_request_latency=%u dram_latency=%u "
          "configured_horizon_limit=%u simple_dram_model=%u perfect_mem=%u "
          "rt_perfect_mem=%u "
          "unified_texture=%u icnt_descriptors=%u requests=%" PRIu64
          " responses=%" PRIu64 " texture_requests=%" PRIu64
          " texture_responses=%" PRIu64 " min_response_latency=%s "
          "min_texture_response_latency=%s source_errors=%" PRIu64
          " sequence_errors=%" PRIu64
          " response_without_stamp=%" PRIu64
          " response_before_injection=%" PRIu64
          " core_ticks=%" PRIu64 " reply_boundary_ticks=%" PRIu64,
          g_state.configured ? 1u : 0u, static_prerequisites ? 1u : 0u,
          g_state.source_count, g_state.cores_per_cluster,
          g_state.network_mode, g_state.subnet_count,
          g_state.input_buffer_limit, g_state.noc_request_latency,
          g_state.dram_latency, g_state.configured_horizon_limit,
          g_state.simple_dram_model ? 1u : 0u,
          g_state.perfect_memory ? 1u : 0u,
          g_state.rt_perfect_memory ? 1u : 0u,
          g_state.unified_texture ? 1u : 0u,
          g_state.icnt_descriptors ? 1u : 0u, g_state.requests,
          g_state.responses, g_state.texture_requests,
          g_state.texture_responses,
          latency_text(g_state.min_response_latency, min_latency_buffer,
                       sizeof(min_latency_buffer)),
          latency_text(g_state.min_texture_response_latency,
                       min_texture_latency_buffer,
                       sizeof(min_texture_latency_buffer)),
          g_state.source_errors, g_state.sequence_errors,
          g_state.response_without_stamp,
          g_state.response_before_injection, g_state.core_ticks,
          g_state.reply_boundary_ticks);
  for (unsigned wi = 0; wi < kWindowCount; ++wi) {
    const uint64_t high_water = window_high_water(wi);
    const bool model_bound =
        kWindows[wi] <= g_state.configured_horizon_limit;
    const bool observed_capacity = high_water <= g_state.input_buffer_limit;
    fprintf(output,
            " window_%u_high_water=%" PRIu64
            " window_%u_model_bound=%u window_%u_observed_capacity=%u"
            " window_%u_dynamic_epochs=%" PRIu64,
            kWindows[wi], high_water, kWindows[wi], model_bound ? 1u : 0u,
            kWindows[wi], observed_capacity ? 1u : 0u, kWindows[wi],
            g_state.dynamic_windows[wi].epochs);
  }
  for (unsigned access = 0; access < NUM_MEM_ACCESS_TYPE; ++access) {
    if (g_state.access_requests[access] == 0 &&
        g_state.access_responses[access] == 0)
      continue;
    char access_latency_buffer[32];
    fprintf(output,
            " access_%s_requests=%" PRIu64 " access_%s_responses=%" PRIu64
            " access_%s_min_latency=%s",
            mem_access_type_str(static_cast<mem_access_type>(access)),
            g_state.access_requests[access],
            mem_access_type_str(static_cast<mem_access_type>(access)),
            g_state.access_responses[access],
            mem_access_type_str(static_cast<mem_access_type>(access)),
            latency_text(g_state.min_access_response_latency[access],
                         access_latency_buffer,
                         sizeof(access_latency_buffer)));
  }
  fprintf(output, "\n");
}

}  // namespace host_multi_sm_causal_window_shadow
