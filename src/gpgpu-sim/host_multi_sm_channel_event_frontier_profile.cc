#include "host_multi_sm_channel_event_frontier_profile.h"

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <vector>

namespace host_multi_sm_channel_event_frontier_profile {
namespace {

bool read_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

const char *read_output_path_once() {
  const char *value = getenv(
      "VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE_OUTPUT");
  return value == NULL || value[0] == '\0' ? NULL : value;
}

struct histogram {
  histogram() { clear(); }

  void clear() {
    samples = 0;
    sum = 0;
    max = 0;
    for (unsigned i = 0; i < 64; ++i) bins[i] = 0;
  }

  void add(uint64_t value) {
    unsigned bin = 0;
    uint64_t remaining = value;
    while (remaining != 0 && bin < 63) {
      ++bin;
      remaining >>= 1;
    }
    ++bins[bin];
    ++samples;
    sum += value;
    if (value > max) max = value;
  }

  uint64_t percentile_upper(unsigned percentile) const {
    if (samples == 0) return 0;
    const uint64_t target =
        (samples * static_cast<uint64_t>(percentile) + 99) / 100;
    uint64_t cumulative = 0;
    for (unsigned bin = 0; bin < 64; ++bin) {
      cumulative += bins[bin];
      if (cumulative < target) continue;
      if (bin == 0) return 0;
      if (bin == 63) return UINT64_MAX;
      return (1ULL << bin) - 1;
    }
    return max;
  }

  uint64_t samples;
  uint64_t sum;
  uint64_t max;
  uint64_t bins[64];
};

struct channel_counter {
  channel_counter() { clear(); }

  void clear() {
    accepts = 0;
    blocks = 0;
    event_frontiers = 0;
    last_accept_clock_event = 0;
    last_accept_memory_event = 0;
    last_accept_dram_event = 0;
    memory_gap.clear();
    dram_gap.clear();
  }

  uint64_t accepts;
  uint64_t blocks;
  uint64_t event_frontiers;
  uint64_t last_accept_clock_event;
  uint64_t last_accept_memory_event;
  uint64_t last_accept_dram_event;
  histogram memory_gap;
  histogram dram_gap;
};

struct profile_state {
  profile_state() { clear(); }

  void clear() {
    configured = false;
    window_open = false;
    current_event_has_icnt = false;
    channel_count = 0;
    source_count = 0;
    sources_per_channel = 0;
    windows = 0;
    windows_without_reply = 0;
    clock_events = 0;
    memory_events = 0;
    dram_events = 0;
    l2_events = 0;
    icnt_events = 0;
    reply_ready_sources = 0;
    reply_accepts = 0;
    reply_blocks = 0;
    reply_event_frontiers = 0;
    blocked_event_frontiers = 0;
    atomic_frontiers = 0;
    last_reply_clock_event = 0;
    last_reply_memory_event = 0;
    last_reply_dram_event = 0;
    last_block_clock_event = 0;
    current_window_reply_frontiers = 0;
    current_window_atomic_frontiers = 0;
    global_memory_gap.clear();
    global_dram_gap.clear();
    window_reply_frontiers.clear();
    channels.clear();
  }

  bool configured;
  bool window_open;
  bool current_event_has_icnt;
  unsigned channel_count;
  unsigned source_count;
  unsigned sources_per_channel;
  uint64_t windows;
  uint64_t windows_without_reply;
  uint64_t clock_events;
  uint64_t memory_events;
  uint64_t dram_events;
  uint64_t l2_events;
  uint64_t icnt_events;
  uint64_t reply_ready_sources;
  uint64_t reply_accepts;
  uint64_t reply_blocks;
  uint64_t reply_event_frontiers;
  uint64_t blocked_event_frontiers;
  uint64_t atomic_frontiers;
  uint64_t last_reply_clock_event;
  uint64_t last_reply_memory_event;
  uint64_t last_reply_dram_event;
  uint64_t last_block_clock_event;
  uint64_t current_window_reply_frontiers;
  uint64_t current_window_atomic_frontiers;
  histogram global_memory_gap;
  histogram global_dram_gap;
  histogram window_reply_frontiers;
  std::vector<channel_counter> channels;
};

const bool g_enabled = read_enabled_once();
const char *const g_output_path = read_output_path_once();
bool g_output_initialized = false;
profile_state g_state;

void print_histogram(FILE *output, const char *scope, const char *metric,
                     int channel, const histogram &value) {
  const double mean = value.samples == 0
                          ? 0.0
                          : static_cast<double>(value.sum) /
                                static_cast<double>(value.samples);
  fprintf(output,
          "VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER "
          "kind=gap schema=1 scope=%s metric=%s channel=%d samples=%" PRIu64
          " sum=%" PRIu64 " mean=%.6f max=%" PRIu64
          " p50_upper=%" PRIu64 " p95_upper=%" PRIu64
          " p99_upper=%" PRIu64 "\n",
          scope, metric, channel, value.samples, value.sum, mean, value.max,
          value.percentile_upper(50), value.percentile_upper(95),
          value.percentile_upper(99));
}

}  // namespace

bool enabled() { return g_enabled; }

void reset() {
  if (!enabled()) return;
  g_state.clear();
}

void configure(bool causal_window_behavior_enabled,
               unsigned dram_channel_count,
               unsigned memory_sub_partition_count) {
  if (!enabled()) return;
  if (!causal_window_behavior_enabled || dram_channel_count == 0 ||
      memory_sub_partition_count == 0 ||
      memory_sub_partition_count % dram_channel_count != 0) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE "
            "requires the detailed causal-window behavior and an integral "
            "memory-sub-partition to DRAM-channel mapping\n");
    abort();
  }
  if (g_output_path != NULL) {
    FILE *probe = fopen(g_output_path, g_output_initialized ? "a" : "w");
    if (probe == NULL) {
      fprintf(stderr,
              "VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE_"
              "OUTPUT cannot open %s: %s\n",
              g_output_path, strerror(errno));
      abort();
    }
    fclose(probe);
    g_output_initialized = true;
  }
  g_state.configured = true;
  g_state.channel_count = dram_channel_count;
  g_state.source_count = memory_sub_partition_count;
  g_state.sources_per_channel =
      memory_sub_partition_count / dram_channel_count;
  g_state.channels.assign(dram_channel_count, channel_counter());
}

void begin_window() {
  if (!enabled()) return;
  assert(g_state.configured && !g_state.window_open);
  g_state.window_open = true;
  g_state.current_event_has_icnt = false;
  g_state.current_window_reply_frontiers = 0;
  g_state.current_window_atomic_frontiers = 0;
}

void record_clock_event(bool has_dram, bool has_l2, bool has_icnt) {
  if (!enabled()) return;
  assert(g_state.window_open);
  ++g_state.clock_events;
  g_state.current_event_has_icnt = has_icnt;
  if (has_dram || has_l2 || has_icnt) ++g_state.memory_events;
  if (has_dram) ++g_state.dram_events;
  if (has_l2) ++g_state.l2_events;
  if (has_icnt) ++g_state.icnt_events;
}

void record_reply(unsigned source, bool accepted) {
  if (!enabled()) return;
  assert(g_state.window_open && g_state.current_event_has_icnt);
  assert(source < g_state.source_count);
  const unsigned channel = source / g_state.sources_per_channel;
  assert(channel < g_state.channels.size());
  channel_counter &item = g_state.channels[channel];
  ++g_state.reply_ready_sources;
  if (!accepted) {
    ++g_state.reply_blocks;
    ++item.blocks;
    if (g_state.last_block_clock_event != g_state.clock_events) {
      ++g_state.blocked_event_frontiers;
      g_state.last_block_clock_event = g_state.clock_events;
    }
    return;
  }

  ++g_state.reply_accepts;
  ++item.accepts;
  if (g_state.last_reply_clock_event != g_state.clock_events) {
    ++g_state.reply_event_frontiers;
    ++g_state.current_window_reply_frontiers;
    if (g_state.last_reply_clock_event != 0) {
      g_state.global_memory_gap.add(g_state.memory_events -
                                    g_state.last_reply_memory_event);
      g_state.global_dram_gap.add(g_state.dram_events -
                                  g_state.last_reply_dram_event);
    }
    g_state.last_reply_clock_event = g_state.clock_events;
    g_state.last_reply_memory_event = g_state.memory_events;
    g_state.last_reply_dram_event = g_state.dram_events;
  }
  if (item.last_accept_clock_event != g_state.clock_events) {
    ++item.event_frontiers;
    if (item.last_accept_clock_event != 0) {
      item.memory_gap.add(g_state.memory_events -
                          item.last_accept_memory_event);
      item.dram_gap.add(g_state.dram_events - item.last_accept_dram_event);
    }
    item.last_accept_clock_event = g_state.clock_events;
    item.last_accept_memory_event = g_state.memory_events;
    item.last_accept_dram_event = g_state.dram_events;
  }
}

void record_atomic_frontier() {
  if (!enabled()) return;
  assert(g_state.window_open);
  ++g_state.atomic_frontiers;
  ++g_state.current_window_atomic_frontiers;
}

void end_window(bool accepted) {
  if (!enabled()) return;
  assert(g_state.window_open);
  if (!accepted) {
    assert(g_state.current_window_reply_frontiers == 0);
    assert(g_state.current_window_atomic_frontiers == 0);
    g_state.window_open = false;
    return;
  }
  ++g_state.windows;
  if (g_state.current_window_reply_frontiers == 0)
    ++g_state.windows_without_reply;
  g_state.window_reply_frontiers.add(
      g_state.current_window_reply_frontiers);
  g_state.window_open = false;
}

void report(FILE *fallback_output) {
  if (!enabled()) return;
  assert(g_state.configured && !g_state.window_open);
  assert(g_state.reply_ready_sources ==
         g_state.reply_accepts + g_state.reply_blocks);
  assert(g_state.reply_event_frontiers <= g_state.reply_accepts);
  assert(g_state.blocked_event_frontiers <= g_state.reply_blocks);
  assert(g_state.window_reply_frontiers.samples == g_state.windows);
  assert(g_state.window_reply_frontiers.sum ==
         g_state.reply_event_frontiers);
  uint64_t channel_accepts = 0;
  uint64_t channel_blocks = 0;
  uint64_t channel_event_frontiers = 0;
  for (unsigned channel = 0; channel < g_state.channels.size(); ++channel) {
    channel_accepts += g_state.channels[channel].accepts;
    channel_blocks += g_state.channels[channel].blocks;
    channel_event_frontiers += g_state.channels[channel].event_frontiers;
  }
  assert(channel_accepts == g_state.reply_accepts);
  assert(channel_blocks == g_state.reply_blocks);
  assert(channel_event_frontiers >= g_state.reply_event_frontiers);

  FILE *output = fallback_output;
  if (g_output_path != NULL) {
    output = fopen(g_output_path, "a");
    if (output == NULL) {
      fprintf(stderr,
              "VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE_"
              "OUTPUT cannot open %s: %s\n",
              g_output_path, strerror(errno));
      abort();
    }
  }
  if (output == NULL) return;

  fprintf(output,
          "VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER kind=summary "
          "schema=1 mode=observe_only channels=%u sources=%u "
          "sources_per_channel=%u windows=%" PRIu64
          " windows_without_reply=%" PRIu64 " clock_events=%" PRIu64
          " memory_events=%" PRIu64 " dram_events=%" PRIu64
          " l2_events=%" PRIu64 " icnt_events=%" PRIu64
          " reply_ready_sources=%" PRIu64 " reply_accepts=%" PRIu64
          " reply_blocks=%" PRIu64 " reply_event_frontiers=%" PRIu64
          " blocked_event_frontiers=%" PRIu64
          " atomic_frontiers=%" PRIu64
          " closure_ok=1 behavior_changed=0\n",
          g_state.channel_count, g_state.source_count,
          g_state.sources_per_channel, g_state.windows,
          g_state.windows_without_reply, g_state.clock_events,
          g_state.memory_events, g_state.dram_events, g_state.l2_events,
          g_state.icnt_events, g_state.reply_ready_sources,
          g_state.reply_accepts, g_state.reply_blocks,
          g_state.reply_event_frontiers, g_state.blocked_event_frontiers,
          g_state.atomic_frontiers);
  print_histogram(output, "global", "memory_event_gap", -1,
                  g_state.global_memory_gap);
  print_histogram(output, "global", "dram_event_gap", -1,
                  g_state.global_dram_gap);
  print_histogram(output, "window", "reply_event_frontiers", -1,
                  g_state.window_reply_frontiers);
  for (unsigned channel = 0; channel < g_state.channels.size(); ++channel) {
    const channel_counter &item = g_state.channels[channel];
    fprintf(output,
            "VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER kind=channel "
            "schema=1 channel=%u reply_accepts=%" PRIu64
            " reply_blocks=%" PRIu64 " event_frontiers=%" PRIu64 "\n",
            channel, item.accepts, item.blocks, item.event_frontiers);
    print_histogram(output, "channel", "memory_event_gap", channel,
                    item.memory_gap);
    print_histogram(output, "channel", "dram_event_gap", channel,
                    item.dram_gap);
  }
  fflush(output);
  if (output != fallback_output) fclose(output);
}

}  // namespace host_multi_sm_channel_event_frontier_profile
