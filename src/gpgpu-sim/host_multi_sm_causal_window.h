#ifndef HOST_MULTI_SM_CAUSAL_WINDOW_H
#define HOST_MULTI_SM_CAUSAL_WINDOW_H

#include <stdint.h>
#include <stdio.h>

// Default-off behavior gate for the staged causal-window implementation.
namespace host_multi_sm_causal_window {

extern const bool g_enabled;
inline bool enabled() { return g_enabled; }
unsigned horizon();
bool behavior_enabled();
bool worker_window_active();
uint64_t current_worker_cycle(uint64_t coordinator_cycle);
void set_worker_cycle(uint64_t cycle);
void clear_worker_cycle();

void configure(unsigned network_mode, unsigned subnet_count,
               unsigned cluster_count, unsigned cores_per_cluster,
               unsigned worker_count, unsigned noc_request_latency,
               unsigned dram_latency, bool simple_dram_model,
               bool perfect_memory, bool rt_perfect_memory,
               bool unified_texture, bool icnt_descriptors,
               bool full_core_overlap, bool owner_local_execution,
               bool static_owner_multiplex,
               bool power_enabled, bool host_profile_enabled,
               bool host_profile_window_compatible);
void reset();
void record_protocol_tick();
void record_atomic_completion_fence();
void begin_worker_window();
void end_worker_window(unsigned granted_core_ticks, unsigned executed_core_ticks,
                       bool ingress_capacity_fenced);
void report(FILE *output);

}  // namespace host_multi_sm_causal_window

#endif
