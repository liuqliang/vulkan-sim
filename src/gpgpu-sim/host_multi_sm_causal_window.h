#ifndef HOST_MULTI_SM_CAUSAL_WINDOW_H
#define HOST_MULTI_SM_CAUSAL_WINDOW_H

#include <stdio.h>

// Default-off behavior gate for the staged causal-window implementation.
// Protocol version 1 deliberately has a one-cycle horizon: it exercises the
// split request/reply-network boundary without changing modeled timing.  A
// larger horizon is never silently reduced to one.
namespace host_multi_sm_causal_window {

extern const bool g_enabled;
inline bool enabled() { return g_enabled; }

void configure(unsigned network_mode, unsigned subnet_count,
               unsigned cores_per_cluster, unsigned rop_latency,
               bool perfect_memory, bool rt_perfect_memory,
               bool unified_texture, bool icnt_descriptors,
               bool full_core_overlap, bool owner_local_execution);
void reset();
void record_protocol_tick();
void report(FILE *output);

}  // namespace host_multi_sm_causal_window

#endif
