#ifndef HOST_MULTI_SM_CAUSAL_WINDOW_SHADOW_H
#define HOST_MULTI_SM_CAUSAL_WINDOW_SHADOW_H

#include <stdint.h>
#include <stdio.h>

// Observe-only qualification for the default-off multi-SM causal-window
// candidate.  None of these values may feed modeled scheduling decisions.
namespace host_multi_sm_causal_window_shadow {

extern const bool g_enabled;
inline bool enabled() { return g_enabled; }

void configure(unsigned source_count, unsigned cores_per_cluster,
               unsigned network_mode, unsigned subnet_count,
               unsigned input_buffer_limit, unsigned noc_request_latency,
               unsigned dram_latency, bool simple_dram_model,
               bool perfect_memory, bool rt_perfect_memory,
               bool unified_texture, bool icnt_descriptors);
void reset();

uint64_t record_request(uint64_t origin_cycle, unsigned source,
                        unsigned request_uid, unsigned access_type,
                        bool texture);
void record_response(uint64_t injection_cycle, uint64_t ready_cycle,
                     unsigned source, uint64_t source_sequence,
                     unsigned request_uid, unsigned access_type,
                     bool texture);
void record_unstamped_response();
void record_core_reply_boundary(bool reply_pending);
void report(FILE *output);

}  // namespace host_multi_sm_causal_window_shadow

#endif
