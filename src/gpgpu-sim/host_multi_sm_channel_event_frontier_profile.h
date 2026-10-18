#ifndef HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE_H
#define HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE_H

#include <stdio.h>

namespace host_multi_sm_channel_event_frontier_profile {

bool enabled();
void reset();
void configure(bool causal_window_behavior_enabled,
               unsigned dram_channel_count,
               unsigned memory_sub_partition_count);

void begin_window();
void record_clock_event(bool has_dram, bool has_l2, bool has_icnt);
void record_reply(unsigned source, bool accepted);
void record_atomic_frontier();
void end_window(bool accepted);

void report(FILE *fallback_output);

}  // namespace host_multi_sm_channel_event_frontier_profile

#endif
