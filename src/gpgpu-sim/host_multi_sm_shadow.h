#ifndef HOST_MULTI_SM_SHADOW_H
#define HOST_MULTI_SM_SHADOW_H

#include <stdint.h>
#include <stdio.h>

// Serial-only observation support for the multi-SM host parallelism bring-up.
// This module does not defer or replay effects. It records the legacy serial
// order so later proposal/commit implementations have an exact oracle.
namespace host_multi_sm_shadow {

extern const bool g_enabled;
inline bool enabled() { return g_enabled; }
void reset();
void report(FILE *output);

void begin_core_tick(uint64_t cycle, unsigned cluster_count);
void end_core_tick();
void begin_sm(unsigned cluster_order_rank, unsigned core_order_rank,
              unsigned sid);
void end_sm();

void record_icnt_full(unsigned request_size, bool write, bool full);
void record_icnt_push(unsigned request_uid, unsigned access_type,
                      unsigned destination, unsigned packet_size,
                      uint64_t address);
void record_mem_fetch_uid(unsigned request_uid, unsigned sid, unsigned wid,
                          unsigned access_type, uint64_t address);
void record_global_instruction_delta(unsigned sid, unsigned active_count);
void record_global_instruction_last_update(unsigned sid);
void record_non_instruction_progress(unsigned sid);

}  // namespace host_multi_sm_shadow

#endif
