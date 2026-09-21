#ifndef HOST_SIM_PROFILE_H
#define HOST_SIM_PROFILE_H

#include <stdint.h>
#include <stdio.h>

namespace host_sim_profile {

enum cycle_stage {
  CYCLE_TOTAL = 0,
  CYCLE_CLOCK_SELECT,
  CYCLE_CORE_INGRESS,
  CYCLE_ICNT_REPLY,
  CYCLE_DRAM,
  CYCLE_L2,
  CYCLE_ICNT_TRANSFER,
  CYCLE_CORE,
  // Nested in the stages above; reported separately and not added to them.
  CYCLE_DETAILED_OBSERVATION,
  CYCLE_STAGE_COUNT
};

enum shader_stage {
  SHADER_TOTAL = 0,
  SHADER_WRITEBACK,
  SHADER_EXECUTE,
  SHADER_READ_OPERANDS,
  SHADER_ISSUE,
  SHADER_FRONTEND,
  // Functional-unit stages are nested in SHADER_EXECUTE.
  SHADER_RT_UNIT,
  SHADER_LDST_UNIT,
  SHADER_OTHER_UNIT,
  SHADER_STAGE_COUNT
};

enum sample_scope {
  SAMPLE_TOP_LEVEL = 0,
  SAMPLE_SHADER_STAGE,
  SAMPLE_FUNCTION_UNIT,
  SAMPLE_RESOURCE,
  SAMPLE_SCOPE_COUNT
};

bool enabled();
void begin_cycle();
bool sample_scope_active(sample_scope scope);
uint64_t thread_cpu_time_ns();

void reset(unsigned sm_count, unsigned cluster_count,
           unsigned l2_partition_count, unsigned dram_channel_count);
void record_cycle_stage(cycle_stage stage, uint64_t elapsed_ns);
void record_shader_stage(unsigned sid, shader_stage stage,
                         uint64_t elapsed_ns);
void record_sm_scan(unsigned sid, bool active, uint64_t elapsed_ns);
void record_cluster_ingress(unsigned cluster_id, uint64_t elapsed_ns);
void record_cluster_core(unsigned cluster_id, uint64_t elapsed_ns);
void record_l2_partition(unsigned partition_id, uint64_t elapsed_ns);
void record_dram_channel(unsigned channel_id, uint64_t elapsed_ns);
void record_active_sms(unsigned active_sms, unsigned configured_sms);
void record_driver_loop(uint64_t elapsed_ns);
void report(FILE *output);

}  // namespace host_sim_profile

#endif
