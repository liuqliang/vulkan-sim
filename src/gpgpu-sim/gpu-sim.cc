#include "../cuda-sim/rtcore_replay_activity.h"
// Copyright (c) 2009-2011, Tor M. Aamodt, Wilson W.L. Fung, George L. Yuan,
// Ali Bakhoda, Andrew Turner, Ivan Sham
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "gpu-sim.h"

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include "zlib.h"

#include "dram.h"
#include "mem_fetch.h"
#include "shader.h"
#include "shader_trace.h"

#include <time.h>
#include "addrdec.h"
#include "delayqueue.h"
#include "dram.h"
#include "gpu-cache.h"
#include "gpu-misc.h"
#include "host_multi_sm_causal_window.h"
#include "host_multi_sm_causal_window_shadow.h"
#include "host_multi_sm_channel_event_frontier_profile.h"
#include "host_multi_sm_shadow.h"
#include "host_multi_sm_workers.h"
#include "host_sim_profile.h"
#include "icnt_wrapper.h"
#include "l2cache.h"
#include "shader.h"
#include "stat-tool.h"
#include "texture_unified_l1tex_candidate.h"

#include "../../libcuda/gpgpu_context.h"
#include "../abstract_hardware_model.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/memory.h"
#include "../cuda-sim/cuda_device_runtime.h"
#include "../cuda-sim/ptx-stats.h"
#include "../cuda-sim/ptx_ir.h"
#include "../cuda-sim/rtcore_v05_execution_policy.h"
#include "../cuda-sim/rtcore_pmu_observer_interface.h"
#include "../cuda-sim/rtcore_simulator_profile.h"
#include "../debug.h"
#include "../gpgpusim_entrypoint.h"
#include "../statwrapper.h"
#include "../trace.h"
#include "mem_latency_stat.h"
#include "power_stat.h"
#include "stats.h"
#include "visualizer.h"

#ifdef GPGPUSIM_POWER_MODEL
#include "power_interface.h"
#else
class gpgpu_sim_wrapper {};
#endif

#include <stdio.h>
#include <string.h>
#include <iostream>
#include <sstream>
#include <string>

#define MAX(a, b) (((a) > (b)) ? (a) : (b))

bool g_interactive_debugger_enabled = false;

tr1_hash_map<new_addr_type, unsigned> address_random_interleaving;

/* Clock Domains */

#define CORE 0x01
#define L2 0x02
#define DRAM 0x04
#define ICNT 0x08

#define MEM_LATENCY_STAT_IMPL

#include "mem_latency_stat.h"

void power_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpuwattch_xml_file", OPT_CSTR,
                         &g_power_config_name, "GPUWattch XML file",
                         "gpuwattch.xml");

  option_parser_register(opp, "-power_simulation_enabled", OPT_BOOL,
                         &g_power_simulation_enabled,
                         "Turn on power simulator (1=On, 0=Off)", "0");

  option_parser_register(opp, "-power_per_cycle_dump", OPT_BOOL,
                         &g_power_per_cycle_dump,
                         "Dump detailed power output each cycle", "0");

  // Output Data Formats
  option_parser_register(
      opp, "-power_trace_enabled", OPT_BOOL, &g_power_trace_enabled,
      "produce a file for the power trace (1=On, 0=Off)", "0");

  option_parser_register(
      opp, "-power_trace_zlevel", OPT_INT32, &g_power_trace_zlevel,
      "Compression level of the power trace output log (0=no comp, 9=highest)",
      "6");

  option_parser_register(
      opp, "-steady_power_levels_enabled", OPT_BOOL,
      &g_steady_power_levels_enabled,
      "produce a file for the steady power levels (1=On, 0=Off)", "0");

  option_parser_register(opp, "-steady_state_definition", OPT_CSTR,
                         &gpu_steady_state_definition,
                         "allowed deviation:number of samples", "8:4");
}

void memory_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_perf_sim_memcpy", OPT_BOOL,
                         &m_perf_sim_memcpy, "Fill the L2 cache on memcpy",
                         "1");
  option_parser_register(opp, "-gpgpu_simple_dram_model", OPT_BOOL,
                         &simple_dram_model,
                         "simple_dram_model with fixed latency and BW", "0");
  option_parser_register(opp, "-gpgpu_dram_scheduler", OPT_INT32,
                         &scheduler_type, "0 = fifo, 1 = FR-FCFS (defaul)",
                         "1");
  option_parser_register(opp, "-gpgpu_dram_partition_queues", OPT_CSTR,
                         &gpgpu_L2_queue_config, "i2$:$2d:d2$:$2i", "8:8:8:8");

  option_parser_register(opp, "-l2_ideal", OPT_BOOL, &l2_ideal,
                         "Use a ideal L2 cache that always hit", "0");
  option_parser_register(opp, "-gpgpu_cache:dl2", OPT_CSTR,
                         &m_L2_config.m_config_string,
                         "unified banked L2 data cache config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq>}",
                         "64:128:8,L:B:m:N,A:16:4,4");
  option_parser_register(opp, "-gpgpu_cache:dl2_texture_only", OPT_BOOL,
                         &m_L2_texure_only, "L2 cache used for texture only",
                         "1");
  option_parser_register(
      opp, "-gpgpu_n_mem", OPT_UINT32, &m_n_mem,
      "number of memory modules (e.g. memory controllers) in gpu", "8");
  option_parser_register(opp, "-gpgpu_n_sub_partition_per_mchannel", OPT_UINT32,
                         &m_n_sub_partition_per_memory_channel,
                         "number of memory subpartition in each memory module",
                         "1");
  option_parser_register(opp, "-gpgpu_n_mem_per_ctrlr", OPT_UINT32,
                         &gpu_n_mem_per_ctrlr,
                         "number of memory chips per memory controller", "1");
  option_parser_register(opp, "-gpgpu_memlatency_stat", OPT_INT32,
                         &gpgpu_memlatency_stat,
                         "track and display latency statistics 0x2 enables MC, "
                         "0x4 enables queue logs",
                         "0");
  option_parser_register(opp, "-gpgpu_frfcfs_dram_sched_queue_size", OPT_INT32,
                         &gpgpu_frfcfs_dram_sched_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(opp, "-gpgpu_dram_return_queue_size", OPT_INT32,
                         &gpgpu_dram_return_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(opp, "-gpgpu_dram_buswidth", OPT_UINT32, &busW,
                         "default = 4 bytes (8 bytes per cycle at DDR)", "4");
  option_parser_register(
      opp, "-gpgpu_dram_burst_length", OPT_UINT32, &BL,
      "Burst length of each DRAM request (default = 4 data bus cycle)", "4");
  option_parser_register(opp, "-dram_data_command_freq_ratio", OPT_UINT32,
                         &data_command_freq_ratio,
                         "Frequency ratio between DRAM data bus and command "
                         "bus (default = 2 times, i.e. DDR)",
                         "2");
  option_parser_register(
      opp, "-gpgpu_dram_timing_opt", OPT_CSTR, &gpgpu_dram_timing_opt,
      "DRAM timing parameters = "
      "{nbk:tCCD:tRRD:tRCD:tRAS:tRP:tRC:CL:WL:tCDLR:tWR:nbkgrp:tCCDL:tRTPL}",
      "4:2:8:12:21:13:34:9:4:5:13:1:0:0");
  option_parser_register(opp, "-gpgpu_l2_rop_latency", OPT_UINT32, &rop_latency,
                         "ROP queue latency (default 85)", "85");
  option_parser_register(opp, "-dram_latency", OPT_UINT32, &dram_latency,
                         "DRAM latency (default 30)", "30");
  option_parser_register(opp, "-dram_dual_bus_interface", OPT_UINT32,
                         &dual_bus_interface,
                         "dual_bus_interface (default = 0) ", "0");
  option_parser_register(opp, "-dram_bnk_indexing_policy", OPT_UINT32,
                         &dram_bnk_indexing_policy,
                         "dram_bnk_indexing_policy (0 = normal indexing, 1 = "
                         "Xoring with the higher bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_bnkgrp_indexing_policy", OPT_UINT32,
                         &dram_bnkgrp_indexing_policy,
                         "dram_bnkgrp_indexing_policy (0 = take higher bits, 1 "
                         "= take lower bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_seperate_write_queue_enable", OPT_BOOL,
                         &seperate_write_queue_enabled,
                         "Seperate_Write_Queue_Enable", "0");
  option_parser_register(opp, "-dram_write_queue_size", OPT_CSTR,
                         &write_queue_size_opt, "Write_Queue_Size", "32:28:16");
  option_parser_register(
      opp, "-dram_elimnate_rw_turnaround", OPT_BOOL, &elimnate_rw_turnaround,
      "elimnate_rw_turnaround i.e set tWTR and tRTW = 0", "0");
  option_parser_register(opp, "-icnt_flit_size", OPT_UINT32, &icnt_flit_size,
                         "icnt_flit_size", "32");
  m_address_mapping.addrdec_setoption(opp);
}

void shader_core_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_simd_model", OPT_INT32, &model,
                         "1 = post-dominator", "1");
  option_parser_register(opp, "-gpgpu_simd_rec_time_out", OPT_INT32, &rec_time_out,
                         "-1 = no reconvergence time out", "-1");
  option_parser_register(opp, "-gpgpu_simd_rec_size", OPT_INT32, &num_rec_entries,
                         "number of physical entries in the reconvergence table", "32");
  option_parser_register(opp, "-gpgpu_simd_st_size", OPT_INT32, &num_st_entries,
                         "number of physical entries in the splits table", "33");
  option_parser_register(opp, "-gpgpu_simd_rec_replacement", OPT_INT32, &rec_replacement,
                         "reconvergence table replacement policy", "0");
  option_parser_register(opp, "-gpgpu_simd_st_replacement", OPT_INT32, &st_replacement,
                         "splits table replacement policy", "0");
  option_parser_register(
      opp, "-gpgpu_shader_core_pipeline", OPT_CSTR,
      &gpgpu_shader_core_pipeline_opt,
      "shader core pipeline config, i.e., {<nthread>:<warpsize>}", "1024:32");
  option_parser_register(opp, "-gpgpu_tex_cache:l1", OPT_CSTR,
                         &m_L1T_config.m_config_string,
                         "per-shader L1 texture cache  (READ-ONLY) config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq>:<rf>}",
                         "8:128:5,L:R:m:N,F:128:4,128:2");
  option_parser_register(
      opp, "-gpgpu_tex_result_latency", OPT_UINT32,
      &gpgpu_tex_result_latency,
      "pipelined fixed latency from a ready L1 texture result to the LSU "
      "result FIFO (default = 0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_const_cache:l1", OPT_CSTR, &m_L1C_config.m_config_string,
      "per-shader L1 constant memory cache  (READ-ONLY) config "
      " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>,<mshr>:<N>:<"
      "merge>,<mq>} ",
      "64:64:2,L:R:f:N,A:2:32,4");
  option_parser_register(
      opp, "-gpgpu_rt_cache:l1", OPT_CSTR, &m_L0C_config.m_config_string,
      "per-shader L1 constant memory cache  (READ-ONLY) config "
      " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>,<mshr>:<N>:<"
      "merge>,<mq>} ",
      "64:64:2,L:R:f:N,A:2:32,4");
  option_parser_register(
      opp, "-gpgpu_rt_use_l1", OPT_BOOL, &m_rt_use_l1d,
      "use existing L1 cache instead of dedicated L0 cache ",
      "1");
  option_parser_register(
      opp, "-gpgpu_rt_perfect_mem", OPT_BOOL, &m_rt_perfect_mem,
      "assume 0 latency BVH accesses ",
      "0");
  option_parser_register(
      opp, "-gpgpu_rt_coherence_engine", OPT_BOOL, &m_rt_coherence_engine,
      "enable coherency engine (ray sorting) ",
      "0");
  option_parser_register(
      opp, "-gpgpu_rt_coherence_engine_config", OPT_CSTR, &m_rt_coherence_engine_config_str,
      "max cycles, hash ",
      "100, d");
  option_parser_register(
      opp, "-gpgpu_rt_disable_rt_cache", OPT_BOOL, &bypassL0Complet,
      "bypass RT cache and connect RT unit directly to interconnect ",
      "0");
  option_parser_register(
      opp, "-gpgpu_rt_max_warps", OPT_UINT32, &m_rt_max_warps,
      "max number of warps concurrently in one rt core ",
      "0");
  option_parser_register(
      opp, "-gpgpu_rt_ccs_rows_per_sm", OPT_UINT32, &m_rt_ccs_rows_per_sm,
      "continuation control store rows reserved per shader core ",
      "8");
  option_parser_register(
      opp, "-gpgpu_rt_max_mshr", OPT_UINT32, &m_rt_max_mshr_entries,
      "max number of MSHR entries in RT unit ",
      "32");
  option_parser_register(
      opp, "-gpgpu_rt_coalesce_warps", OPT_BOOL, &m_rt_coalesce_warps,
      "try to coalesce memory requests between warps ",
      "0");
  option_parser_register(
      opp, "-gpgpu_rt_intersection_latency", OPT_CSTR, &m_rt_intersection_latency_str,
      "latency of pipelined intersection tests (7 types)",
      "0,0,0,0,0,0,0");
  option_parser_register(
      opp, "-gpgpu_rt_intersection_table_type", OPT_UINT32, &m_rt_intersection_table_type,
      "type of intersection table",
      "0");
  option_parser_register(opp, "-gpgpu_cache:il1", OPT_CSTR,
                         &m_L1I_config.m_config_string,
                         "shader L1 instruction cache config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq>} ",
                         "4:256:4,L:R:f:N,A:2:32,4");
  option_parser_register(opp, "-gpgpu_cache:dl1", OPT_CSTR,
                         &m_L1D_config.m_config_string,
                         "per-shader L1 data cache config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_l1_banks", OPT_UINT32,
                         &m_L1D_config.l1_banks, "The number of L1 cache banks",
                         "1");
  option_parser_register(opp, "-gpgpu_l1_banks_byte_interleaving", OPT_UINT32,
                         &m_L1D_config.l1_banks_byte_interleaving,
                         "l1 banks byte interleaving granularity", "32");
  option_parser_register(opp, "-gpgpu_l1_banks_hashing_function", OPT_UINT32,
                         &m_L1D_config.l1_banks_hashing_function,
                         "l1 banks hashing function", "0");
  option_parser_register(opp, "-gpgpu_l1_latency", OPT_UINT32,
                         &m_L1D_config.l1_latency, "L1 Hit Latency", "1");
  option_parser_register(opp, "-gpgpu_smem_latency", OPT_UINT32, &smem_latency,
                         "smem Latency", "3");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefL1", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefL1,
                         "per-shader L1 data cache config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefShared", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefShared,
                         "per-shader L1 data cache config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_gmem_skip_L1D", OPT_BOOL, &gmem_skip_L1D,
                         "global memory access skip L1D cache (implements "
                         "-Xptxas -dlcm=cg, default=no skip)",
                         "0");

  option_parser_register(opp, "-gpgpu_perfect_mem", OPT_BOOL,
                         &gpgpu_perfect_mem,
                         "enable perfect memory mode (no cache miss)", "0");
  option_parser_register(
      opp, "-n_regfile_gating_group", OPT_UINT32, &n_regfile_gating_group,
      "group of lanes that should be read/written together)", "4");
  option_parser_register(
      opp, "-gpgpu_clock_gated_reg_file", OPT_BOOL, &gpgpu_clock_gated_reg_file,
      "enable clock gated reg file for power calculations", "0");
  option_parser_register(
      opp, "-gpgpu_clock_gated_lanes", OPT_BOOL, &gpgpu_clock_gated_lanes,
      "enable clock gated lanes for power calculations", "0");
  option_parser_register(opp, "-gpgpu_shader_registers", OPT_UINT32,
                         &gpgpu_shader_registers,
                         "Number of registers per shader core. Limits number "
                         "of concurrent CTAs. (default 8192)",
                         "8192");
  option_parser_register(
      opp, "-gpgpu_registers_per_block", OPT_UINT32, &gpgpu_registers_per_block,
      "Maximum number of registers per CTA. (default 8192)", "8192");
  option_parser_register(opp, "-gpgpu_ignore_resources_limitation", OPT_BOOL,
                         &gpgpu_ignore_resources_limitation,
                         "gpgpu_ignore_resources_limitation (default 0)", "0");
  option_parser_register(
      opp, "-gpgpu_shader_cta", OPT_UINT32, &max_cta_per_core,
      "Maximum number of concurrent CTAs in shader (default 8)", "8");
  option_parser_register(
      opp, "-gpgpu_num_cta_barriers", OPT_UINT32, &max_barriers_per_cta,
      "Maximum number of named barriers per CTA (default 16)", "16");
  option_parser_register(opp, "-gpgpu_n_clusters", OPT_UINT32, &n_simt_clusters,
                         "number of processing clusters", "10");
  option_parser_register(opp, "-gpgpu_n_cores_per_cluster", OPT_UINT32,
                         &n_simt_cores_per_cluster,
                         "number of simd cores per cluster", "3");
  option_parser_register(opp, "-gpgpu_n_cluster_ejection_buffer_size",
                         OPT_UINT32, &n_simt_ejection_buffer_size,
                         "number of packets in ejection buffer", "8");
  option_parser_register(
      opp, "-gpgpu_n_ldst_response_buffer_size", OPT_UINT32,
      &ldst_unit_response_queue_size,
      "number of response packets in ld/st unit ejection buffer", "2");
  option_parser_register(
      opp, "-gpgpu_shmem_per_block", OPT_UINT32, &gpgpu_shmem_per_block,
      "Size of shared memory per thread block or CTA (default 48kB)", "49152");
  option_parser_register(
      opp, "-gpgpu_shmem_size", OPT_UINT32, &gpgpu_shmem_size,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_adaptive_cache_config", OPT_UINT32,
                         &adaptive_cache_config, "adaptive_cache_config", "0");
  option_parser_register(
      opp, "-gpgpu_shmem_sizeDefault", OPT_UINT32, &gpgpu_shmem_sizeDefault,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(
      opp, "-gpgpu_shmem_size_PrefL1", OPT_UINT32, &gpgpu_shmem_sizePrefL1,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_shmem_size_PrefShared", OPT_UINT32,
                         &gpgpu_shmem_sizePrefShared,
                         "Size of shared memory per shader core (default 16kB)",
                         "16384");
  option_parser_register(
      opp, "-gpgpu_shmem_num_banks", OPT_UINT32, &num_shmem_bank,
      "Number of banks in the shared memory in each shader core (default 16)",
      "16");
  option_parser_register(
      opp, "-gpgpu_shmem_limited_broadcast", OPT_BOOL, &shmem_limited_broadcast,
      "Limit shared memory to do one broadcast per cycle (default on)", "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_mem_unit_ports", OPT_INT32, &mem_unit_ports,
      "The number of memory transactions allowed per core cycle", "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_warpdistro_shader", OPT_INT32, &gpgpu_warpdistro_shader,
      "Specify which shader core to collect the warp size distribution from",
      "-1");
  option_parser_register(
      opp, "-gpgpu_warp_issue_shader", OPT_INT32, &gpgpu_warp_issue_shader,
      "Specify which shader core to collect the warp issue distribution from",
      "0");
  option_parser_register(opp, "-gpgpu_local_mem_map", OPT_BOOL,
                         &gpgpu_local_mem_map,
                         "Mapping from local memory space address to simulated "
                         "GPU physical address space (default = enabled)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_reg_banks", OPT_INT32,
                         &gpgpu_num_reg_banks,
                         "Number of register banks (default = 8)", "8");
  option_parser_register(
      opp, "-gpgpu_reg_bank_use_warp_id", OPT_BOOL, &gpgpu_reg_bank_use_warp_id,
      "Use warp ID in mapping registers to banks (default = off)", "0");
  option_parser_register(opp, "-gpgpu_sub_core_model", OPT_BOOL,
                         &sub_core_model,
                         "Sub Core Volta/Pascal model (default = off)", "0");
  option_parser_register(opp, "-gpgpu_enable_specialized_operand_collector",
                         OPT_BOOL, &enable_specialized_operand_collector,
                         "enable_specialized_operand_collector", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sp,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_dp,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sfu,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_int",
                         OPT_INT32, &gpgpu_operand_collector_num_units_int,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_tensor_core",
                         OPT_INT32,
                         &gpgpu_operand_collector_num_units_tensor_core,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_units_mem,
                         "number of collector units (default = 2)", "2");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_units_gen,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_in_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_in_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_out_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_out_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_coalesce_arch", OPT_INT32,
                         &gpgpu_coalesce_arch,
                         "Coalescing arch (GT200 = 13, Fermi = 20)", "13");
  option_parser_register(opp, "-gpgpu_num_sched_per_core", OPT_INT32,
                         &gpgpu_num_sched_per_core,
                         "Number of warp schedulers per core", "1");
  option_parser_register(opp, "-gpgpu_max_insn_issue_per_warp", OPT_INT32,
                         &gpgpu_max_insn_issue_per_warp,
                         "Max number of instructions that can be issued per "
                         "warp in one cycle by scheduler (either 1 or 2)",
                         "2");
  option_parser_register(opp, "-gpgpu_dual_issue_diff_exec_units", OPT_BOOL,
                         &gpgpu_dual_issue_diff_exec_units,
                         "should dual issue use two different execution unit "
                         "resources (Default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_simt_core_sim_order", OPT_INT32,
                         &simt_core_sim_order,
                         "Select the simulation order of cores in a cluster "
                         "(0=Fix, 1=Round-Robin)",
                         "1");
  option_parser_register(
      opp, "-gpgpu_pipeline_widths", OPT_CSTR, &pipeline_widths_string,
      "Pipeline widths "
      "ID_OC_SP,ID_OC_DP,ID_OC_INT,ID_OC_SFU,ID_OC_MEM,OC_EX_SP,OC_EX_DP,OC_EX_"
      "INT,OC_EX_SFU,OC_EX_MEM,EX_WB,ID_OC_TENSOR_CORE,OC_EX_TENSOR_CORE,ID_OC_RT,OC_EX_RT",
      "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1");
  option_parser_register(opp, "-gpgpu_tensor_core_avail", OPT_INT32,
                         &gpgpu_tensor_core_avail,
                         "Tensor Core Available (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sp_units", OPT_INT32,
                         &gpgpu_num_sp_units, "Number of SP units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_dp_units", OPT_INT32,
                         &gpgpu_num_dp_units, "Number of DP units (default=0)",
                         "0");
  option_parser_register(opp, "-gpgpu_num_int_units", OPT_INT32,
                         &gpgpu_num_int_units,
                         "Number of INT units (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sfu_units", OPT_INT32,
                         &gpgpu_num_sfu_units, "Number of SF units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_tensor_core_units", OPT_INT32,
                         &gpgpu_num_tensor_core_units,
                         "Number of tensor_core units (default=1)", "0");
  option_parser_register(opp, "-gpgpu_num_rt_core_units", OPT_INT32,
                         &gpgpu_num_rt_core_units,
                         "Number of rt core units (default=1)", "1");
  option_parser_register(
      opp, "-gpgpu_num_mem_units", OPT_INT32, &gpgpu_num_mem_units,
      "Number if ldst units (default=1) WARNING: not hooked up to anything",
      "1");
  option_parser_register(
      opp, "-gpgpu_scheduler", OPT_CSTR, &gpgpu_scheduler_string,
      "Scheduler configuration: < lrr | gto | two_level_active > "
      "If "
      "two_level_active:<num_active_warps>:<inner_prioritization>:<outer_"
      "prioritization>"
      "For complete list of prioritization values see shader.h enum "
      "scheduler_prioritization_type"
      "Default: gto",
      "gto");

  option_parser_register(
      opp, "-gpgpu_concurrent_kernel_sm", OPT_BOOL, &gpgpu_concurrent_kernel_sm,
      "Support concurrent kernels on a SM (default = disabled)", "0");
  option_parser_register(opp, "-gpgpu_perfect_inst_const_cache", OPT_BOOL,
                         &perfect_inst_const_cache,
                         "perfect inst and const cache mode, so all inst and "
                         "const hits in the cache(default = disabled)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_inst_fetch_throughput", OPT_INT32, &inst_fetch_throughput,
      "the number of fetched intruction per warp each cycle", "1");
  option_parser_register(opp, "-gpgpu_reg_file_port_throughput", OPT_INT32,
                         &reg_file_port_throughput,
                         "the number ports of the register file", "1");

  for (unsigned j = 0; j < SPECIALIZED_UNIT_NUM; ++j) {
    std::stringstream ss;
    ss << "-specialized_unit_" << j + 1;
    option_parser_register(opp, ss.str().c_str(), OPT_CSTR,
                           &specialized_unit_string[j],
                           "specialized unit config"
                           " {<enabled>,<num_units>:<latency>:<initiation>,<ID_"
                           "OC_SPEC>:<OC_EX_SPEC>,<NAME>}",
                           "0,4,4,4,4,BRA");
  }
}

void gpgpu_sim_config::reg_options(option_parser_t opp) {
  gpgpu_functional_sim_config::reg_options(opp);
  m_shader_config.reg_options(opp);
  m_memory_config.reg_options(opp);
  power_config::reg_options(opp);
  option_parser_register(opp, "-gpgpu_intermittent_stats", OPT_BOOL, &gpu_intermittent_stats,
                         "print intermittent stats", "0");
  option_parser_register(opp, "-gpgpu_intermittent_stats_freq", OPT_INT64, &gpu_intermittent_stats_freq,
                         "intermittent stats frequency", "10000");
  option_parser_register(opp, "-gpgpu_max_cycle", OPT_INT64, &gpu_max_cycle_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_insn", OPT_INT64, &gpu_max_insn_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_cta", OPT_INT32, &gpu_max_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_completed_cta", OPT_INT32,
                         &gpu_max_completed_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(
      opp, "-gpgpu_runtime_stat", OPT_CSTR, &gpgpu_runtime_stat,
      "display runtime statistics such as dram utilization {<freq>:<flag>}",
      "10000:0");
  option_parser_register(opp, "-liveness_message_freq", OPT_INT64,
                         &liveness_message_freq,
                         "Minimum number of seconds between simulation "
                         "liveness messages (0 = always print)",
                         "1");
  option_parser_register(opp, "-gpgpu_compute_capability_major", OPT_UINT32,
                         &gpgpu_compute_capability_major,
                         "Major compute capability version number", "7");
  option_parser_register(opp, "-gpgpu_compute_capability_minor", OPT_UINT32,
                         &gpgpu_compute_capability_minor,
                         "Minor compute capability version number", "0");
  option_parser_register(opp, "-gpgpu_flush_l1_cache", OPT_BOOL,
                         &gpgpu_flush_l1_cache,
                         "Flush L1 cache at the end of each kernel call", "0");
  option_parser_register(opp, "-gpgpu_flush_l2_cache", OPT_BOOL,
                         &gpgpu_flush_l2_cache,
                         "Flush L2 cache at the end of each kernel call", "0");
  option_parser_register(
      opp, "-gpgpu_deadlock_detect", OPT_BOOL, &gpu_deadlock_detect,
      "Stop the simulation at deadlock (1=on (default), 0=off)", "1");
  option_parser_register(
      opp, "-gpgpu_ptx_instruction_classification", OPT_INT32,
      &(gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification),
      "if enabled will classify ptx instruction types per kernel (Max 255 "
      "kernels now)",
      "0");
  option_parser_register(
      opp, "-gpgpu_ptx_sim_mode", OPT_INT32,
      &(gpgpu_ctx->func_sim->g_ptx_sim_mode),
      "Select between Performance (default) or Functional simulation (1)", "0");
  option_parser_register(opp, "-gpgpu_clock_domains", OPT_CSTR,
                         &gpgpu_clock_domains,
                         "Clock Domain Frequencies in MhZ {<Core Clock>:<ICNT "
                         "Clock>:<L2 Clock>:<DRAM Clock>}",
                         "500.0:2000.0:2000.0:2000.0");
  option_parser_register(
      opp, "-gpgpu_max_concurrent_kernel", OPT_INT32, &max_concurrent_kernel,
      "maximum kernels that can run concurrently on GPU", "8");
  option_parser_register(
      opp, "-gpgpu_cflog_interval", OPT_INT32, &gpgpu_cflog_interval,
      "Interval between each snapshot in control flow logger", "0");
  option_parser_register(opp, "-visualizer_enabled", OPT_BOOL,
                         &g_visualizer_enabled,
                         "Turn on visualizer output (1=On, 0=Off)", "1");
  option_parser_register(opp, "-visualizer_outputfile", OPT_CSTR,
                         &g_visualizer_filename,
                         "Specifies the output log file for visualizer", NULL);
  option_parser_register(
      opp, "-visualizer_zlevel", OPT_INT32, &g_visualizer_zlevel,
      "Compression level of the visualizer output log (0=no comp, 9=highest)",
      "6");
  option_parser_register(opp, "-gpgpu_stack_size_limit", OPT_INT32,
                         &stack_size_limit, "GPU thread stack size", "1024");
  option_parser_register(opp, "-gpgpu_heap_size_limit", OPT_INT32,
                         &heap_size_limit, "GPU malloc heap size ", "8388608");
  option_parser_register(opp, "-gpgpu_runtime_sync_depth_limit", OPT_INT32,
                         &runtime_sync_depth_limit,
                         "GPU device runtime synchronize depth", "2");
  option_parser_register(opp, "-gpgpu_runtime_pending_launch_count_limit",
                         OPT_INT32, &runtime_pending_launch_count_limit,
                         "GPU device runtime pending launch count", "2048");
  option_parser_register(opp, "-trace_enabled", OPT_BOOL, &Trace::enabled,
                         "Turn on traces", "0");
  option_parser_register(opp, "-trace_components", OPT_CSTR, &Trace::config_str,
                         "comma seperated list of traces to enable. "
                         "Complete list found in trace_streams.tup. "
                         "Default none",
                         "none");
  option_parser_register(
      opp, "-trace_sampling_core", OPT_INT32, &Trace::sampling_core,
      "The core which is printed using CORE_DPRINTF. Default 0", "0");
  option_parser_register(opp, "-trace_sampling_memory_partition", OPT_INT32,
                         &Trace::sampling_memory_partition,
                         "The memory partition which is printed using "
                         "MEMPART_DPRINTF. Default -1 (i.e. all)",
                         "-1");
  gpgpu_ctx->stats->ptx_file_line_stats_options(opp);

  // Jin: kernel launch latency
  option_parser_register(opp, "-gpgpu_kernel_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_kernel_launch_latency),
                         "Kernel launch latency in cycles. Default: 0", "0");
  option_parser_register(opp, "-gpgpu_cdp_enabled", OPT_BOOL,
                         &(gpgpu_ctx->device_runtime->g_cdp_enabled),
                         "Turn on CDP", "0");

  option_parser_register(opp, "-gpgpu_TB_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_TB_launch_latency),
                         "thread block launch latency in cycles. Default: 0",
                         "0");
  option_parser_register(opp, "-gpgpu_max_simulated_rt_kernels", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_max_sim_rt_kernels),
                         "Max simulated kernels, used to limit how many frames we render. Default: 0",
                         "0");
}

/////////////////////////////////////////////////////////////////////////////

void increment_x_then_y_then_z(dim3 &i, const dim3 &bound) {
  i.x++;
  if (i.x >= bound.x) {
    i.x = 0;
    i.y++;
    if (i.y >= bound.y) {
      i.y = 0;
      if (i.z < bound.z) i.z++;
    }
  }
}

void gpgpu_sim::launch(kernel_info_t *kinfo) {
  kinfo->seal_rt_execution_contract();
  const rtcore::megakernel::LaunchStatus mode_status =
      kinfo->rt_execution_contract().launch_status();
  if (mode_status != rtcore::megakernel::LaunchStatus::ok) {
    fprintf(stderr,
            "GPGPU-Sim RTCORE_KERNEL_EXECUTION_MODE_FAULT "
            "kernel_uid=%u mode=%s fault=%s\n",
            kinfo->get_uid(), kinfo->rt_execution_contract().name(),
            rtcore::megakernel::status_name(mode_status));
    abort();
  }
  unsigned cta_size = kinfo->threads_per_cta();
  if (cta_size > m_shader_config->n_thread_per_shader) {
    printf(
        "Execution error: Shader kernel CTA (block) size is too large for "
        "microarch config.\n");
    printf("                 CTA size (x*y*z) = %u, max supported = %u\n",
           cta_size, m_shader_config->n_thread_per_shader);
    printf(
        "                 => either change -gpgpu_shader argument in "
        "gpgpusim.config file or\n");
    printf(
        "                 modify the CUDA source to decrease the kernel block "
        "size.\n");
    abort();
  }
  unsigned n = 0;
  for (n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done()) {
      m_running_kernels[n] = kinfo;
      break;
    }
  }
  assert(n < m_running_kernels.size());
}

bool gpgpu_sim::can_start_kernel() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done())
      return true;
  }
  return false;
}

bool gpgpu_sim::hit_max_cta_count() const {
  if (m_config.gpu_max_cta_opt != 0) {
    if ((gpu_tot_issued_cta + m_total_cta_launched) >= m_config.gpu_max_cta_opt)
      return true;
  }
  return false;
}

bool gpgpu_sim::kernel_more_cta_left(kernel_info_t *kernel) const {
  if (hit_max_cta_count()) return false;

  if (kernel && !kernel->no_more_ctas_to_run()) return true;

  return false;
}

bool gpgpu_sim::get_more_cta_left() const {
  if (hit_max_cta_count()) return false;

  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if (m_running_kernels[n] && !m_running_kernels[n]->no_more_ctas_to_run())
      return true;
  }
  return false;
}

void gpgpu_sim::decrement_kernel_latency() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if (m_running_kernels[n] && m_running_kernels[n]->m_kernel_TB_latency)
      m_running_kernels[n]->m_kernel_TB_latency--;
  }
}

kernel_info_t *gpgpu_sim::select_kernel() {
  if (m_running_kernels[m_last_issued_kernel] &&
      !m_running_kernels[m_last_issued_kernel]->no_more_ctas_to_run() &&
      !m_running_kernels[m_last_issued_kernel]->m_kernel_TB_latency) {
    unsigned launch_uid = m_running_kernels[m_last_issued_kernel]->get_uid();
    if (std::find(m_executed_kernel_uids.begin(), m_executed_kernel_uids.end(),
                  launch_uid) == m_executed_kernel_uids.end()) {
      m_running_kernels[m_last_issued_kernel]->start_cycle =
          gpu_sim_cycle + gpu_tot_sim_cycle;
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(
          m_running_kernels[m_last_issued_kernel]->name());
    }
    return m_running_kernels[m_last_issued_kernel];
  }

  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    unsigned idx =
        (n + m_last_issued_kernel + 1) % m_config.max_concurrent_kernel;
    if (kernel_more_cta_left(m_running_kernels[idx]) &&
        !m_running_kernels[idx]->m_kernel_TB_latency) {
      m_last_issued_kernel = idx;
      m_running_kernels[idx]->start_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      // record this kernel for stat print if it is the first time this kernel
      // is selected for execution
      unsigned launch_uid = m_running_kernels[idx]->get_uid();
      assert(std::find(m_executed_kernel_uids.begin(),
                       m_executed_kernel_uids.end(),
                       launch_uid) == m_executed_kernel_uids.end());
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(m_running_kernels[idx]->name());

      return m_running_kernels[idx];
    }
  }
  return NULL;
}

unsigned gpgpu_sim::finished_kernel() {
  if (m_finished_kernel.empty()) return 0;
  unsigned result = m_finished_kernel.front();
  m_finished_kernel.pop_front();
  return result;
}

void gpgpu_sim::set_kernel_done(kernel_info_t *kernel) {
  auto &allocation = kernel->vulkan_metadata;
  if(allocation.gpu_descriptor_table_address) {
    if(!get_global_memory()->release_simulator_backing_pages(allocation.gpu_descriptor_table_address,allocation.gpu_descriptor_table_bytes))abort();
    printf("GPU_DESCRIPTOR_TABLE_RELEASE kernel=%u base=0x%llx\n",kernel->get_uid(),(unsigned long long)allocation.gpu_descriptor_table_address);
    allocation.gpu_descriptor_table_address=0;
    allocation.gpu_descriptor_table_bytes=0;
  }
  if (allocation.sm_object_arena_mapped_bytes) {
    const bool released = get_global_memory()->release_simulator_backing_pages(
        allocation.sm_object_arena_base, allocation.sm_object_arena_mapped_bytes);
    if (!released) { fprintf(stderr, "SM_OBJECT arena release failed\n"); abort(); }
    printf("GPGPU-Sim SM_OBJECT_ARENA_RELEASE kernel=%u base=0x%llx mapped_bytes=%llu kernel_live_allocations=0\n",
           kernel->get_uid(), (unsigned long long)allocation.sm_object_arena_base,
           (unsigned long long)allocation.sm_object_arena_mapped_bytes);
    allocation.sm_object_arena_base = 0;
    allocation.sm_object_arena_mapped_bytes = 0;
  }
  unsigned uid = kernel->get_uid();
  m_finished_kernel.push_back(uid);
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); k++) {
    if (*k == kernel) {
      kernel->end_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      *k = NULL;
      break;
    }
  }
  assert(k != m_running_kernels.end());
}

void gpgpu_sim::stop_all_running_kernels() {
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); ++k) {
    if (*k != NULL) {       // If a kernel is active
      set_kernel_done(*k);  // Stop the kernel
      assert(*k == NULL);
    }
  }
}

void exec_gpgpu_sim::createSIMTCluster() {
  m_cluster = new simt_core_cluster *[m_shader_config->n_simt_clusters];
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i] =
        new exec_simt_core_cluster(this, i, m_shader_config, m_memory_config,
                                   m_shader_stats, m_memory_stats);
}

gpgpu_sim::gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
    : gpgpu_t(config, ctx), m_config(config) {
  gpgpu_ctx = ctx;
  m_shader_config = &m_config.m_shader_config;
  m_memory_config = &m_config.m_memory_config;
  ctx->ptx_parser->set_ptx_warp_size(m_shader_config);
  ptx_file_line_stats_create_exposed_latency_tracker(m_config.num_shader());

#ifdef GPGPUSIM_POWER_MODEL
  m_gpgpusim_wrapper = new gpgpu_sim_wrapper(config.g_power_simulation_enabled,
                                             config.g_power_config_name);
#endif

  m_shader_stats = new shader_core_stats(m_shader_config);
  m_memory_stats = new memory_stats_t(m_config.num_shader(), m_shader_config,
                                      m_memory_config, this);
  average_pipeline_duty_cycle = (float *)malloc(sizeof(float));
  active_sms = (float *)malloc(sizeof(float));
  m_power_stats =
      new power_stat_t(m_shader_config, average_pipeline_duty_cycle, active_sms,
                       m_shader_stats, m_memory_config, m_memory_stats);

  gpu_sim_insn = 0;
  gpu_tot_sim_insn = 0;
  m_non_instruction_progress = 0;
  m_last_non_instruction_progress = 0;
  m_non_instruction_progress_last_update = 0;
  m_non_instruction_progress_last_update_sid = 0;
  gpu_tot_issued_cta = 0;
  gpu_completed_cta = 0;
  m_total_cta_launched = 0;
  gpu_deadlock = false;

  gpu_stall_dramfull = 0;
  gpu_stall_icnt2sh = 0;
  partiton_reqs_in_parallel = 0;
  partiton_reqs_in_parallel_total = 0;
  partiton_reqs_in_parallel_util = 0;
  partiton_reqs_in_parallel_util_total = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_tot_sim_cycle_parition_util = 0;
  partiton_replys_in_parallel = 0;
  partiton_replys_in_parallel_total = 0;

  m_memory_partition_unit =
      new memory_partition_unit *[m_memory_config->m_n_mem];
  m_memory_sub_partition =
      new memory_sub_partition *[m_memory_config->m_n_mem_sub_partition];
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
    m_memory_partition_unit[i] =
        new memory_partition_unit(i, m_memory_config, m_memory_stats, this);
    for (unsigned p = 0;
         p < m_memory_config->m_n_sub_partition_per_memory_channel; p++) {
      unsigned submpid =
          i * m_memory_config->m_n_sub_partition_per_memory_channel + p;
      m_memory_sub_partition[submpid] =
          m_memory_partition_unit[i]->get_sub_partition(p);
    }
  }

  icnt_wrapper_init();
  icnt_create(m_shader_config->n_simt_clusters,
              m_memory_config->m_n_mem_sub_partition);

  time_vector_create(NUM_MEM_REQ_STAT);
  fprintf(stdout,
          "GPGPU-Sim uArch: performance model initialization complete.\n");

  m_running_kernels.resize(config.max_concurrent_kernel, NULL);
  m_last_issued_kernel = 0;
  m_last_cluster_issue = m_shader_config->n_simt_clusters -
                         1;  // this causes first launch to use simt cluster 0
  *average_pipeline_duty_cycle = 0;
  *active_sms = 0;

  last_liveness_message_time = 0;

  // Jin: functional simulation for CDP
  m_functional_sim = false;
  m_functional_sim_kernel = NULL;
}

int gpgpu_sim::shared_mem_size() const {
  return m_shader_config->gpgpu_shmem_size;
}

bool gpgpu_sim::print_intermittent_stats(unsigned long long cycle) const {
  if (m_config.gpu_intermittent_stats) {
    return cycle % m_config.gpu_intermittent_stats_freq == 0;
  }
  else {
    return false;
  }
}

int gpgpu_sim::shared_mem_per_block() const {
  return m_shader_config->gpgpu_shmem_per_block;
}

int gpgpu_sim::num_registers_per_core() const {
  return m_shader_config->gpgpu_shader_registers;
}

int gpgpu_sim::num_registers_per_block() const {
  return m_shader_config->gpgpu_registers_per_block;
}

int gpgpu_sim::wrp_size() const { return m_shader_config->warp_size; }

int gpgpu_sim::shader_clock() const { return m_config.core_freq / 1000; }

int gpgpu_sim::max_cta_per_core() const {
  return m_shader_config->max_cta_per_core;
}

int gpgpu_sim::get_max_cta(const kernel_info_t &k) const {
  return m_shader_config->max_cta(k);
}

void gpgpu_sim::set_prop(cudaDeviceProp *prop) { m_cuda_properties = prop; }

int gpgpu_sim::compute_capability_major() const {
  return m_config.gpgpu_compute_capability_major;
}

int gpgpu_sim::compute_capability_minor() const {
  return m_config.gpgpu_compute_capability_minor;
}

const struct cudaDeviceProp *gpgpu_sim::get_prop() const {
  return m_cuda_properties;
}

enum divergence_support_t gpgpu_sim::simd_model() const {
  return m_shader_config->model;
}

void gpgpu_sim_config::init_clock_domains(void) {
  sscanf(gpgpu_clock_domains, "%lf:%lf:%lf:%lf", &core_freq, &icnt_freq,
         &l2_freq, &dram_freq);
  core_freq = core_freq MhZ;
  icnt_freq = icnt_freq MhZ;
  l2_freq = l2_freq MhZ;
  dram_freq = dram_freq MhZ;
  core_period = 1 / core_freq;
  icnt_period = 1 / icnt_freq;
  dram_period = 1 / dram_freq;
  l2_period = 1 / l2_freq;
  printf("GPGPU-Sim uArch: clock freqs: %lf:%lf:%lf:%lf\n", core_freq,
         icnt_freq, l2_freq, dram_freq);
  printf("GPGPU-Sim uArch: clock periods: %.20lf:%.20lf:%.20lf:%.20lf\n",
         core_period, icnt_period, l2_period, dram_period);
}

void gpgpu_sim::reinit_clock_domains(void) {
  core_time = 0;
  dram_time = 0;
  icnt_time = 0;
  l2_time = 0;
}

bool gpgpu_sim::active() {
  if (m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt)
    return false;
  if (m_config.gpu_max_insn_opt &&
      (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt)
    return false;
  if (m_config.gpu_max_cta_opt &&
      (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt))
    return false;
  if (m_config.gpu_max_completed_cta_opt &&
      (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt))
    return false;
  if (m_config.gpu_deadlock_detect && gpu_deadlock) return false;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    if (m_cluster[i]->get_not_completed() > 0) return true;
  ;
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    if (m_memory_partition_unit[i]->busy() > 0) return true;
  ;
  if (icnt_busy()) return true;
  if (get_more_cta_left()) return true;
  return false;
}

unsigned long long gpgpu_sim::current_sim_cycle() const {
  return host_multi_sm_causal_window::current_worker_cycle(gpu_sim_cycle);
}

void gpgpu_sim::init() {
  // run a CUDA grid on the GPU microarchitecture simulator
  gpu_sim_cycle = 0;
  gpu_sim_insn = 0;

  max_st_entries = 0;
  max_rec_entries = 0;
  max_recvg_time = 0;
  triggered_timeouts = 0;
  gpu_st_spills = 0;
  gpu_st_fills = 0;
  gpu_rt_spills = 0;
  gpu_rt_fills = 0;
  gpu_st_fills_hits = 0;
  gpu_st_fills_misses = 0;
  gpu_rt_fills_hits = 0;
  gpu_rt_fills_misses = 0;

  last_gpu_sim_insn = 0;
  m_non_instruction_progress = 0;
  m_last_non_instruction_progress = 0;
  m_non_instruction_progress_last_update = 0;
  m_non_instruction_progress_last_update_sid = 0;
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;

  reinit_clock_domains();
  rtcore::replay_activity::configure(m_config.num_shader());
  host_sim_profile::reset(
      m_config.num_shader(), m_shader_config->n_simt_clusters,
      m_memory_config->m_n_mem_sub_partition, m_memory_config->m_n_mem);
  host_multi_sm_shadow::reset();
  host_multi_sm_causal_window_shadow::reset();
  host_multi_sm_causal_window_shadow::configure(
      m_shader_config->n_simt_clusters,
      m_shader_config->n_simt_cores_per_cluster, g_network_mode,
      icnt_configured_subnet_count(), icnt_configured_input_buffer_limit(),
      m_memory_config->rop_latency, m_memory_config->dram_latency,
      m_memory_config->simple_dram_model,
      m_shader_config->gpgpu_perfect_mem,
      m_shader_config->m_rt_perfect_mem,
      texture_unified_l1tex_candidate::enabled(),
      host_multi_sm_workers::icnt_descriptors_enabled());
  host_multi_sm_causal_window::reset();
  host_multi_sm_causal_window::configure(
      g_network_mode, icnt_configured_subnet_count(),
      m_shader_config->n_simt_clusters,
      m_shader_config->n_simt_cores_per_cluster,
      host_multi_sm_workers::worker_count(), m_memory_config->rop_latency,
      m_memory_config->dram_latency, m_memory_config->simple_dram_model,
      m_shader_config->gpgpu_perfect_mem,
      m_shader_config->m_rt_perfect_mem,
      texture_unified_l1tex_candidate::enabled(),
      host_multi_sm_workers::icnt_descriptors_enabled(),
      host_multi_sm_workers::full_core_overlap_enabled(),
      host_multi_sm_workers::owner_local_execution_enabled(),
      host_multi_sm_workers::owner_queue_static_candidate_enabled(),
      m_config.g_power_simulation_enabled, host_sim_profile::enabled(),
      host_sim_profile::causal_window_compatible());
  host_multi_sm_channel_event_frontier_profile::reset();
  host_multi_sm_channel_event_frontier_profile::configure(
      host_multi_sm_causal_window::behavior_enabled(),
      m_memory_config->m_n_mem,
      m_memory_config->m_n_mem_sub_partition);
  host_multi_sm_workers::reset();
  if (host_multi_sm_workers::enabled() &&
      (m_shader_config->n_simt_cores_per_cluster != 1 ||
       host_multi_sm_workers::worker_count() >
           m_shader_config->n_simt_clusters)) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_PARALLEL_CANDIDATE requires one core "
            "per cluster and no more workers than clusters\n");
    abort();
  }
  if (host_multi_sm_workers::frontend_overlap_enabled() &&
      (m_shader_config->inst_fetch_throughput < 1 ||
       host_multi_sm_shadow::enabled())) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_FRONTEND_OVERLAP_CANDIDATE requires "
            "positive instruction fetch throughput and shadow recording "
            "disabled\n");
    abort();
  }
  if (host_multi_sm_workers::full_frontend_overlap_enabled() &&
      !mem_fetch::host_multi_sm_relaxed_uid_enabled()) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_FULL_FRONTEND_OVERLAP_CANDIDATE "
            "requires VULKAN_SIM_HOST_MULTI_SM_RELAXED_UID_CANDIDATE=1\n");
    abort();
  }
  rtcore_configure_shader_continuation_owner_shards(
      m_config.num_shader(), m_shader_config->m_rt_ccs_rows_per_sm);
  rtcore_configure_uid_owner_shards(m_config.num_shader());
  if (host_multi_sm_workers::execution_overlap_enabled()) {
    // The full-core worker phase may first-touch different SMs at the same
    // time.  Materialize owner-keyed RT state while initialization is still
    // coordinator-only so workers never mutate a shared container's shape.
    rtcore_configure_handoff_shared_owner_services(
        m_config.num_shader(), m_shader_config);
    rtcore_configure_host_multi_sm_rt_owner_state(m_config.num_shader());
  }
  gpgpu_ctx->func_sim->set_param_gpgpu_num_shaders(m_config.num_shader());
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i]->reinit();
  m_shader_stats->new_grid();
  // initialize the control-flow, memory access, memory latency logger
  if (m_config.g_visualizer_enabled) {
    create_thread_CFlogger(gpgpu_ctx, m_config.num_shader(),
                           m_shader_config->n_thread_per_shader, 0,
                           m_config.gpgpu_cflog_interval);
  }
  shader_CTA_count_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
  if (m_config.gpgpu_cflog_interval != 0) {
    insn_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size);
    shader_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size,
                           m_config.gpgpu_cflog_interval);
    shader_mem_acc_create(m_config.num_shader(), m_memory_config->m_n_mem, 4,
                          m_config.gpgpu_cflog_interval);
    shader_mem_lat_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
    shader_cache_access_create(m_config.num_shader(), 3,
                               m_config.gpgpu_cflog_interval);
    set_spill_interval(m_config.gpgpu_cflog_interval * 40);
  }

  if (g_network_mode) icnt_init();

    // McPAT initialization function. Called on first launch of GPU
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    init_mcpat(m_config, m_gpgpusim_wrapper, m_config.gpu_stat_sample_freq,
               gpu_tot_sim_insn, gpu_sim_insn);
  }
#endif
}

void gpgpu_sim::update_stats() {
  m_memory_stats->memlatstat_lat_pw();
  gpu_tot_sim_cycle += gpu_sim_cycle;
  gpu_tot_sim_insn += gpu_sim_insn;
  gpu_tot_issued_cta += m_total_cta_launched;
  partiton_reqs_in_parallel_total += partiton_reqs_in_parallel;
  partiton_replys_in_parallel_total += partiton_replys_in_parallel;
  partiton_reqs_in_parallel_util_total += partiton_reqs_in_parallel_util;
  gpu_tot_sim_cycle_parition_util += gpu_sim_cycle_parition_util;
  gpu_tot_occupancy += gpu_occupancy;

  gpu_sim_cycle = 0;
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_sim_insn = 0;
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  gpu_occupancy = occupancy_stats();
}

void gpgpu_sim::print_stats() {
  gpgpu_ctx->stats->ptx_file_line_stats_write_file();
  gpu_print_stat();
  bool close_host_profile_output = false;
  FILE *host_profile_output = host_sim_profile::open_report_output(
      stdout, &close_host_profile_output);
  host_sim_profile::report(host_profile_output);
  host_multi_sm_shadow::report(host_profile_output);
  host_multi_sm_causal_window_shadow::report(host_profile_output);
  host_multi_sm_causal_window::report(host_profile_output);
  host_multi_sm_channel_event_frontier_profile::report(
      host_profile_output);
  for (unsigned channel = 0; channel < m_memory_config->m_n_mem; ++channel)
    m_memory_partition_unit[channel]->host_dram_event_report(host_profile_output);
  host_multi_sm_workers::report(host_profile_output);
  rtcore_report_host_multi_sm_uid_owner_shards(host_profile_output);
  mem_fetch::report_host_multi_sm_relaxed_uid(host_profile_output);
  fflush(host_profile_output);
  if (close_host_profile_output) fclose(host_profile_output);
  fflush(stdout);

  if (g_network_mode) {
    fprintf(stdout,
        "----------------------------Interconnect-DETAILS----------------------"
        "----------\n");
    icnt_display_stats();
    icnt_display_overall_stats();
    fprintf(stdout,
        "----------------------------END-of-Interconnect-DETAILS---------------"
        "----------\n");
  }
  fflush(stdout);
}

void gpgpu_sim::deadlock_check() {
  if (m_config.gpu_deadlock_detect && gpu_deadlock) {
    fflush(stdout);
    printf(
        "\n\nGPGPU-Sim uArch: ERROR ** deadlock detected: last writeback core "
        "%u @ gpu_sim_cycle %u (+ gpu_tot_sim_cycle %u) (%u cycles ago)\n",
        gpu_sim_insn_last_update_sid, (unsigned)gpu_sim_insn_last_update,
        (unsigned)(gpu_tot_sim_cycle - gpu_sim_cycle),
        (unsigned)(gpu_sim_cycle - gpu_sim_insn_last_update));
    printf(
        "GPGPU-Sim uArch: DEADLOCK  last non-instruction progress core %u "
        "@ gpu_sim_cycle %u (%u cycles ago), progress_epoch=%llu\n",
        m_non_instruction_progress_last_update_sid,
        (unsigned)m_non_instruction_progress_last_update,
        (unsigned)(gpu_sim_cycle - m_non_instruction_progress_last_update),
        m_non_instruction_progress);
    unsigned num_cores = 0;
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      unsigned not_completed = m_cluster[i]->get_not_completed();
      if (not_completed) {
        if (!num_cores) {
          printf(
              "GPGPU-Sim uArch: DEADLOCK  shader cores no longer committing "
              "instructions [core(# threads)]:\n");
          printf("GPGPU-Sim uArch: DEADLOCK  ");
          const unsigned diagnostic_sid =
              i * m_shader_config->n_simt_cores_per_cluster;
          dump_pipeline((0x40 | 0x4 | 0x1), diagnostic_sid, 0);
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores < 8) {
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores >= 8) {
          printf(" + others ... ");
        }
        num_cores += m_shader_config->n_simt_cores_per_cluster;
      }
    }
    printf("\n");
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      bool busy = m_memory_partition_unit[i]->busy();
      if (busy)
        printf("GPGPU-Sim uArch DEADLOCK:  memory partition %u busy\n", i);
    }
    if (icnt_busy()) {
      printf("GPGPU-Sim uArch DEADLOCK:  iterconnect contains traffic\n");
      icnt_display_state(stdout);
    }
    printf(
        "\nRe-run the simulator in gdb and use debug routines in .gdbinit to "
        "debug this\n");
    fflush(stdout);
    abort();
  }
}

void gpgpu_sim::record_non_instruction_progress(unsigned sid) {
  if (host_multi_sm_shadow::enabled())
    host_multi_sm_shadow::record_non_instruction_progress(sid);
  if (host_multi_sm_workers::enabled()) {
    const bool proposed =
        host_multi_sm_workers::propose_non_instruction_progress(sid);
    assert(proposed);
    return;
  }
  m_non_instruction_progress++;
  m_non_instruction_progress_last_update = gpu_sim_cycle;
  m_non_instruction_progress_last_update_sid = sid;
}

/// printing the names and uids of a set of executed kernels (usually there is
/// only one)
std::string gpgpu_sim::executed_kernel_info_string() {
  std::stringstream statout;

  statout << "kernel_name = ";
  for (unsigned int k = 0; k < m_executed_kernel_names.size(); k++) {
    statout << m_executed_kernel_names[k] << " ";
  }
  statout << std::endl;
  statout << "kernel_launch_uid = ";
  for (unsigned int k = 0; k < m_executed_kernel_uids.size(); k++) {
    statout << m_executed_kernel_uids[k] << " ";
  }
  statout << std::endl;

  return statout.str();
}
void gpgpu_sim::set_cache_config(std::string kernel_name,
                                 FuncCache cacheConfig) {
  m_special_cache_config[kernel_name] = cacheConfig;
}

FuncCache gpgpu_sim::get_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return iter->second;
    }
  }
  return (FuncCache)0;
}

bool gpgpu_sim::has_special_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return true;
    }
  }
  return false;
}

void gpgpu_sim::set_cache_config(std::string kernel_name) {
  if (has_special_cache_config(kernel_name)) {
    change_cache_config(get_cache_config(kernel_name));
  } else {
    change_cache_config(FuncCachePreferNone);
  }
}

void gpgpu_sim::change_cache_config(FuncCache cache_config) {
  if (cache_config != m_shader_config->m_L1D_config.get_cache_status()) {
    printf("FLUSH L1 Cache at configuration change between kernels\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      m_cluster[i]->cache_invalidate();
    }
  }

  switch (cache_config) {
    case FuncCachePreferNone:
      m_shader_config->m_L1D_config.init(
          m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
      m_shader_config->gpgpu_shmem_size =
          m_shader_config->gpgpu_shmem_sizeDefault;
      break;
    case FuncCachePreferL1:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefL1 == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefL1 == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;

      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefL1,
            FuncCachePreferL1);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefL1;
      }
      break;
    case FuncCachePreferShared:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefShared == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefShared == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;
      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefShared,
            FuncCachePreferShared);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefShared;
      }
      break;
    default:
      break;
  }
}

void gpgpu_sim::clear_executed_kernel_info() {
  m_executed_kernel_names.clear();
  m_executed_kernel_uids.clear();
}
void gpgpu_sim::gpu_print_stat() {
  FILE *statfout = stdout;

  std::string kernel_info_str = executed_kernel_info_string();
  fprintf(statfout, "%s", kernel_info_str.c_str());

  fprintf(statfout, "gpu_sim_cycle = %lld\n", gpu_sim_cycle);
  fprintf(statfout, "gpu_sim_insn = %lld\n", gpu_sim_insn);
  fprintf(statfout, "gpu_ipc = %12.4f\n", (float)gpu_sim_insn / gpu_sim_cycle);
  fprintf(statfout, "gpu_tot_sim_cycle = %lld\n", gpu_tot_sim_cycle + gpu_sim_cycle);
  fprintf(statfout, "gpu_tot_sim_insn = %lld\n", gpu_tot_sim_insn + gpu_sim_insn);
  fprintf(statfout, "gpu_tot_ipc = %12.4f\n", (float)(gpu_tot_sim_insn + gpu_sim_insn) /
                                       (gpu_tot_sim_cycle + gpu_sim_cycle));
  fprintf(statfout, "gpu_tot_issued_cta = %lld\n",
         gpu_tot_issued_cta + m_total_cta_launched);
  fprintf(statfout, "gpu_occupancy = %.4f%% \n", gpu_occupancy.get_occ_fraction() * 100);
  fprintf(statfout, "gpu_tot_occupancy = %.4f%% \n",
         (gpu_occupancy + gpu_tot_occupancy).get_occ_fraction() * 100);

  fprintf(statfout, "max_total_param_size = %llu\n",
          gpgpu_ctx->device_runtime->g_max_total_param_size);


  // AWARE Stats
  fprintf(statfout, "splits_table_push_back = %d\n", splits_table_push_back);
  fprintf(statfout, "splits_table_update_active_entry = %d\n", splits_table_update_active_entry);
  fprintf(statfout, "max_recvg_time = %lld\n", max_recvg_time);
  fprintf(statfout, "max_st entries = %lld\n", max_st_entries);
  fprintf(statfout, "max_rec entries = %lld\n", max_rec_entries);
  fprintf(statfout, "triggered_timeouts = %lld\n", triggered_timeouts);
  fprintf(statfout, "gpu_st_spills = %lld\n", gpu_st_spills);
  fprintf(statfout, "gpu_rt_spills = %lld\n", gpu_rt_spills);
  fprintf(statfout, "gpu_st_fills = %lld\n", gpu_st_fills);
  fprintf(statfout, "gpu_rt_fills = %lld\n", gpu_rt_fills);
  fprintf(statfout, "gpu_st_fills_hits = %lld\n", gpu_st_fills_hits);
  fprintf(statfout, "gpu_st_fills_misses = %lld\n", gpu_st_fills_misses);
  fprintf(statfout, "gpu_rt_fills_hits = %lld\n", gpu_rt_fills_hits );
  fprintf(statfout, "gpu_rt_fills_misses = %lld\n", gpu_rt_fills_misses);

  double avg_st_entries = m_shader_stats->compue_distribution_avg(m_shader_stats->st_size_distro);
  fprintf(statfout, "avg_st_entries = %f\n", avg_st_entries);
  double avg_rt_entries = m_shader_stats->compue_distribution_avg(m_shader_stats->rt_size_distro);
  fprintf(statfout, "avg_rt_entries = %f\n", avg_rt_entries);

  m_shader_stats->print_reuse_distribution_avg();
  // performance counter for stalls due to congestion.
  fprintf(statfout, "gpu_stall_dramfull = %d\n", gpu_stall_dramfull);
  fprintf(statfout, "gpu_stall_icnt2sh    = %d\n", gpu_stall_icnt2sh);

  // printf("partiton_reqs_in_parallel = %lld\n", partiton_reqs_in_parallel);
  // printf("partiton_reqs_in_parallel_total    = %lld\n",
  // partiton_reqs_in_parallel_total );
  fprintf(statfout, "partiton_level_parallism = %12.4f\n",
         (float)partiton_reqs_in_parallel / gpu_sim_cycle);
  fprintf(statfout, "partiton_level_parallism_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel + partiton_reqs_in_parallel_total) /
             (gpu_tot_sim_cycle + gpu_sim_cycle));
  // printf("partiton_reqs_in_parallel_util = %lld\n",
  // partiton_reqs_in_parallel_util);
  // printf("partiton_reqs_in_parallel_util_total    = %lld\n",
  // partiton_reqs_in_parallel_util_total ); printf("gpu_sim_cycle_parition_util
  // = %lld\n", gpu_sim_cycle_parition_util);
  // printf("gpu_tot_sim_cycle_parition_util    = %lld\n",
  // gpu_tot_sim_cycle_parition_util );
  printf("partiton_level_parallism_util = %12.4f\n",
         (float)partiton_reqs_in_parallel_util / gpu_sim_cycle_parition_util);
  printf("partiton_level_parallism_util_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel_util +
                 partiton_reqs_in_parallel_util_total) /
             (gpu_sim_cycle_parition_util + gpu_tot_sim_cycle_parition_util));
  // printf("partiton_replys_in_parallel = %lld\n",
  // partiton_replys_in_parallel); printf("partiton_replys_in_parallel_total =
  // %lld\n", partiton_replys_in_parallel_total );
  printf("L2_BW  = %12.4f GB/Sec\n",
         ((float)(partiton_replys_in_parallel * 32) /
          (gpu_sim_cycle * m_config.icnt_period)) /
             1000000000);
  printf("L2_BW_total  = %12.4f GB/Sec\n",
         ((float)((partiton_replys_in_parallel +
                   partiton_replys_in_parallel_total) *
                  32) /
          ((gpu_tot_sim_cycle + gpu_sim_cycle) * m_config.icnt_period)) /
             1000000000);

  time_t curr_time;
  time(&curr_time);
  unsigned long long elapsed_time =
      MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
  fprintf(statfout, "gpu_total_sim_rate=%u\n",
         (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time));

  // shader_print_l1_miss_stat( stdout );
  shader_print_cache_stats(statfout);
  fflush(statfout);

  cache_stats core_cache_stats;
  core_cache_stats.clear();
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_cache_stats(core_cache_stats);
  }
  fprintf(statfout, "\nTotal_core_cache_stats:\n");
  core_cache_stats.print_stats(statfout, "Total_core_cache_stats_breakdown");
  fprintf(statfout, "\nTotal_core_cache_fail_stats:\n");
  core_cache_stats.print_fail_stats(statfout,
                                    "Total_core_cache_fail_stats_breakdown");
  shader_print_scheduler_stat(statfout, false);

  m_shader_stats->print(statfout);
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    m_gpgpusim_wrapper->print_power_kernel_stats(
        gpu_sim_cycle, gpu_tot_sim_cycle, gpu_tot_sim_insn + gpu_sim_insn,
        kernel_info_str, true);
    mcpat_reset_perf_count(m_gpgpusim_wrapper);
  }
#endif

  // performance counter that are not local to one shader
  m_memory_stats->memlatstat_print(m_memory_config->m_n_mem,
                                   m_memory_config->nbk);
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    m_memory_partition_unit[i]->print(statfout);

  // L2 cache stats
  if (!m_memory_config->m_L2_config.disabled()) {
    cache_stats l2_stats;
    struct cache_sub_stats l2_css;
    struct cache_sub_stats total_l2_css;
    l2_stats.clear();
    l2_css.clear();
    total_l2_css.clear();

    fprintf(statfout, "\n========= L2 cache stats =========\n");
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      m_memory_sub_partition[i]->accumulate_L2cache_stats(l2_stats);
      m_memory_sub_partition[i]->get_L2cache_sub_stats(l2_css);

      fprintf(statfout,
              "L2_cache_bank[%d]: Access = %llu, Miss = %llu, Miss_rate = "
              "%.3lf, Pending_hits = %llu, Reservation_fails = %llu\n",
              i, l2_css.accesses, l2_css.misses,
              (double)l2_css.misses / (double)l2_css.accesses,
              l2_css.pending_hits, l2_css.res_fails);

      total_l2_css += l2_css;
    }
    fflush(statfout);
    if (!m_memory_config->m_L2_config.disabled() &&
        m_memory_config->m_L2_config.get_num_lines()) {
      // L2c_print_cache_stat();
      fprintf(statfout, "L2_total_cache_accesses = %llu\n", total_l2_css.accesses);
      fprintf(statfout, "L2_total_cache_misses = %llu\n", total_l2_css.misses);
      if (total_l2_css.accesses > 0)
        fprintf(statfout, "L2_total_cache_miss_rate = %.4lf\n",
               (double)total_l2_css.misses / (double)total_l2_css.accesses);
      fprintf(statfout, "L2_total_cache_pending_hits = %llu\n", total_l2_css.pending_hits);
      fprintf(statfout, "L2_total_cache_reservation_fails = %llu\n",
             total_l2_css.res_fails);
      fprintf(statfout, "L2_total_cache_breakdown:\n");
      l2_stats.print_stats(statfout, "L2_cache_stats_breakdown");
      fprintf(statfout, "L2_total_cache_reservation_fail_breakdown:\n");
      l2_stats.print_fail_stats(statfout, "L2_cache_stats_fail_breakdown");
      total_l2_css.print_port_stats(statfout, "L2_cache");
    }
  }

  if (m_config.gpgpu_cflog_interval != 0) {
    spill_log_to_file(statfout, 1, gpu_sim_cycle);
    insn_warp_occ_print(statfout);
  }
  if (gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification) {
    StatDisp(gpgpu_ctx->func_sim->g_inst_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
    StatDisp(gpgpu_ctx->func_sim->g_inst_op_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
  }
    
  fprintf(statfout, "Ray tracing memory access distribution: \n");
  for (unsigned i=0; i<static_cast<int>(TransactionType::UNDEFINED); i++) {
      fprintf(statfout, "%d\t", gpgpu_ctx->func_sim->g_rt_mem_access_type[i]);
  }
  fprintf(statfout, "\n");

  fprintf(statfout, "rt_num_hits = %d\n", gpgpu_ctx->func_sim->g_rt_num_hits);
  fprintf(statfout, "rt_num_any_hits = %d\n", gpgpu_ctx->func_sim->g_rt_num_any_hits);
  fprintf(statfout, "rt_n_anyhit_rays = %d\n", gpgpu_ctx->func_sim->g_n_anyhit_rays);
  fprintf(statfout, "rt_n_closesthit_rays = %d\n", gpgpu_ctx->func_sim->g_n_closesthit_rays);
  fprintf(statfout, "rt_n_total_rays = %d\n", gpgpu_ctx->func_sim->g_n_closesthit_rays + gpgpu_ctx->func_sim->g_n_anyhit_rays);
  fprintf(statfout, "rt_max_tree_depth = %d\n", gpgpu_ctx->func_sim->g_max_tree_depth);
  fprintf(statfout, "rt_max_nodes_per_ray = %d\n", gpgpu_ctx->func_sim->g_max_nodes_per_ray);
  fprintf(statfout, "rt_tot_nodes_per_ray = %d\n", gpgpu_ctx->func_sim->g_tot_nodes_per_ray);
  fprintf(statfout, "rt_avg_nodes_per_ray = %f\n", (float)gpgpu_ctx->func_sim->g_tot_nodes_per_ray/(gpgpu_ctx->func_sim->g_n_closesthit_rays + gpgpu_ctx->func_sim->g_n_anyhit_rays));
  fprintf(statfout, "g_inst_type_latency = ");
  for (unsigned i=0; i<28; i++) {
    fprintf(statfout, "%lld ", gpgpu_ctx->func_sim->g_inst_type_latency[i]);
  }
  fprintf(statfout, "\n");
  fprintf(statfout, "inst_class_by_shader\n");
  for (unsigned i=0; i<16; i++) {
    fprintf(statfout, "%d:", i);
    for (unsigned j=0; j<20; j++) {
      fprintf(statfout, "%d\t", gpgpu_ctx->func_sim->g_inst_class_stat[i][j]);
    }
    fprintf(statfout, "\n");
  }

#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    m_gpgpusim_wrapper->detect_print_steady_state(
        1, gpu_tot_sim_insn + gpu_sim_insn);
  }
#endif

  // Interconnect power stat print
  long total_simt_to_mem = 0;
  long total_mem_to_simt = 0;
  long temp_stm = 0;
  long temp_mts = 0;
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_icnt_stats(temp_stm, temp_mts);
    total_simt_to_mem += temp_stm;
    total_mem_to_simt += temp_mts;
  }
  fprintf(statfout, "\nicnt_total_pkts_mem_to_simt=%ld\n", total_mem_to_simt);
  fprintf(statfout, "icnt_total_pkts_simt_to_mem=%ld\n", total_simt_to_mem);

  time_vector_print();
  fflush(statfout);

  clear_executed_kernel_info();
}

// performance counter that are not local to one shader
unsigned gpgpu_sim::threads_per_core() const {
  return m_shader_config->n_thread_per_shader;
}

void shader_core_ctx::mem_instruction_stats(const warp_inst_t &inst) {
  unsigned active_count = inst.active_count();
  // this breaks some encapsulation: the is_[space] functions, if you change
  // those, change this.
  switch (inst.space.get_type()) {
    case undefined_space:
    case reg_space:
      break;
    case shared_space:
      m_stats->gpgpu_n_shmem_insn += active_count;
      break;
    case sstarr_space:
      m_stats->gpgpu_n_sstarr_insn += active_count;
      break;
    case const_space:
      m_stats->gpgpu_n_const_insn += active_count;
      break;
    case param_space_kernel:
    case param_space_local:
      m_stats->gpgpu_n_param_insn += active_count;
      break;
    case tex_space:
      m_stats->gpgpu_n_tex_insn += active_count;
      break;
    case global_space:
      if (inst.is_store())
        m_stats->gpgpu_n_global_store_insn += active_count;
      else
        m_stats->gpgpu_n_global_load_insn += active_count;
      break;
    case local_space:
      if (inst.is_store())
        m_stats->gpgpu_n_local_store_insn += active_count;
      else
        m_stats->gpgpu_n_local_load_insn += active_count;
      break;
    default:
      abort();
  }
}

void shader_core_ctx::rt_mem_instruction_stats(const warp_inst_t &inst) {
  unsigned active_count = inst.active_count();
  m_stats->gpgpu_n_rt_insn += active_count;

  for (unsigned i=0; i<m_config->warp_size; i++) {
    m_stats->gpgpu_n_rt_access_insn += inst.mem_list_length(i);
  }
}

bool shader_core_ctx::can_issue_1block(kernel_info_t &kernel) {
  // Jin: concurrent kernels on one SM
  if (m_config->gpgpu_concurrent_kernel_sm) {
    if (m_config->max_cta(kernel) < 1) return false;

    return occupy_shader_resource_1block(kernel, false);
  } else {
    const gpgpu_ptx_sim_info *kernel_info =
        ptx_sim_kernel_info(kernel.entry());
    if (!rtcore_handoff_shared_capacity_allows_cta(kernel_info->smem)) {
      return false;
    }
    const unsigned ccs_depth_class =
        kernel.vulkan_metadata.continuation.version == 1
            ? kernel.vulkan_metadata.continuation.ccs_depth_class
            : 0;
    if (ccs_depth_class != 0) {
      const unsigned padded_threads =
          ((kernel.threads_per_cta() + m_config->warp_size - 1) /
           m_config->warp_size) * m_config->warp_size;
      const unsigned rows_per_cta = padded_threads / m_config->warp_size;
      const unsigned ccs_rows_capacity = m_config->m_rt_ccs_rows_per_sm;
      const unsigned ccs_lane_depth_capacity =
          ccs_rows_capacity * m_config->warp_size * 8;
      if (m_occupied_rtcore_ccs_rows + rows_per_cta > ccs_rows_capacity ||
          m_occupied_rtcore_ccs_lane_depth_entries +
                  padded_threads * ccs_depth_class >
              ccs_lane_depth_capacity) {
        return false;
      }
    }
    return (get_n_active_cta() < m_config->max_cta(kernel));
  }
}

int shader_core_ctx::find_available_hwtid(unsigned int cta_size, bool occupy) {
  unsigned int step;
  for (step = 0; step < m_config->n_thread_per_shader; step += cta_size) {
    unsigned int hw_tid;
    for (hw_tid = step; hw_tid < step + cta_size; hw_tid++) {
      if (m_occupied_hwtid.test(hw_tid)) break;
    }
    if (hw_tid == step + cta_size)  // consecutive non-active
      break;
  }
  if (step >= m_config->n_thread_per_shader)  // didn't find
    return -1;
  else {
    if (occupy) {
      for (unsigned hw_tid = step; hw_tid < step + cta_size; hw_tid++)
        m_occupied_hwtid.set(hw_tid);
    }
    return step;
  }
}

bool shader_core_ctx::occupy_shader_resource_1block(kernel_info_t &k,
                                                    bool occupy) {
  unsigned threads_per_cta = k.threads_per_cta();
  const class function_info *kernel = k.entry();
  unsigned int padded_cta_size = threads_per_cta;
  unsigned int warp_size = m_config->warp_size;
  if (padded_cta_size % warp_size)
    padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

  if (m_occupied_n_threads + padded_cta_size > m_config->n_thread_per_shader)
    return false;

  if (find_available_hwtid(padded_cta_size, false) == -1) return false;

  const struct gpgpu_ptx_sim_info *kernel_info = ptx_sim_kernel_info(kernel);

  if (m_occupied_shmem + kernel_info->smem > m_config->gpgpu_shmem_size)
    return false;
  if (!rtcore_handoff_shared_capacity_allows_cta(kernel_info->smem))
    return false;

  unsigned int used_regs = padded_cta_size * ((kernel_info->regs + 3) & ~3);
  if (m_occupied_regs + used_regs > m_config->gpgpu_shader_registers)
    return false;

  if (m_occupied_ctas + 1 > m_config->max_cta_per_core) return false;

  const unsigned ccs_depth_class =
      k.vulkan_metadata.continuation.version == 1
          ? k.vulkan_metadata.continuation.ccs_depth_class
          : 0;
  const unsigned ccs_rows =
      ccs_depth_class == 0 ? 0 : padded_cta_size / warp_size;
  const unsigned ccs_lane_depth_entries =
      padded_cta_size * ccs_depth_class;
  const unsigned ccs_rows_capacity = m_config->m_rt_ccs_rows_per_sm;
  const unsigned ccs_lane_depth_capacity =
      ccs_rows_capacity * warp_size * 8;
  if (m_occupied_rtcore_ccs_rows + ccs_rows > ccs_rows_capacity ||
      m_occupied_rtcore_ccs_lane_depth_entries +
              ccs_lane_depth_entries >
          ccs_lane_depth_capacity)
    return false;

  if (occupy) {
    m_occupied_n_threads += padded_cta_size;
    m_occupied_shmem += kernel_info->smem;
    m_occupied_regs += (padded_cta_size * ((kernel_info->regs + 3) & ~3));
    m_occupied_ctas++;
    m_occupied_rtcore_ccs_rows += ccs_rows;
    m_occupied_rtcore_ccs_lane_depth_entries += ccs_lane_depth_entries;

    if (ccs_rows != 0) {
      printf("GPGPU-Sim RTCORE_KHR_CCS_CTA_ADMIT kernel_uid=%u "
             "rows=%u depth_class=%u lane_depth_entries=%u "
             "occupied_rows=%u occupied_lane_depth_entries=%u "
             "authority=kernel_resource_descriptor\n",
             k.get_uid(), ccs_rows, ccs_depth_class,
             ccs_lane_depth_entries, m_occupied_rtcore_ccs_rows,
             m_occupied_rtcore_ccs_lane_depth_entries);
    }

    SHADER_DPRINTF(LIVENESS,
                   "GPGPU-Sim uArch: Occupied %u threads, %u shared mem, %u "
                   "registers, %u ctas\n",
                   m_occupied_n_threads, m_occupied_shmem, m_occupied_regs,
                   m_occupied_ctas);
  }

  return true;
}

void shader_core_ctx::release_shader_resource_1block(unsigned hw_ctaid,
                                                     kernel_info_t &k) {
  if (m_config->gpgpu_concurrent_kernel_sm) {
    unsigned threads_per_cta = k.threads_per_cta();
    const class function_info *kernel = k.entry();
    unsigned int padded_cta_size = threads_per_cta;
    unsigned int warp_size = m_config->warp_size;
    if (padded_cta_size % warp_size)
      padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

    assert(m_occupied_n_threads >= padded_cta_size);
    m_occupied_n_threads -= padded_cta_size;

    int start_thread = m_occupied_cta_to_hwtid[hw_ctaid];

    for (unsigned hwtid = start_thread; hwtid < start_thread + padded_cta_size;
         hwtid++)
      m_occupied_hwtid.reset(hwtid);
    m_occupied_cta_to_hwtid.erase(hw_ctaid);

    const struct gpgpu_ptx_sim_info *kernel_info = ptx_sim_kernel_info(kernel);

    assert(m_occupied_shmem >= (unsigned int)kernel_info->smem);
    m_occupied_shmem -= kernel_info->smem;

    unsigned int used_regs = padded_cta_size * ((kernel_info->regs + 3) & ~3);
    assert(m_occupied_regs >= used_regs);
    m_occupied_regs -= used_regs;

    const unsigned ccs_depth_class =
        k.vulkan_metadata.continuation.version == 1
            ? k.vulkan_metadata.continuation.ccs_depth_class
            : 0;
    const unsigned ccs_rows =
        ccs_depth_class == 0 ? 0 : padded_cta_size / warp_size;
    const unsigned ccs_lane_depth_entries =
        padded_cta_size * ccs_depth_class;
    assert(m_occupied_rtcore_ccs_rows >= ccs_rows);
    assert(m_occupied_rtcore_ccs_lane_depth_entries >=
           ccs_lane_depth_entries);
    m_occupied_rtcore_ccs_rows -= ccs_rows;
    m_occupied_rtcore_ccs_lane_depth_entries -= ccs_lane_depth_entries;
    if (ccs_rows != 0) {
      printf("GPGPU-Sim RTCORE_KHR_CCS_CTA_RELEASE kernel_uid=%u "
             "rows=%u depth_class=%u lane_depth_entries=%u "
             "occupied_rows=%u occupied_lane_depth_entries=%u\n",
             k.get_uid(), ccs_rows, ccs_depth_class,
             ccs_lane_depth_entries, m_occupied_rtcore_ccs_rows,
             m_occupied_rtcore_ccs_lane_depth_entries);
    }

    assert(m_occupied_ctas >= 1);
    m_occupied_ctas--;
  } else {
    const unsigned ccs_depth_class =
        k.vulkan_metadata.continuation.version == 1
            ? k.vulkan_metadata.continuation.ccs_depth_class
            : 0;
    if (ccs_depth_class != 0) {
      const unsigned padded_threads =
          ((k.threads_per_cta() + m_config->warp_size - 1) /
           m_config->warp_size) * m_config->warp_size;
      const unsigned ccs_rows = padded_threads / m_config->warp_size;
      const unsigned ccs_lane_depth_entries =
          padded_threads * ccs_depth_class;
      assert(m_occupied_rtcore_ccs_rows >= ccs_rows);
      assert(m_occupied_rtcore_ccs_lane_depth_entries >=
             ccs_lane_depth_entries);
      m_occupied_rtcore_ccs_rows -= ccs_rows;
      m_occupied_rtcore_ccs_lane_depth_entries -= ccs_lane_depth_entries;
      printf("GPGPU-Sim RTCORE_KHR_CCS_CTA_RELEASE kernel_uid=%u "
             "rows=%u depth_class=%u lane_depth_entries=%u "
             "occupied_rows=%u occupied_lane_depth_entries=%u\n",
             k.get_uid(), ccs_rows, ccs_depth_class,
             ccs_lane_depth_entries, m_occupied_rtcore_ccs_rows,
             m_occupied_rtcore_ccs_lane_depth_entries);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////

/**
 * Launches a cooperative thread array (CTA).
 *
 * @param kernel
 *    object that tells us which kernel to ask for a CTA from
 */

unsigned exec_shader_core_ctx::sim_init_thread(
    kernel_info_t &kernel, ptx_thread_info **thread_info, int sid, unsigned tid,
    unsigned threads_left, unsigned num_threads, core_t *core,
    unsigned hw_cta_id, unsigned hw_warp_id, gpgpu_t *gpu) {
  return ptx_sim_init_thread(kernel, thread_info, sid, tid, threads_left,
                             num_threads, core, hw_cta_id, hw_warp_id, gpu);
}

void shader_core_ctx::issue_block2core(kernel_info_t &kernel) {
  if (!m_config->gpgpu_concurrent_kernel_sm) {
    set_max_cta(kernel);
    const unsigned ccs_depth_class =
        kernel.vulkan_metadata.continuation.version == 1
            ? kernel.vulkan_metadata.continuation.ccs_depth_class
            : 0;
    if (ccs_depth_class != 0) {
      const unsigned padded_threads =
          ((kernel.threads_per_cta() + m_config->warp_size - 1) /
           m_config->warp_size) * m_config->warp_size;
      const unsigned ccs_rows = padded_threads / m_config->warp_size;
      const unsigned ccs_lane_depth_entries =
          padded_threads * ccs_depth_class;
      assert(m_occupied_rtcore_ccs_rows + ccs_rows <=
             m_config->m_rt_ccs_rows_per_sm);
      assert(m_occupied_rtcore_ccs_lane_depth_entries +
                 ccs_lane_depth_entries <=
             m_config->m_rt_ccs_rows_per_sm * m_config->warp_size * 8);
      m_occupied_rtcore_ccs_rows += ccs_rows;
      m_occupied_rtcore_ccs_lane_depth_entries += ccs_lane_depth_entries;
      printf("GPGPU-Sim RTCORE_KHR_CCS_CTA_ADMIT kernel_uid=%u "
             "rows=%u depth_class=%u lane_depth_entries=%u "
             "occupied_rows=%u occupied_lane_depth_entries=%u "
             "authority=kernel_resource_descriptor\n",
             kernel.get_uid(), ccs_rows, ccs_depth_class,
             ccs_lane_depth_entries, m_occupied_rtcore_ccs_rows,
             m_occupied_rtcore_ccs_lane_depth_entries);
    }
  } else {
    assert(occupy_shader_resource_1block(kernel, true));
  }

  kernel.inc_running();

  // find a free CTA context
  unsigned free_cta_hw_id = (unsigned)-1;

  unsigned max_cta_per_core;
  if (!m_config->gpgpu_concurrent_kernel_sm)
    max_cta_per_core = kernel_max_cta_per_shader;
  else
    max_cta_per_core = m_config->max_cta_per_core;
  for (unsigned i = 0; i < max_cta_per_core; i++) {
    if (m_cta_status[i] == 0) {
      free_cta_hw_id = i;
      break;
    }
  }
  assert(free_cta_hw_id != (unsigned)-1);

  // determine hardware threads and warps that will be used for this CTA
  int cta_size = kernel.threads_per_cta();

  // hw warp id = hw thread id mod warp size, so we need to find a range
  // of hardware thread ids corresponding to an integral number of hardware
  // thread ids
  int padded_cta_size = cta_size;
  if (cta_size % m_config->warp_size)
    padded_cta_size =
        ((cta_size / m_config->warp_size) + 1) * (m_config->warp_size);

  unsigned int start_thread, end_thread;

  if (!m_config->gpgpu_concurrent_kernel_sm) {
    start_thread = free_cta_hw_id * padded_cta_size;
    end_thread = start_thread + cta_size;
  } else {
    start_thread = find_available_hwtid(padded_cta_size, true);
    assert((int)start_thread != -1);
    end_thread = start_thread + cta_size;
    assert(m_occupied_cta_to_hwtid.find(free_cta_hw_id) ==
           m_occupied_cta_to_hwtid.end());
    m_occupied_cta_to_hwtid[free_cta_hw_id] = start_thread;
  }

  // reset the microarchitecture state of the selected hardware thread and warp
  // contexts
  reinit(start_thread, end_thread, false);

  // initalize scalar threads and determine which hardware warps they are
  // allocated to bind functional simulation state of threads to hardware
  // resources (simulation)
  warp_set_t warps;
  unsigned nthreads_in_block = 0;
  function_info *kernel_func_info = kernel.entry();
  symbol_table *symtab = kernel_func_info->get_symtab();
  unsigned ctaid = kernel.get_next_cta_id_single();
  checkpoint *g_checkpoint = new checkpoint();
  for (unsigned i = start_thread; i < end_thread; i++) {
    m_threadState[i].m_cta_id = free_cta_hw_id;
    unsigned warp_id = i / m_config->warp_size;
    nthreads_in_block += sim_init_thread(
        kernel, &m_thread[i], m_sid, i, cta_size - (i - start_thread),
        m_config->n_thread_per_shader, this, free_cta_hw_id, warp_id,
        m_cluster->get_gpu());
    m_threadState[i].m_active = true;
    // load thread local memory and register file
    if (m_gpu->resume_option == 1 && kernel.get_uid() == m_gpu->resume_kernel &&
        ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
      char fname[2048];
      snprintf(fname, 2048, "checkpoint_files/thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      m_thread[i]->resume_reg_thread(fname, symtab);
      char f1name[2048];
      snprintf(f1name, 2048, "checkpoint_files/local_mem_thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      g_checkpoint->load_global_mem(m_thread[i]->m_local_mem, f1name);
    }
    //
    warps.set(warp_id);
  }
  assert(nthreads_in_block > 0 &&
         nthreads_in_block <=
             m_config->n_thread_per_shader);  // should be at least one, but
                                              // less than max
  m_cta_status[free_cta_hw_id] = nthreads_in_block;

  if (m_gpu->resume_option == 1 && kernel.get_uid() == m_gpu->resume_kernel &&
      ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/shared_mem_%d.txt", ctaid);

    g_checkpoint->load_global_mem(m_thread[start_thread]->m_shared_mem, f1name);
  }
  // now that we know which warps are used in this CTA, we can allocate
  // resources for use in CTA-wide barrier operations
  m_barriers.allocate_barrier(free_cta_hw_id, warps);

  // initialize the SIMT stacks and fetch hardware
  init_warps(free_cta_hw_id, start_thread, end_thread, ctaid, cta_size, kernel);
  m_n_active_cta++;

  shader_CTA_count_log(m_sid, 1);
  SHADER_DPRINTF(LIVENESS,
                 "GPGPU-Sim uArch: cta:%2u, start_tid:%4u, end_tid:%4u, "
                 "initialized @(%lld,%lld)\n",
                 free_cta_hw_id, start_thread, end_thread, m_gpu->gpu_sim_cycle,
                 m_gpu->gpu_tot_sim_cycle);
}

///////////////////////////////////////////////////////////////////////////////////////////

void dram_t::dram_log(int task) {
  if (task == SAMPLELOG) {
    StatAddSample(mrqq_Dist, que_length());
  } else if (task == DUMPLOG) {
    printf("Queue Length DRAM[%d] ", id);
    StatDisp(mrqq_Dist);
  }
}

// Find next clock domain and increment its time
int gpgpu_sim::next_clock_domain(void) {
  double smallest = min3(core_time, icnt_time, dram_time);
  int mask = 0x00;
  if (l2_time <= smallest) {
    smallest = l2_time;
    mask |= L2;
    l2_time += m_config.l2_period;
  }
  if (icnt_time <= smallest) {
    mask |= ICNT;
    icnt_time += m_config.icnt_period;
  }
  if (dram_time <= smallest) {
    mask |= DRAM;
    dram_time += m_config.dram_period;
  }
  if (core_time <= smallest) {
    mask |= CORE;
    core_time += m_config.core_period;
  }
  return mask;
}

extern unsigned long long g_single_step;

int gpgpu_sim::peek_next_clock_domain(void) const {
  double smallest = min3(core_time, icnt_time, dram_time);
  int mask = 0x00;
  if (l2_time <= smallest) {
    smallest = l2_time;
    mask |= L2;
  }
  if (icnt_time <= smallest) mask |= ICNT;
  if (dram_time <= smallest) mask |= DRAM;
  if (core_time <= smallest) mask |= CORE;
  return mask;
}

bool gpgpu_sim::try_host_multi_sm_causal_window() {
  if (!host_multi_sm_causal_window::behavior_enabled()) return false;
  const bool profile_channel_frontier =
      host_multi_sm_channel_event_frontier_profile::enabled();
  if (get_more_cta_left() || host_multi_sm_shadow::enabled() ||
      host_multi_sm_causal_window_shadow::enabled() ||
      gpgpu_ctx->device_runtime->g_cdp_enabled || g_single_step != 0)
    return false;
  if (m_config.gpgpu_flush_l2_cache) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_CYCLES > 1 does not "
            "yet support per-cycle L2 flush checks\n");
    abort();
  }
  const int first_mask = peek_next_clock_domain();
  if ((first_mask & CORE) == 0) return false;

  const bool profile_window = host_sim_profile::window_mode_enabled();
  const uint64_t window_total_cpu_start =
      profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
  const uint64_t window_total_wall_start =
      profile_window ? host_sim_profile::monotonic_time_ns() : 0;
  const uint64_t window_pre_cpu_start = window_total_cpu_start;
  const uint64_t window_pre_wall_start = window_total_wall_start;
  uint64_t window_substage_calls[
      host_sim_profile::WINDOW_COORDINATOR_SUBSTAGE_COUNT] = {};
  uint64_t window_substage_cpu_ns[
      host_sim_profile::WINDOW_COORDINATOR_SUBSTAGE_COUNT] = {};
  uint64_t window_substage_wall_ns[
      host_sim_profile::WINDOW_COORDINATOR_SUBSTAGE_COUNT] = {};

  struct causal_window_event {
    int clock_mask;
    unsigned long long core_cycle;
    std::vector<unsigned char> l2_full;
  };
  struct owner_ingress_record {
    unsigned long long ready_cycle;
    mem_fetch *response;
  };
  std::vector<causal_window_event> events;
  std::vector<std::vector<owner_ingress_record> > owner_ingress(
      m_shader_config->n_simt_clusters);
  std::vector<unsigned> projected_response_fifo_occupancy(
      m_shader_config->n_simt_clusters, 0);
  for (unsigned cluster = 0;
       cluster < m_shader_config->n_simt_clusters; ++cluster) {
    projected_response_fifo_occupancy[cluster] =
        m_cluster[cluster]->response_fifo_size();
    assert(projected_response_fifo_occupancy[cluster] <=
           m_cluster[cluster]->response_fifo_capacity());
  }
  const unsigned long long start_cycle = gpu_sim_cycle;
  unsigned granted_core_ticks = 0;
  bool ingress_capacity_fenced = false;
  if (profile_channel_frontier)
    host_multi_sm_channel_event_frontier_profile::begin_window();

  while (granted_core_ticks < host_multi_sm_causal_window::horizon()) {
    const int next_mask = peek_next_clock_domain();
    bool atomic_completion_ready = false;
    if (next_mask & ICNT) {
      for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; ++i) {
        mem_fetch *mf = m_memory_sub_partition[i]->peek_raw_response();
        if (mf == NULL || !mf->isatomic()) continue;
        const unsigned response_size =
            mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
        if (::icnt_has_buffer(m_shader_config->mem2device(i),
                              response_size)) {
          atomic_completion_ready = true;
          break;
        }
      }
    }
    // memory_sub_partition::pop() executes the functional atomic callback.
    // Do not pre-execute that globally visible state transition before owners
    // have simulated the preceding CORE cycles.  The complete next event will
    // run through the ordinary per-cycle path instead.
    if (atomic_completion_ready) {
      if (granted_core_ticks != 0) {
        host_multi_sm_causal_window::record_atomic_completion_fence();
        if (profile_channel_frontier)
          host_multi_sm_channel_event_frontier_profile::
              record_atomic_frontier();
      }
      break;
    }
    if (next_mask & CORE) {
      const uint64_t sub_cpu_start =
          profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
      const uint64_t sub_wall_start =
          profile_window ? host_sim_profile::monotonic_time_ns() : 0;
      bool capacity_blocked = false;
      for (unsigned cluster = 0;
           cluster < m_shader_config->n_simt_clusters; ++cluster) {
        if (icnt_local_output_pending(cluster) &&
            projected_response_fifo_occupancy[cluster] >=
                m_cluster[cluster]->response_fifo_capacity()) {
          capacity_blocked = true;
          break;
        }
      }
      if (capacity_blocked) {
        if (profile_window) {
          const unsigned stage = host_sim_profile::WINDOW_PRE_OWNER_INGRESS;
          ++window_substage_calls[stage];
          window_substage_cpu_ns[stage] +=
              host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
          window_substage_wall_ns[stage] +=
              host_sim_profile::monotonic_time_ns() - sub_wall_start;
        }
        ingress_capacity_fenced = true;
        break;
      }

      const unsigned long long ready_cycle = start_cycle + granted_core_ticks;
      for (unsigned cluster = 0;
           cluster < m_shader_config->n_simt_clusters; ++cluster) {
        if (!icnt_local_output_pending(cluster)) continue;
        mem_fetch *response = m_cluster[cluster]->icnt_cycle_network_pop();
        assert(response != NULL);
        owner_ingress_record record = {ready_cycle, response};
        owner_ingress[cluster].push_back(record);
        ++projected_response_fifo_occupancy[cluster];
      }
      if (profile_window) {
        const unsigned stage = host_sim_profile::WINDOW_PRE_OWNER_INGRESS;
        ++window_substage_calls[stage];
        window_substage_cpu_ns[stage] +=
            host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
        window_substage_wall_ns[stage] +=
            host_sim_profile::monotonic_time_ns() - sub_wall_start;
      }
    }

    causal_window_event event = {};
    event.clock_mask = next_clock_domain();
    assert(event.clock_mask == next_mask);
    event.core_cycle = start_cycle + granted_core_ticks;
    gpu_sim_cycle = event.core_cycle;
    const unsigned long long total_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
    if (profile_channel_frontier)
      host_multi_sm_channel_event_frontier_profile::record_clock_event(
          (event.clock_mask & DRAM) != 0, (event.clock_mask & L2) != 0,
          (event.clock_mask & ICNT) != 0);

    if (event.clock_mask & ICNT) {
      const uint64_t sub_cpu_start =
          profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
      const uint64_t sub_wall_start =
          profile_window ? host_sim_profile::monotonic_time_ns() : 0;
      unsigned replies = 0;
      for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; ++i) {
        mem_fetch *mf = m_memory_sub_partition[i]->top();
        if (mf) {
          const unsigned response_size =
              mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
          if (::icnt_has_buffer(m_shader_config->mem2device(i),
                                response_size)) {
            if (profile_channel_frontier)
              host_multi_sm_channel_event_frontier_profile::record_reply(
                  i, true);
            // Eligible atomic completions must have fenced the window before
            // next_clock_domain() advanced this event.
            assert(!mf->isatomic());
            mf->set_return_timestamp(total_cycle);
            mf->set_status(IN_ICNT_TO_SHADER, total_cycle);
            ::icnt_push(m_shader_config->mem2device(i), mf->get_tpc(), mf,
                        response_size);
            m_memory_sub_partition[i]->pop();
            ++replies;
          } else {
            if (profile_channel_frontier)
              host_multi_sm_channel_event_frontier_profile::record_reply(
                  i, false);
            ++gpu_stall_icnt2sh;
          }
        } else {
          m_memory_sub_partition[i]->pop();
        }
      }
      partiton_replys_in_parallel += replies;
      if (profile_window) {
        const unsigned stage = host_sim_profile::WINDOW_PRE_ICNT_REPLY;
        ++window_substage_calls[stage];
        window_substage_cpu_ns[stage] +=
            host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
        window_substage_wall_ns[stage] +=
            host_sim_profile::monotonic_time_ns() - sub_wall_start;
      }
    }

    if (event.clock_mask & DRAM) {
      const uint64_t sub_cpu_start =
          profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
      const uint64_t sub_wall_start =
          profile_window ? host_sim_profile::monotonic_time_ns() : 0;
      const bool sample_shared = host_sim_profile::begin_shared_layer_sample(
          host_sim_profile::SHARED_LAYER_DRAM);
      const uint64_t shared_event_start =
          sample_shared ? host_sim_profile::thread_cpu_time_ns() : 0;
      for (unsigned i = 0; i < m_memory_config->m_n_mem; ++i) {
        const bool active =
            sample_shared
                ? m_memory_partition_unit[i]->host_profile_has_dram_work()
                : false;
        const uint64_t item_start =
            sample_shared ? host_sim_profile::thread_cpu_time_ns() : 0;
        if (m_memory_config->simple_dram_model)
          m_memory_partition_unit[i]->simple_dram_model_cycle();
        else
          m_memory_partition_unit[i]->dram_cycle();
        if (sample_shared)
          host_sim_profile::record_shared_layer_item(
              host_sim_profile::SHARED_LAYER_DRAM, i,
              host_sim_profile::thread_cpu_time_ns() - item_start, active,
              active ? 1 : 0);
      }
      if (sample_shared)
        host_sim_profile::end_shared_layer_sample(
            host_sim_profile::SHARED_LAYER_DRAM,
            m_shader_config->n_simt_clusters,
            host_sim_profile::thread_cpu_time_ns() - shared_event_start);
      if (profile_window) {
        const unsigned stage = host_sim_profile::WINDOW_PRE_DRAM;
        ++window_substage_calls[stage];
        window_substage_cpu_ns[stage] +=
            host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
        window_substage_wall_ns[stage] +=
            host_sim_profile::monotonic_time_ns() - sub_wall_start;
      }
    }

    if (event.clock_mask & L2) {
      const uint64_t sub_cpu_start =
          profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
      const uint64_t sub_wall_start =
          profile_window ? host_sim_profile::monotonic_time_ns() : 0;
      const bool sample_shared = host_sim_profile::begin_shared_layer_sample(
          host_sim_profile::SHARED_LAYER_L2);
      const uint64_t shared_event_start =
          sample_shared ? host_sim_profile::thread_cpu_time_ns() : 0;
      event.l2_full.assign(m_memory_config->m_n_mem_sub_partition, 0);
      for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; ++i) {
        const bool active =
            sample_shared
                ? m_memory_sub_partition[i]->host_profile_has_l2_work()
                : false;
        event.l2_full[i] =
            m_memory_sub_partition[i]->full(SECTOR_CHUNCK_SIZE) ? 1 : 0;
        const uint64_t item_start =
            sample_shared ? host_sim_profile::thread_cpu_time_ns() : 0;
        // Request ingress is replayed after the owner-local phase.  ROP
        // latency guarantees that a request admitted in this window cannot
        // affect this cache_cycle when H <= rop_latency.
        m_memory_sub_partition[i]->cache_cycle(total_cycle);
        if (sample_shared)
          host_sim_profile::record_shared_layer_item(
              host_sim_profile::SHARED_LAYER_L2, i,
              host_sim_profile::thread_cpu_time_ns() - item_start, active,
              active ? 1 : 0);
      }
      if (sample_shared)
        host_sim_profile::end_shared_layer_sample(
            host_sim_profile::SHARED_LAYER_L2,
            m_shader_config->n_simt_clusters,
            host_sim_profile::thread_cpu_time_ns() - shared_event_start);
      if (profile_window) {
        const unsigned stage = host_sim_profile::WINDOW_PRE_L2;
        ++window_substage_calls[stage];
        window_substage_cpu_ns[stage] +=
            host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
        window_substage_wall_ns[stage] +=
            host_sim_profile::monotonic_time_ns() - sub_wall_start;
      }
    }

    if (event.clock_mask & ICNT) {
      const uint64_t sub_cpu_start =
          profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
      const uint64_t sub_wall_start =
          profile_window ? host_sim_profile::monotonic_time_ns() : 0;
      const bool sample_shared = host_sim_profile::begin_shared_layer_sample(
          host_sim_profile::SHARED_LAYER_ICNT_REPLY_SOURCE);
      std::vector<unsigned> source_occupancy;
      if (sample_shared) {
        icnt_get_local_subnet_input_occupancies(1, &source_occupancy);
        assert(source_occupancy.size() ==
               m_memory_config->m_n_mem_sub_partition);
        for (unsigned source = 0; source < source_occupancy.size(); ++source)
          host_sim_profile::record_shared_layer_item(
              host_sim_profile::SHARED_LAYER_ICNT_REPLY_SOURCE, source, 0,
              source_occupancy[source] != 0, source_occupancy[source]);
      }
      const uint64_t shared_event_start =
          sample_shared ? host_sim_profile::thread_cpu_time_ns() : 0;
      icnt_transfer_local_subnet(1);  // Reply subnet only.
      if (sample_shared)
        host_sim_profile::end_shared_layer_sample(
            host_sim_profile::SHARED_LAYER_ICNT_REPLY_SOURCE,
            m_shader_config->n_simt_clusters,
            host_sim_profile::thread_cpu_time_ns() - shared_event_start);
      if (profile_window) {
        const unsigned stage = host_sim_profile::WINDOW_PRE_REPLY_TRANSFER;
        ++window_substage_calls[stage];
        window_substage_cpu_ns[stage] +=
            host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
        window_substage_wall_ns[stage] +=
            host_sim_profile::monotonic_time_ns() - sub_wall_start;
      }
    }
    events.push_back(event);
    if (event.clock_mask & CORE) ++granted_core_ticks;
  }

  if (granted_core_ticks == 0) {
    if (profile_channel_frontier)
      host_multi_sm_channel_event_frontier_profile::end_window(false);
    return false;
  }
  if (profile_channel_frontier)
    host_multi_sm_channel_event_frontier_profile::end_window(true);
  if (profile_window) {
    host_sim_profile::record_window_stage(
        host_sim_profile::WINDOW_PRE,
        host_sim_profile::thread_cpu_time_ns() - window_pre_cpu_start,
        host_sim_profile::monotonic_time_ns() - window_pre_wall_start);
    for (unsigned stage = 0;
         stage < host_sim_profile::WINDOW_COORDINATOR_SUBSTAGE_COUNT;
         ++stage) {
      host_sim_profile::record_window_coordinator_substage(
          static_cast<host_sim_profile::window_coordinator_substage>(stage),
          window_substage_calls[stage], window_substage_cpu_ns[stage],
          window_substage_wall_ns[stage]);
    }
  }
  gpu_sim_cycle = start_cycle;
  host_multi_sm_causal_window::begin_worker_window();
  host_multi_sm_workers::ordered_tick_commit instruction_commit;
  std::vector<unsigned> owner_completion_ticks(
      m_shader_config->n_simt_clusters, granted_core_ticks + 1);
  for (unsigned cluster = 0; cluster < m_shader_config->n_simt_clusters;
       ++cluster) {
    if (m_cluster[cluster]->get_not_completed() == 0)
      owner_completion_ticks[cluster] = 0;
  }
  const uint64_t window_scheduler_cpu_start =
      profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
  const uint64_t window_scheduler_wall_start =
      profile_window ? host_sim_profile::monotonic_time_ns() : 0;
  try {
    instruction_commit = host_multi_sm_workers::run_parallel(
        m_shader_config->n_simt_clusters, [&](unsigned cluster) {
          size_t ingress_index = 0;
          for (unsigned offset = 0; offset < granted_core_ticks; ++offset) {
            const unsigned long long logical_cycle = start_cycle + offset;
            host_multi_sm_causal_window::set_worker_cycle(
                logical_cycle);
            host_sim_profile::begin_window_worker_cycle(cluster,
                                                        logical_cycle);
            try {
              const bool profile_worker_resource =
                  host_sim_profile::sample_scope_active(
                      host_sim_profile::SAMPLE_RESOURCE);
              uint64_t worker_stage_start =
                  profile_worker_resource
                      ? host_sim_profile::thread_cpu_time_ns()
                      : 0;
              m_cluster[cluster]->icnt_cycle_local();
              if (profile_worker_resource) {
                const uint64_t now = host_sim_profile::thread_cpu_time_ns();
                host_sim_profile::record_window_worker_stage(
                    cluster,
                    host_sim_profile::WINDOW_WORKER_INGRESS_LOCAL,
                    now - worker_stage_start);
                worker_stage_start = now;
              }
              if (ingress_index < owner_ingress[cluster].size() &&
                  owner_ingress[cluster][ingress_index].ready_cycle ==
                      logical_cycle) {
                m_cluster[cluster]->icnt_cycle_network_accept(
                    owner_ingress[cluster][ingress_index].response);
                ++ingress_index;
              }
              if (profile_worker_resource) {
                const uint64_t now = host_sim_profile::thread_cpu_time_ns();
                host_sim_profile::record_window_worker_stage(
                    cluster,
                    host_sim_profile::WINDOW_WORKER_INGRESS_ACCEPT,
                    now - worker_stage_start);
                worker_stage_start = now;
              }
              const bool cluster_has_work =
                  m_cluster[cluster]->get_not_completed() != 0 ||
                  rtcore::simulator_profile::backend_requires_cycle_service();
              if (cluster_has_work) {
                m_cluster[cluster]->core_cycle_ordered_prefix();
                m_cluster[cluster]
                    ->core_cycle_parallel_writeback_frontend();
                m_cluster[cluster]->core_cycle_ordered_suffix();
              }
              if (profile_worker_resource)
                host_sim_profile::record_window_worker_stage(
                    cluster, host_sim_profile::WINDOW_WORKER_CORE,
                    host_sim_profile::thread_cpu_time_ns() -
                        worker_stage_start);
              if (owner_completion_ticks[cluster] > granted_core_ticks &&
                  m_cluster[cluster]->get_not_completed() == 0)
                owner_completion_ticks[cluster] = offset + 1;
            } catch (...) {
              host_sim_profile::end_window_worker_cycle();
              host_multi_sm_causal_window::clear_worker_cycle();
              throw;
            }
            host_sim_profile::end_window_worker_cycle();
            host_multi_sm_causal_window::clear_worker_cycle();
          }
          assert(ingress_index == owner_ingress[cluster].size());
        });
  } catch (...) {
    host_multi_sm_causal_window::end_worker_window(
        0, 0, ingress_capacity_fenced);
    throw;
  }
  if (profile_window)
    host_sim_profile::record_window_stage(
        host_sim_profile::WINDOW_WORKER_SCHEDULER,
        host_sim_profile::thread_cpu_time_ns() - window_scheduler_cpu_start,
        host_sim_profile::monotonic_time_ns() - window_scheduler_wall_start);

  const uint64_t window_owner_commit_cpu_start =
      profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
  const uint64_t window_owner_commit_wall_start =
      profile_window ? host_sim_profile::monotonic_time_ns() : 0;
  for (unsigned owner = 0; owner < m_shader_config->n_simt_clusters; ++owner)
    m_cluster[owner]->commit_host_multi_sm_frontend_effects();

  gpu_sim_insn += instruction_commit.delta;
  if (instruction_commit.has_non_instruction_progress) {
    m_non_instruction_progress += instruction_commit.non_instruction_delta;
    m_non_instruction_progress_last_update_sid =
        instruction_commit.non_instruction_last_sid;
  }
  if (instruction_commit.has_rt_lsu_pending_waiters)
    rtcore_commit_v02_lsu_sideband_pending_count(
        instruction_commit.rt_lsu_pending_waiters);
  if (profile_window)
    host_sim_profile::record_window_stage(
        host_sim_profile::WINDOW_OWNER_COMMIT,
        host_sim_profile::thread_cpu_time_ns() -
            window_owner_commit_cpu_start,
        host_sim_profile::monotonic_time_ns() -
            window_owner_commit_wall_start);

  // Replay only request-network movement and memory-subpartition ingress.
  // Reply-network, DRAM, and cache cycles already ran in the pre-phase.
  const uint64_t window_post_cpu_start =
      profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
  const uint64_t window_post_wall_start =
      profile_window ? host_sim_profile::monotonic_time_ns() : 0;
  for (size_t event_index = 0; event_index < events.size(); ++event_index) {
    const causal_window_event &event = events[event_index];
    gpu_sim_cycle = event.core_cycle;
    const unsigned long long total_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
    unsigned requests = 0;
    if (event.clock_mask & L2) {
      const uint64_t sub_cpu_start =
          profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
      const uint64_t sub_wall_start =
          profile_window ? host_sim_profile::monotonic_time_ns() : 0;
      for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; ++i) {
        if (event.l2_full[i]) {
          ++gpu_stall_dramfull;
        } else {
          mem_fetch *mf = static_cast<mem_fetch *>(
              icnt_pop(m_shader_config->mem2device(i)));
          m_memory_sub_partition[i]->push(mf, total_cycle);
          if (mf) ++requests;
        }
      }
      partiton_reqs_in_parallel += requests;
      if (requests != 0) {
        partiton_reqs_in_parallel_util += requests;
        ++gpu_sim_cycle_parition_util;
      }
      if (profile_window) {
        const unsigned stage = host_sim_profile::WINDOW_POST_L2_INGRESS;
        ++window_substage_calls[stage];
        window_substage_cpu_ns[stage] +=
            host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
        window_substage_wall_ns[stage] +=
            host_sim_profile::monotonic_time_ns() - sub_wall_start;
      }
    }
    if (event.clock_mask & ICNT) {
      const uint64_t sub_cpu_start =
          profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
      const uint64_t sub_wall_start =
          profile_window ? host_sim_profile::monotonic_time_ns() : 0;
      const bool sample_shared = host_sim_profile::begin_shared_layer_sample(
          host_sim_profile::SHARED_LAYER_ICNT_REQUEST_SOURCE);
      std::vector<unsigned> source_occupancy;
      if (sample_shared) {
        icnt_get_local_subnet_input_occupancies(0, &source_occupancy);
        assert(source_occupancy.size() ==
               m_shader_config->n_simt_clusters);
        for (unsigned source = 0; source < source_occupancy.size(); ++source)
          host_sim_profile::record_shared_layer_item(
              host_sim_profile::SHARED_LAYER_ICNT_REQUEST_SOURCE, source, 0,
              source_occupancy[source] != 0, source_occupancy[source]);
      }
      const uint64_t shared_event_start =
          sample_shared ? host_sim_profile::thread_cpu_time_ns() : 0;
      icnt_transfer_local_subnet_until(0, total_cycle);
      if (sample_shared)
        host_sim_profile::end_shared_layer_sample(
            host_sim_profile::SHARED_LAYER_ICNT_REQUEST_SOURCE,
            m_shader_config->n_simt_clusters,
            host_sim_profile::thread_cpu_time_ns() - shared_event_start);
      if (profile_window) {
        const unsigned stage = host_sim_profile::WINDOW_POST_REQUEST_TRANSFER;
        ++window_substage_calls[stage];
        window_substage_cpu_ns[stage] +=
            host_sim_profile::thread_cpu_time_ns() - sub_cpu_start;
        window_substage_wall_ns[stage] +=
            host_sim_profile::monotonic_time_ns() - sub_wall_start;
      }
    }
  }
  if (profile_window) {
    host_sim_profile::record_window_stage(
        host_sim_profile::WINDOW_POST,
        host_sim_profile::thread_cpu_time_ns() - window_post_cpu_start,
        host_sim_profile::monotonic_time_ns() - window_post_wall_start);
    for (unsigned stage = host_sim_profile::WINDOW_POST_L2_INGRESS;
         stage < host_sim_profile::WINDOW_COORDINATOR_SUBSTAGE_COUNT;
         ++stage) {
      host_sim_profile::record_window_coordinator_substage(
          static_cast<host_sim_profile::window_coordinator_substage>(stage),
          window_substage_calls[stage], window_substage_cpu_ns[stage],
          window_substage_wall_ns[stage]);
    }
  }

  const uint64_t window_tail_cpu_start =
      profile_window ? host_sim_profile::thread_cpu_time_ns() : 0;
  const uint64_t window_tail_wall_start =
      profile_window ? host_sim_profile::monotonic_time_ns() : 0;
  unsigned executed_core_ticks = granted_core_ticks;
  // Journaled replies have already been accepted at their modeled owner
  // cycles.  Only the exit state must be quiescent before trailing empty
  // grant cycles can be removed.
  bool terminal_quiescent = !icnt_busy();
  for (unsigned partition = 0;
       partition < m_memory_config->m_n_mem && terminal_quiescent;
       ++partition)
    terminal_quiescent = m_memory_partition_unit[partition]->busy() == 0;
  for (unsigned cluster = 0;
       cluster < m_shader_config->n_simt_clusters && terminal_quiescent;
       ++cluster)
    terminal_quiescent = m_cluster[cluster]->get_not_completed() == 0 &&
                         m_cluster[cluster]->response_fifo_size() == 0;
  if (terminal_quiescent && !get_more_cta_left()) {
    unsigned terminal_ticks = 0;
    for (unsigned cluster = 0;
         cluster < m_shader_config->n_simt_clusters; ++cluster) {
      if (owner_completion_ticks[cluster] > granted_core_ticks) {
        terminal_ticks = granted_core_ticks;
        break;
      }
      if (owner_completion_ticks[cluster] > terminal_ticks)
        terminal_ticks = owner_completion_ticks[cluster];
    }
    if (terminal_ticks > 0) executed_core_ticks = terminal_ticks;
  }
  gpu_sim_cycle = start_cycle + executed_core_ticks;

  if (instruction_commit.has_instruction_last_update) {
    gpu_sim_insn_last_update_sid =
        instruction_commit.instruction_last_update_sid;
    gpu_sim_insn_last_update = gpu_sim_cycle - 1;
  }
  if (instruction_commit.has_non_instruction_progress)
    m_non_instruction_progress_last_update = gpu_sim_cycle - 1;
  for (unsigned tick = 0; tick < executed_core_ticks; ++tick)
    host_multi_sm_causal_window::record_protocol_tick();
  host_multi_sm_causal_window::end_worker_window(granted_core_ticks,
                                                  executed_core_ticks,
                                                  ingress_capacity_fenced);

  for (unsigned tick = 0; tick < executed_core_ticks; ++tick)
    decrement_kernel_latency();
  if (m_config.gpgpu_flush_l1_cache) {
    for (unsigned cluster = 0;
         cluster < m_shader_config->n_simt_clusters; ++cluster) {
      if (m_cluster[cluster]->get_not_completed() == 0)
        m_cluster[cluster]->cache_invalidate();
    }
  }
  if (profile_window) {
    host_sim_profile::record_window_stage(
        host_sim_profile::WINDOW_TAIL,
        host_sim_profile::thread_cpu_time_ns() - window_tail_cpu_start,
        host_sim_profile::monotonic_time_ns() - window_tail_wall_start);
    host_sim_profile::record_window_accept(executed_core_ticks);
    host_sim_profile::record_window_stage(
        host_sim_profile::WINDOW_TOTAL,
        host_sim_profile::thread_cpu_time_ns() - window_total_cpu_start,
        host_sim_profile::monotonic_time_ns() - window_total_wall_start);
  }
  return true;
}

void gpgpu_sim::issue_block2core() {
  unsigned last_issued = m_last_cluster_issue;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    unsigned idx = (i + last_issued + 1) % m_shader_config->n_simt_clusters;
    unsigned num = m_cluster[idx]->issue_block2core();
    if (num) {
      m_last_cluster_issue = idx;
      m_total_cta_launched += num;
    }
  }
}

unsigned long long g_single_step =
    0;  // set this in gdb to single step the pipeline

void gpgpu_sim::cycle() {
  if (try_host_multi_sm_causal_window()) return;
  const bool profile_enabled = host_sim_profile::enabled();
  const uint64_t cycle_total_start =
      profile_enabled ? host_sim_profile::thread_cpu_time_ns() : 0;
  host_sim_profile::begin_cycle();
  const bool profile_host = host_sim_profile::sample_scope_active(
      host_sim_profile::SAMPLE_TOP_LEVEL);
  const bool profile_resource = host_sim_profile::sample_scope_active(
      host_sim_profile::SAMPLE_RESOURCE);
  const uint64_t stage_start_initial =
      profile_host ? host_sim_profile::thread_cpu_time_ns() : 0;
  uint64_t stage_start = stage_start_initial;
  int clock_mask = next_clock_domain();
  if (profile_host) {
    const uint64_t now = host_sim_profile::thread_cpu_time_ns();
    host_sim_profile::record_cycle_stage(host_sim_profile::CYCLE_CLOCK_SELECT,
                                         now - stage_start);
  }
  const bool collect_detailed_timing_observation =
      !rtcore::v05::execution_policy::functional_fast() ||
      rtcore::v05::execution_policy::detailed_observation();
  const bool collect_power_observation =
      collect_detailed_timing_observation &&
      m_config.g_power_simulation_enabled;

  if (clock_mask & CORE) {
    if (profile_host) stage_start = host_sim_profile::thread_cpu_time_ns();
    if (host_multi_sm_causal_window_shadow::enabled() &&
        g_network_mode == LOCAL_XBAR) {
      bool reply_pending = false;
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
        if (icnt_local_output_pending(i)) {
          reply_pending = true;
          break;
        }
      }
      host_multi_sm_causal_window_shadow::record_core_reply_boundary(
          reply_pending);
    }
    // shader core loading (pop from ICNT into core) follows CORE clock
    // Observe nominal target opportunities for EVERY physical owner, even
    // when cluster/core/replay service is idle-skipped. This is O only.
    if (rtcore::simulator_profile::pmu_fact_probe_enabled())
      for (unsigned sid=0;sid<m_shader_config->num_shader();++sid)
        rtcore_backend_pmu_fact_clock(sid,gpu_tot_sim_cycle+gpu_sim_cycle);
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      const uint64_t item_start =
          profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
      m_cluster[i]->icnt_cycle();
      if (profile_resource)
        host_sim_profile::record_cluster_ingress(
            i, host_sim_profile::thread_cpu_time_ns() - item_start);
    }
    if (profile_host)
      host_sim_profile::record_cycle_stage(
          host_sim_profile::CYCLE_CORE_INGRESS,
          host_sim_profile::thread_cpu_time_ns() - stage_start);
  }
  unsigned partiton_replys_in_parallel_per_cycle = 0;
  if (clock_mask & ICNT) {
    if (profile_host) stage_start = host_sim_profile::thread_cpu_time_ns();
    // pop from memory controller to interconnect
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      mem_fetch *mf = m_memory_sub_partition[i]->top();
      if (mf) {
        unsigned response_size =
            mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
        if (::icnt_has_buffer(m_shader_config->mem2device(i), response_size)) {
          // if (!mf->get_is_write())
          mf->set_return_timestamp(gpu_sim_cycle + gpu_tot_sim_cycle);
          mf->set_status(IN_ICNT_TO_SHADER, gpu_sim_cycle + gpu_tot_sim_cycle);
          ::icnt_push(m_shader_config->mem2device(i), mf->get_tpc(), mf,
                      response_size);
          m_memory_sub_partition[i]->pop();
          partiton_replys_in_parallel_per_cycle++;
        } else {
          gpu_stall_icnt2sh++;
        }
      } else {
        m_memory_sub_partition[i]->pop();
      }
    }
    if (profile_host)
      host_sim_profile::record_cycle_stage(
          host_sim_profile::CYCLE_ICNT_REPLY,
          host_sim_profile::thread_cpu_time_ns() - stage_start);
  }
  partiton_replys_in_parallel += partiton_replys_in_parallel_per_cycle;

  if (clock_mask & DRAM) {
    if (profile_host) stage_start = host_sim_profile::thread_cpu_time_ns();
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      const uint64_t item_start =
          profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
      if (m_memory_config->simple_dram_model)
        m_memory_partition_unit[i]->simple_dram_model_cycle();
      else
        m_memory_partition_unit[i]
            ->dram_cycle();  // Issue the dram command (scheduler + delay model)
      // These counters are observational and do not feed DRAM scheduling.
      if (collect_power_observation) {
        const uint64_t observation_start =
            profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
        m_memory_partition_unit[i]->set_dram_power_stats(
            m_power_stats->pwr_mem_stat->n_cmd[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_activity[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_nop[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_act[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_pre[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_rd[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_wr[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_req[CURRENT_STAT_IDX][i]);
        if (profile_resource)
          host_sim_profile::record_cycle_stage(
              host_sim_profile::CYCLE_DETAILED_OBSERVATION,
              host_sim_profile::thread_cpu_time_ns() - observation_start);
      }
      if (profile_resource)
        host_sim_profile::record_dram_channel(
            i, host_sim_profile::thread_cpu_time_ns() - item_start);
    }
    if (profile_host)
      host_sim_profile::record_cycle_stage(
          host_sim_profile::CYCLE_DRAM,
          host_sim_profile::thread_cpu_time_ns() - stage_start);
  }

  // L2 operations follow L2 clock domain
  unsigned partiton_reqs_in_parallel_per_cycle = 0;
  if (clock_mask & L2) {
    if (profile_host) stage_start = host_sim_profile::thread_cpu_time_ns();
    if (collect_power_observation) {
      const uint64_t observation_start =
          profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
      m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX].clear();
      if (profile_resource)
        host_sim_profile::record_cycle_stage(
            host_sim_profile::CYCLE_DETAILED_OBSERVATION,
            host_sim_profile::thread_cpu_time_ns() - observation_start);
    }
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      const uint64_t item_start =
          profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
      // move memory request from interconnect into memory partition (if not
      // backed up) Note:This needs to be called in DRAM clock domain if there
      // is no L2 cache in the system In the worst case, we may need to push
      // SECTOR_CHUNCK_SIZE requests, so ensure you have enough buffer for them
      if (m_memory_sub_partition[i]->full(SECTOR_CHUNCK_SIZE)) {
        gpu_stall_dramfull++;
      } else {
        mem_fetch *mf = (mem_fetch *)icnt_pop(m_shader_config->mem2device(i));
        m_memory_sub_partition[i]->push(mf, gpu_sim_cycle + gpu_tot_sim_cycle);
        if (mf) partiton_reqs_in_parallel_per_cycle++;
      }
      m_memory_sub_partition[i]->cache_cycle(gpu_sim_cycle + gpu_tot_sim_cycle);
      if (collect_power_observation) {
        const uint64_t observation_start =
            profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
        m_memory_sub_partition[i]->accumulate_L2cache_stats(
            m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX]);
        if (profile_resource)
          host_sim_profile::record_cycle_stage(
              host_sim_profile::CYCLE_DETAILED_OBSERVATION,
              host_sim_profile::thread_cpu_time_ns() - observation_start);
      }
      if (profile_resource)
        host_sim_profile::record_l2_partition(
            i, host_sim_profile::thread_cpu_time_ns() - item_start);
    }
    if (profile_host)
      host_sim_profile::record_cycle_stage(
          host_sim_profile::CYCLE_L2,
          host_sim_profile::thread_cpu_time_ns() - stage_start);
  }
  partiton_reqs_in_parallel += partiton_reqs_in_parallel_per_cycle;
  if (partiton_reqs_in_parallel_per_cycle > 0) {
    partiton_reqs_in_parallel_util += partiton_reqs_in_parallel_per_cycle;
    gpu_sim_cycle_parition_util++;
  }

  if (clock_mask & ICNT) {
    if (profile_host) stage_start = host_sim_profile::thread_cpu_time_ns();
    if (host_multi_sm_causal_window::enabled()) {
      icnt_transfer_local_subnet(0);  // Local XBar request subnet.
      icnt_transfer_local_subnet(1);  // Local XBar reply subnet.
    } else {
      icnt_transfer();
    }
    if (profile_host)
      host_sim_profile::record_cycle_stage(
          host_sim_profile::CYCLE_ICNT_TRANSFER,
          host_sim_profile::thread_cpu_time_ns() - stage_start);
  }

  if (clock_mask & CORE) {
    host_multi_sm_causal_window::record_protocol_tick();
    host_sim_profile::record_window_fallback_cycle();
    if (profile_host) stage_start = host_sim_profile::thread_cpu_time_ns();
    // L1 cache + shader core pipeline stages
    if (collect_power_observation) {
      const uint64_t observation_start =
          profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
      m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX].clear();
      if (profile_resource)
        host_sim_profile::record_cycle_stage(
            host_sim_profile::CYCLE_DETAILED_OBSERVATION,
            host_sim_profile::thread_cpu_time_ns() - observation_start);
    }
    unsigned profile_active_sms = 0;
    const bool multi_sm_shadow = host_multi_sm_shadow::enabled();
    if (multi_sm_shadow)
      host_multi_sm_shadow::begin_core_tick(
          gpu_sim_cycle + gpu_tot_sim_cycle,
          m_shader_config->n_simt_clusters);
    const auto run_cluster = [&](unsigned i) {
      const uint64_t item_start =
          profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
      const bool cluster_has_work =
          m_cluster[i]->get_not_completed() || get_more_cta_left() ||
              rtcore::simulator_profile::backend_requires_cycle_service();
      if (cluster_has_work) {
        m_cluster[i]->core_cycle();
      }
      if (m_config.g_power_simulation_enabled || profile_enabled) {
        const unsigned cluster_active_sms = m_cluster[i]->get_n_active_sms();
        if (m_config.g_power_simulation_enabled && cluster_has_work)
          *active_sms += cluster_active_sms;
        profile_active_sms += cluster_active_sms;
      }
      // Occupancy remains exact in Timing and opt-in detailed Functional
      // runs.  GPUWattch cache/interconnect inputs are collected only when
      // the enabled power model will consume them.
      if (collect_detailed_timing_observation) {
        const uint64_t observation_start =
            profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
        if (collect_power_observation) {
          m_cluster[i]->get_icnt_stats(
              m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
              m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
          m_cluster[i]->get_cache_stats(
              m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
        }
        m_cluster[i]->get_current_occupancy(
            gpu_occupancy.aggregate_warp_slot_filled,
            gpu_occupancy.aggregate_theoretical_warp_slots);
        if (profile_resource)
          host_sim_profile::record_cycle_stage(
              host_sim_profile::CYCLE_DETAILED_OBSERVATION,
              host_sim_profile::thread_cpu_time_ns() - observation_start);
      }
      if (profile_resource)
        host_sim_profile::record_cluster_core(
            i, host_sim_profile::thread_cpu_time_ns() - item_start);
    };
    if (host_multi_sm_workers::enabled()) {
      host_multi_sm_workers::ordered_tick_commit instruction_commit;
      if (host_multi_sm_workers::frontend_overlap_enabled()) {
        std::vector<unsigned char> cluster_has_work(
            m_shader_config->n_simt_clusters, 0);
        std::vector<uint64_t> cluster_item_start(
            m_shader_config->n_simt_clusters, 0);
        const auto run_cluster_prefix = [&](unsigned i) {
          cluster_item_start[i] =
              profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
          cluster_has_work[i] =
              m_cluster[i]->get_not_completed() || get_more_cta_left() ||
              rtcore::simulator_profile::backend_requires_cycle_service();
          if (cluster_has_work[i])
            m_cluster[i]->core_cycle_ordered_prefix();
        };
        const auto run_cluster_parallel_decode = [&](unsigned i) {
          if (host_multi_sm_workers::writeback_overlap_enabled()) {
            m_cluster[i]->core_cycle_parallel_writeback_frontend();
            return;
          }
          if (!cluster_has_work[i]) return;
          if (host_multi_sm_workers::full_frontend_overlap_enabled())
            m_cluster[i]->core_cycle_parallel_frontend();
          else
            m_cluster[i]->core_cycle_parallel_decode();
        };
        const auto run_cluster_suffix = [&](unsigned i) {
          if (cluster_has_work[i])
            m_cluster[i]->core_cycle_ordered_suffix();
          if (m_config.g_power_simulation_enabled || profile_enabled) {
            const unsigned cluster_active_sms =
                m_cluster[i]->get_n_active_sms();
            if (m_config.g_power_simulation_enabled && cluster_has_work[i])
              *active_sms += cluster_active_sms;
            profile_active_sms += cluster_active_sms;
          }
          if (collect_detailed_timing_observation) {
            const uint64_t observation_start =
                profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
            if (collect_power_observation) {
              m_cluster[i]->get_icnt_stats(
                  m_power_stats->pwr_mem_stat
                      ->n_simt_to_mem[CURRENT_STAT_IDX][i],
                  m_power_stats->pwr_mem_stat
                      ->n_mem_to_simt[CURRENT_STAT_IDX][i]);
              m_cluster[i]->get_cache_stats(
                  m_power_stats->pwr_mem_stat
                      ->core_cache_stats[CURRENT_STAT_IDX]);
            }
            m_cluster[i]->get_current_occupancy(
                gpu_occupancy.aggregate_warp_slot_filled,
                gpu_occupancy.aggregate_theoretical_warp_slots);
            if (profile_resource)
              host_sim_profile::record_cycle_stage(
                  host_sim_profile::CYCLE_DETAILED_OBSERVATION,
                  host_sim_profile::thread_cpu_time_ns() -
                      observation_start);
          }
          if (profile_resource)
            host_sim_profile::record_cluster_core(
                i, host_sim_profile::thread_cpu_time_ns() -
                       cluster_item_start[i]);
        };
        if (host_multi_sm_workers::full_frontend_overlap_enabled()) {
          instruction_commit =
              host_multi_sm_workers::run_coordinator_parallel_coordinator(
                  m_shader_config->n_simt_clusters, run_cluster_prefix,
                  run_cluster_parallel_decode, run_cluster_suffix);
        } else {
          instruction_commit =
              host_multi_sm_workers::run_ordered_parallel_ordered(
                  m_shader_config->n_simt_clusters, run_cluster_prefix,
                  run_cluster_parallel_decode, run_cluster_suffix);
        }
      } else {
        instruction_commit = host_multi_sm_workers::run_ordered(
            m_shader_config->n_simt_clusters, run_cluster);
      }
      gpu_sim_insn += instruction_commit.delta;
      if (instruction_commit.has_instruction_last_update) {
        gpu_sim_insn_last_update_sid =
            instruction_commit.instruction_last_update_sid;
        gpu_sim_insn_last_update = gpu_sim_cycle;
      }
      if (instruction_commit.has_non_instruction_progress) {
        m_non_instruction_progress +=
            instruction_commit.non_instruction_delta;
        m_non_instruction_progress_last_update_sid =
            instruction_commit.non_instruction_last_sid;
        m_non_instruction_progress_last_update = gpu_sim_cycle;
      }
      if (instruction_commit.has_rt_lsu_pending_waiters) {
        rtcore_commit_v02_lsu_sideband_pending_count(
            instruction_commit.rt_lsu_pending_waiters);
      }
    } else {
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i)
        run_cluster(i);
    }
    if (multi_sm_shadow) host_multi_sm_shadow::end_core_tick();
    if (profile_enabled)
      host_sim_profile::record_active_sms(profile_active_sms,
                                          m_config.num_shader());
    if (collect_power_observation) {
      const uint64_t observation_start =
          profile_resource ? host_sim_profile::thread_cpu_time_ns() : 0;
      float temp = 0;
      for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
        temp += m_shader_stats->m_pipeline_duty_cycle[i];
      }
      temp = temp / m_shader_config->num_shader();
      *average_pipeline_duty_cycle = ((*average_pipeline_duty_cycle) + temp);
      if (profile_resource)
        host_sim_profile::record_cycle_stage(
            host_sim_profile::CYCLE_DETAILED_OBSERVATION,
            host_sim_profile::thread_cpu_time_ns() - observation_start);
    }
    // cout<<"Average pipeline duty cycle:
    // "<<*average_pipeline_duty_cycle<<endl;

    if (g_single_step &&
        ((gpu_sim_cycle + gpu_tot_sim_cycle) >= g_single_step)) {
      raise(SIGTRAP);  // Debug breakpoint
    }
    if (rtcore::simulator_profile::pmu_fact_probe_enabled())
      for (unsigned sid=0;sid<m_shader_config->num_shader();++sid)
        rtcore_backend_pmu_fact_cycle_end(sid,gpu_tot_sim_cycle+gpu_sim_cycle);
    gpu_sim_cycle++;

    if (g_interactive_debugger_enabled) gpgpu_debug();

      // McPAT main cycle (interface with McPAT)
#ifdef GPGPUSIM_POWER_MODEL
    if (collect_detailed_timing_observation &&
        m_config.g_power_simulation_enabled) {
      mcpat_cycle(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                  m_power_stats, m_config.gpu_stat_sample_freq,
                  gpu_tot_sim_cycle, gpu_sim_cycle, gpu_tot_sim_insn,
                  gpu_sim_insn);
    }
#endif

    issue_block2core();
    decrement_kernel_latency();

    // Depending on configuration, invalidate the caches once all of threads are
    // completed.
    int all_threads_complete = 1;
    if (m_config.gpgpu_flush_l1_cache) {
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
        if (m_cluster[i]->get_not_completed() == 0)
          m_cluster[i]->cache_invalidate();
        else
          all_threads_complete = 0;
      }
    }

    if (m_config.gpgpu_flush_l2_cache) {
      if (!m_config.gpgpu_flush_l1_cache) {
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          if (m_cluster[i]->get_not_completed() != 0) {
            all_threads_complete = 0;
            break;
          }
        }
      }

      if (all_threads_complete && !m_memory_config->m_L2_config.disabled()) {
        printf("Flushed L2 caches...\n");
        if (m_memory_config->m_L2_config.get_num_lines()) {
          int dlc = 0;
          for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
            dlc = m_memory_sub_partition[i]->flushL2();
            assert(dlc == 0);  // TODO: need to model actual writes to DRAM here
            printf("Dirty lines flushed from L2 %d is %d\n", i, dlc);
          }
        }
      }
    }

    if (!(gpu_sim_cycle % m_config.gpu_stat_sample_freq)) {
      time_t days, hrs, minutes, sec;
      time_t curr_time;
      time(&curr_time);
      unsigned long long elapsed_time =
          MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
      if ((elapsed_time - last_liveness_message_time) >=
              m_config.liveness_message_freq &&
          DTRACE(LIVENESS)) {
        days = elapsed_time / (3600 * 24);
        hrs = elapsed_time / 3600 - 24 * days;
        minutes = elapsed_time / 60 - 60 * (hrs + 24 * days);
        sec = elapsed_time - 60 * (minutes + 60 * (hrs + 24 * days));

        unsigned long long active = 0, total = 0;
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          m_cluster[i]->get_current_occupancy(active, total);
        }
        DPRINTFG(LIVENESS,
                 "uArch: inst.: %lld (ipc=%4.1f, occ=%0.4f\% [%llu / %llu]) "
                 "sim_rate=%u (inst/sec) elapsed = %u:%u:%02u:%02u / %s",
                 gpu_tot_sim_insn + gpu_sim_insn,
                 (double)gpu_sim_insn / (double)gpu_sim_cycle,
                 float(active) / float(total) * 100, active, total,
                 (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time),
                 (unsigned)days, (unsigned)hrs, (unsigned)minutes,
                 (unsigned)sec, ctime(&curr_time));
        fflush(stdout);
        last_liveness_message_time = elapsed_time;
      }
      visualizer_printstat();
      m_memory_stats->memlatstat_lat_pw();
      if (m_config.gpgpu_runtime_stat &&
          (m_config.gpu_runtime_stat_flag != 0)) {
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_BW_STAT) {
          for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
            m_memory_partition_unit[i]->print_stat(stdout);
          printf("maxmrqlatency = %d \n", m_memory_stats->max_mrq_latency);
          printf("maxmflatency = %d \n", m_memory_stats->max_mf_latency);
        }
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SHD_INFO)
          shader_print_runtime_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_L1MISS)
          shader_print_l1_miss_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SCHED)
          shader_print_scheduler_stat(stdout, false);
      }
    }

    if (!(gpu_sim_cycle % 300000)) {
      // deadlock detection
      if (m_config.gpu_deadlock_detect) {
        const bool shader_instructions_stalled =
            gpu_sim_insn == last_gpu_sim_insn;
        const bool non_instruction_progress_stalled =
            m_non_instruction_progress == m_last_non_instruction_progress;
        if (shader_instructions_stalled && non_instruction_progress_stalled) {
          gpu_deadlock = true;
        } else {
          last_gpu_sim_insn = gpu_sim_insn;
          m_last_non_instruction_progress = m_non_instruction_progress;
        }
      }
    }
    try_snap_shot(gpu_sim_cycle);
    spill_log_to_file(stdout, 0, gpu_sim_cycle);

#if (CUDART_VERSION >= 5000)
    // launch device kernel
    gpgpu_ctx->device_runtime->launch_one_device_kernel();
#endif
    if (profile_host)
      host_sim_profile::record_cycle_stage(
          host_sim_profile::CYCLE_CORE,
          host_sim_profile::thread_cpu_time_ns() - stage_start);
  }
  if (profile_enabled)
    host_sim_profile::record_cycle_stage(
        host_sim_profile::CYCLE_TOTAL,
        host_sim_profile::thread_cpu_time_ns() - cycle_total_start);
}

void shader_core_ctx::dump_warp_state(FILE *fout) const {
  fprintf(fout, "\n");
  fprintf(fout, "per warp functional simulation status:\n");
  for (unsigned w = 0; w < m_config->max_warps_per_shader; w++)
    m_warp[w]->print(fout);
}

void gpgpu_sim::perf_memcpy_to_gpu(size_t dst_start_addr, size_t count) {
  if (m_memory_config->m_perf_sim_memcpy) {
    // if(!m_config.trace_driven_mode)    //in trace-driven mode, CUDA runtime
    // can start nre data structure at any position 	assert (dst_start_addr %
    // 32
    //== 0);

    for (unsigned counter = 0; counter < count; counter += 32) {
      const unsigned wr_addr = dst_start_addr + counter;
      addrdec_t raw_addr;
      mem_access_sector_mask_t mask;
      mask.set(wr_addr % 128 / 32);
      m_memory_config->m_address_mapping.addrdec_tlx(wr_addr, &raw_addr);
      const unsigned partition_id =
          raw_addr.sub_partition /
          m_memory_config->m_n_sub_partition_per_memory_channel;
      m_memory_partition_unit[partition_id]->handle_memcpy_to_gpu(
          wr_addr, raw_addr.sub_partition, mask);
    }
  }
}

void gpgpu_sim::dump_rt_pipeline(int sid) const {
  printf("Dumping RT core pipeline state...\n");
  m_cluster[m_shader_config->sid_to_cluster(sid)]->display_rt_pipeline(
          sid, stdout, 0x40 & 0x2E);
}

void gpgpu_sim::dump_pipeline(int mask, int s, int m) const {
  /*
     You may want to use this function while running GPGPU-Sim in gdb.
     One way to do that is add the following to your .gdbinit file:

        define dp
           call g_the_gpu.dump_pipeline_impl((0x40|0x4|0x1),$arg0,0)
        end

     Then, typing "dp 3" will show the contents of the pipeline for shader
     core 3.
  */

  printf("Dumping pipeline state...\n");
  if (!mask) mask = 0xFFFFFFFF;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    if (s != -1) {
      i = s;
    }
    if (mask & 1)
      m_cluster[m_shader_config->sid_to_cluster(i)]->display_pipeline(
          i, stdout, 1, mask & 0x2E);
    if (s != -1) {
      break;
    }
  }
  if (mask & 0x10000) {
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      if (m != -1) {
        i = m;
      }
      printf("DRAM / memory controller %u:\n", i);
      if (mask & 0x100000) m_memory_partition_unit[i]->print_stat(stdout);
      if (mask & 0x1000000) m_memory_partition_unit[i]->visualize();
      if (mask & 0x10000000) m_memory_partition_unit[i]->print(stdout);
      if (m != -1) {
        break;
      }
    }
  }
  fflush(stdout);
}

const shader_core_config *gpgpu_sim::getShaderCoreConfig() {
  return m_shader_config;
}

const memory_config *gpgpu_sim::getMemoryConfig() { return m_memory_config; }

simt_core_cluster *gpgpu_sim::getSIMTCluster() { return *m_cluster; }
