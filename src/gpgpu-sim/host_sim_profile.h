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

// Nested in SHADER_RT_UNIT. These counters split the dominant RT-unit host
// cost without changing simulated timing or enabling profiling by default.
enum rt_stage {
  RT_REPLAY_PREPARE = 0,
  RT_REPLAY_ADVANCE,
  RT_REPLAY_CONSUME,
  RT_INGRESS_RETIRE,
  RT_REQUEST_STATE,
  RT_RESPONSE_WRITEBACK,
  RT_MEMORY_SCHEDULE,
  RT_COMPLETION,
  RT_STAGE_COUNT
};

// Nested in RT_REPLAY_ADVANCE and emitted by the V0.5 replay service.
enum replay_stage {
  REPLAY_SCHEDULER_BEGIN = 0,
  REPLAY_BASE_TICK,
  REPLAY_PRIVATE139,
  REPLAY_ROOT_CONTROL,
  REPLAY_NODE,
  REPLAY_STACKS,
  REPLAY_INSTANCE,
  REPLAY_PRIMITIVE,
  REPLAY_COMPLEX,
  REPLAY_BOUNDARY_RECOVERY,
  REPLAY_RUNTIME_WRITES,
  REPLAY_SIDEBAND,
  REPLAY_PMU_FINALIZE,
  REPLAY_NODE_ORDER,
  REPLAY_NODE_SERVICE,
  REPLAY_NODE_PMU,
  REPLAY_NODE_LOG,
  REPLAY_NODE_RESULT_COMMIT,
  REPLAY_RESULT_ADDRESS,
  REPLAY_RESULT_COLLECT,
  REPLAY_RESULT_ARBITRATE,
  REPLAY_RESULT_APPLY,
  REPLAY_STAGE_COUNT
};

// Optional observation only. These inclusive scopes use the existing
// FUNCTION_UNIT samples; external ACK scopes belong to the response path.
enum rt_detail_stage {
  RT_DETAIL_NODE_ACCEPT = 0,
  RT_DETAIL_INSTANCE_ENTER_ACCEPT,
  RT_DETAIL_INSTANCE_RESTORE_ACCEPT,
  RT_DETAIL_PRIMITIVE_ACCEPT,
  RT_DETAIL_COMPLEX_RESULT,
  RT_DETAIL_NATIVE_ACCEPT,
  RT_DETAIL_CONTEXT_ACK,
  RT_DETAIL_PDS_ACK,
  RT_DETAIL_COMMON_CALL,
  RT_DETAIL_COMMON_BODY,
  RT_DETAIL_COMMON_SETUP,
  RT_DETAIL_CONTEXT_ACK_OFFER,
  RT_DETAIL_PDS_ACK_OFFER,
  RT_DETAIL_STAGE_COUNT
};

// Nested in RT_REPLAY_CONSUME. These counters distinguish fixed per-cycle
// bookkeeping from request offers, cache access and optional observation.
enum replay_consume_stage {
  REPLAY_CONSUME_SETUP = 0,
  REPLAY_CONSUME_READY_ACCOUNTING,
  REPLAY_CONSUME_DIRECT_OFFERS,
  REPLAY_CONSUME_QUEUE_POLICY,
  REPLAY_CONSUME_QUEUE_OFFERS,
  REPLAY_CONSUME_DEFERRED_ACCOUNTING,
  REPLAY_CONSUME_PMU,
  // Nested in DIRECT_OFFERS and QUEUE_OFFERS.
  REPLAY_CONSUME_SHARED_OFFER,
  REPLAY_CONSUME_GLOBAL_OFFER,
  REPLAY_CONSUME_OFFER_ACCOUNTING,
  // Nested in GLOBAL_OFFER.
  REPLAY_CONSUME_L1D_PREPARE,
  REPLAY_CONSUME_L1D_ROUTE,
  REPLAY_CONSUME_L1D_FRONTEND,
  REPLAY_CONSUME_L1D_BACKEND,
  // Consecutive GLOBAL_OFFER segments alongside L1D_BACKEND.
  REPLAY_CONSUME_L1D_MEMFETCH_PREPARE,
  REPLAY_CONSUME_L1D_CACHE_ACCESS,
  REPLAY_CONSUME_STAGE_COUNT
};

// Components called from the V0.5 replay service.  The profile records the
// sampled time separately for calls that did and did not advance state.  A
// no-progress call is not necessarily idle: it may contain a live operation
// waiting for its modeled due cycle or downstream credit.
enum replay_component {
  REPLAY_COMPONENT_PRIVATE139 = 0,
  REPLAY_COMPONENT_ROOT_CONTROL,
  REPLAY_COMPONENT_NODE,
  REPLAY_COMPONENT_INSTANCE,
  REPLAY_COMPONENT_PRIMITIVE,
  REPLAY_COMPONENT_COMPLEX,
  REPLAY_COMPONENT_BOUNDARY_RECOVERY,
  REPLAY_COMPONENT_RUNTIME_WRITES,
  REPLAY_COMPONENT_COUNT
};

enum sample_scope {
  SAMPLE_TOP_LEVEL = 0,
  SAMPLE_SHADER_STAGE,
  SAMPLE_FUNCTION_UNIT,
  SAMPLE_RESOURCE,
  SAMPLE_SCOPE_COUNT
};

// Exact, mutually exclusive coordinator stages for an accepted causal window.
// WINDOW_TOTAL contains the remaining stages and is reported as their parent.
enum window_stage {
  WINDOW_TOTAL = 0,
  WINDOW_PRE,
  WINDOW_WORKER_SCHEDULER,
  WINDOW_OWNER_COMMIT,
  WINDOW_POST,
  WINDOW_TAIL,
  WINDOW_STAGE_COUNT
};

// Nested coordinator work inside WINDOW_PRE or WINDOW_POST.
enum window_coordinator_substage {
  WINDOW_PRE_OWNER_INGRESS = 0,
  WINDOW_PRE_ICNT_REPLY,
  WINDOW_PRE_DRAM,
  WINDOW_PRE_L2,
  WINDOW_PRE_REPLY_TRANSFER,
  WINDOW_POST_L2_INGRESS,
  WINDOW_POST_REQUEST_TRANSFER,
  WINDOW_COORDINATOR_SUBSTAGE_COUNT
};

// Sampled owner-local work around the existing shader/RT stage profiler.
enum window_worker_stage {
  WINDOW_WORKER_INGRESS_LOCAL = 0,
  WINDOW_WORKER_INGRESS_ACCEPT,
  WINDOW_WORKER_CORE,
  WINDOW_WORKER_STAGE_COUNT
};

enum shared_layer_group {
  SHARED_LAYER_DRAM = 0,
  SHARED_LAYER_L2,
  SHARED_LAYER_ICNT_REPLY_SOURCE,
  SHARED_LAYER_ICNT_REQUEST_SOURCE,
  SHARED_LAYER_GROUP_COUNT
};

bool enabled();
bool window_mode_enabled();
bool causal_window_compatible();
bool shared_layer_profile_enabled();
bool begin_shared_layer_sample(shared_layer_group group);
void record_shared_layer_item(shared_layer_group group, unsigned id,
                              uint64_t elapsed_cpu_ns, bool active,
                              uint64_t work_units);
void end_shared_layer_sample(shared_layer_group group, unsigned workers,
                             uint64_t event_cpu_ns);
void begin_cycle();
bool sample_scope_active(sample_scope scope);
uint64_t thread_cpu_time_ns();
uint64_t monotonic_time_ns();

extern const bool rt_detail_gate;
extern thread_local unsigned rt_detail_offer_depth;
bool rt_detail_owner_valid(unsigned sid);
void record_rt_detail_stage(unsigned sid, rt_detail_stage stage,
                            uint64_t elapsed_ns);

// The disabled gate performs no clock read or recorder call. Call-site scopes
// include callee frame entry; a scope inside the callee starts after that entry.
class rt_detail_scope {
 public:
  rt_detail_scope(unsigned sid, rt_detail_stage stage)
      : sid_(sid), stage_(stage), start_(
          rt_detail_gate && sample_scope_active(SAMPLE_FUNCTION_UNIT) &&
                  rt_detail_owner_valid(sid)
              ? thread_cpu_time_ns() : 0) {}
  ~rt_detail_scope() { finish(); }
  void finish() {
    if (start_ == 0) return;
    const uint64_t elapsed = thread_cpu_time_ns() - start_;
    start_ = 0;
    record_rt_detail_stage(sid_, stage_, elapsed);
  }
 private:
  rt_detail_scope(const rt_detail_scope &) = delete;
  rt_detail_scope &operator=(const rt_detail_scope &) = delete;
  unsigned sid_;
  rt_detail_stage stage_;
  uint64_t start_;
};

// Observation context distinguishes immediate ACK handling during an offer
// from deferred response handling. It never drives a memory/model decision.
class rt_detail_offer_context {
 public:
  rt_detail_offer_context()
      : active_(rt_detail_gate && sample_scope_active(SAMPLE_FUNCTION_UNIT)) {
    if (active_) ++rt_detail_offer_depth;
  }
  ~rt_detail_offer_context() {
    if (active_) --rt_detail_offer_depth;
  }
 private:
  rt_detail_offer_context(const rt_detail_offer_context &) = delete;
  rt_detail_offer_context &operator=(const rt_detail_offer_context &) = delete;
  bool active_;
};

void record_window_fallback_cycle();
void record_window_accept(unsigned logical_core_ticks);
void record_window_stage(window_stage stage, uint64_t elapsed_cpu_ns,
                         uint64_t elapsed_wall_ns);
void record_window_coordinator_substage(window_coordinator_substage stage,
                                        uint64_t calls,
                                        uint64_t elapsed_cpu_ns,
                                        uint64_t elapsed_wall_ns);
void begin_window_worker_cycle(unsigned sid, uint64_t logical_cycle);
void end_window_worker_cycle();
void record_window_worker_stage(unsigned sid, window_worker_stage stage,
                                uint64_t elapsed_cpu_ns);

void reset(unsigned sm_count, unsigned cluster_count,
           unsigned l2_partition_count, unsigned dram_channel_count);
void record_cycle_stage(cycle_stage stage, uint64_t elapsed_ns);
void record_shader_stage(unsigned sid, shader_stage stage,
                         uint64_t elapsed_ns);
void record_rt_stage(unsigned sid, rt_stage stage, uint64_t elapsed_ns);
void record_replay_stage(unsigned sid, replay_stage stage,
                         uint64_t elapsed_ns);
void record_replay_consume_stage(unsigned sid, replay_consume_stage stage,
                                 uint64_t elapsed_ns);
void record_replay_component_activity(unsigned sid,
                                      replay_component component,
                                      bool progressed,
                                      uint64_t elapsed_ns);
void record_sm_scan(unsigned sid, bool active, uint64_t elapsed_ns);
void record_cluster_ingress(unsigned cluster_id, uint64_t elapsed_ns);
void record_cluster_core(unsigned cluster_id, uint64_t elapsed_ns);
void record_l2_partition(unsigned partition_id, uint64_t elapsed_ns);
void record_dram_channel(unsigned channel_id, uint64_t elapsed_ns);
void record_active_sms(unsigned active_sms, unsigned configured_sms);
void record_driver_loop(uint64_t elapsed_cpu_ns, uint64_t elapsed_wall_ns);
void record_driver_interval(uint64_t elapsed_cpu_ns,
                            uint64_t wall_start_ns,
                            uint64_t wall_end_ns);
FILE *open_report_output(FILE *fallback, bool *must_close);
void report(FILE *output);

}  // namespace host_sim_profile

#endif
