#ifndef HOST_MULTI_SM_WORKERS_H
#define HOST_MULTI_SM_WORKERS_H

#include <stdint.h>
#include <stdio.h>

#include <functional>

// Default-off persistent host workers for multi-SM bring-up.  The first
// qualification mode executes cluster tasks on worker threads while retaining
// the legacy cluster order with one ordered turn token.
namespace host_multi_sm_workers {

enum {
  kInstructionClassificationBins = 25,
  kInstructionOpcodeBins = 100,
  kInstructionShaderCount = 16,
  kInstructionShaderClassificationBins = 20
};

typedef void (*icnt_descriptor_commit_callback)(void *context, void *data,
                                                unsigned packet_size,
                                                uint64_t origin_cycle);
typedef void (*instruction_completion_commit_callback)(
    void *context, uint64_t pc, uint64_t weighted_latency,
    unsigned instruction_type, uint64_t latency);
typedef void (*functional_instruction_observation_commit_callback)(
    void *context, int kernel_count, uint64_t instruction_count,
    bool classification_enabled,
    const uint64_t *classification_counts,
    const uint64_t *opcode_counts,
    const uint64_t shader_class_counts
        [kInstructionShaderCount]
        [kInstructionShaderClassificationBins]);

struct ordered_tick_commit {
  ordered_tick_commit()
      : delta(0), proposals(0), last_sid(0), has_proposals(false),
        instruction_last_update_proposals(0),
        instruction_last_update_sid(0), has_instruction_last_update(false),
        non_instruction_delta(0), non_instruction_proposals(0),
        non_instruction_last_sid(0), has_non_instruction_progress(false),
        rt_lsu_pending_waiters(0), has_rt_lsu_pending_waiters(false) {}

  uint64_t delta;
  uint64_t proposals;
  unsigned last_sid;
  bool has_proposals;
  uint64_t instruction_last_update_proposals;
  unsigned instruction_last_update_sid;
  bool has_instruction_last_update;
  uint64_t non_instruction_delta;
  uint64_t non_instruction_proposals;
  unsigned non_instruction_last_sid;
  bool has_non_instruction_progress;
  uint64_t rt_lsu_pending_waiters;
  bool has_rt_lsu_pending_waiters;
};

extern const bool g_enabled;
inline bool enabled() { return g_enabled; }

unsigned worker_count();
void reset();
ordered_tick_commit run_ordered(
    unsigned task_count, const std::function<void(unsigned)> &task);
ordered_tick_commit run_ordered_parallel_ordered(
    unsigned task_count,
    const std::function<void(unsigned)> &ordered_prefix,
    const std::function<void(unsigned)> &parallel_body,
    const std::function<void(unsigned)> &ordered_suffix);
ordered_tick_commit run_coordinator_parallel_coordinator(
    unsigned task_count,
    const std::function<void(unsigned)> &ordered_prefix,
    const std::function<void(unsigned)> &parallel_body,
    const std::function<void(unsigned)> &ordered_suffix);
ordered_tick_commit run_parallel(
    unsigned task_count, const std::function<void(unsigned)> &parallel_body);
bool propose_global_instruction_delta(unsigned sid, unsigned active_count);
bool propose_global_instruction_last_update(unsigned sid);
bool propose_non_instruction_progress(unsigned sid);
bool icnt_descriptors_enabled();
bool rt_lsu_pending_proposals_enabled();
bool frontend_overlap_enabled();
bool full_frontend_overlap_enabled();
bool writeback_overlap_enabled();
bool execution_overlap_enabled();
bool full_core_overlap_enabled();
bool owner_local_execution_enabled();
bool owner_queue_static_candidate_enabled();
bool parallel_task_active();
bool current_parallel_owner(unsigned *owner);
void note_owner_local_functional_execution();
bool propose_functional_instruction_observation(
    void *context, int kernel_count, bool classification_enabled,
    unsigned instruction_classification, unsigned space_classification,
    unsigned opcode, unsigned shader,
    functional_instruction_observation_commit_callback commit_callback);
void run_in_stable_rank_section(const std::function<void()> &task);
void run_in_stable_owner_section(const std::function<void()> &task);
bool propose_instruction_completion(
    void *context, uint64_t pc, uint64_t weighted_latency,
    unsigned instruction_type, uint64_t latency,
    instruction_completion_commit_callback commit_callback);
bool update_rt_lsu_pending_waiters(unsigned owner_hw_sid,
                                   uint64_t pending_waiters,
                                   uint64_t *coordinator_total);
bool query_icnt_injection_buffer_full(unsigned source, unsigned packet_size,
                                      bool *full);
bool propose_icnt_injection(unsigned source, unsigned destination, void *data,
                            unsigned packet_size, uint64_t origin_cycle,
                            unsigned request_uid, unsigned access_type,
                            bool texture,
                            void *commit_context = NULL,
                            icnt_descriptor_commit_callback commit_callback =
                                NULL);
void report(FILE *output);

}  // namespace host_multi_sm_workers

#endif
