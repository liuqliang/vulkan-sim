#include "host_multi_sm_workers.h"

#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "icnt_wrapper.h"
#include "host_multi_sm_causal_window.h"
#include "host_multi_sm_causal_window_shadow.h"
#include "mem_fetch.h"

namespace host_multi_sm_workers {
namespace {

thread_local bool g_task_active = false;
thread_local bool g_task_parallel = false;
thread_local unsigned g_task_rank = 0;

uint64_t scheduler_monotonic_ns() {
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
  return static_cast<uint64_t>(now.tv_sec) * UINT64_C(1000000000) +
         static_cast<uint64_t>(now.tv_nsec);
}

uint64_t scheduler_thread_cpu_ns() {
  struct timespec now;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) != 0) return 0;
  return static_cast<uint64_t>(now.tv_sec) * UINT64_C(1000000000) +
         static_cast<uint64_t>(now.tv_nsec);
}

bool read_enabled_once() {
  const char *value = getenv("VULKAN_SIM_HOST_MULTI_SM_PARALLEL_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_icnt_descriptors_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_ICNT_DESCRIPTORS_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_rt_lsu_pending_proposals_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_RT_LSU_PENDING_PROPOSALS_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_frontend_overlap_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_FRONTEND_OVERLAP_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_full_frontend_overlap_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_FULL_FRONTEND_OVERLAP_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_writeback_overlap_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_WRITEBACK_OVERLAP_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_full_core_overlap_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_FULL_CORE_OVERLAP_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_execution_overlap_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_EXECUTION_OVERLAP_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_scheduler_profile_enabled_once() {
  const char *value = getenv("VULKAN_SIM_HOST_MULTI_SM_SCHEDULER_PROFILE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

bool read_host_window_profile_enabled_once() {
  const char *enabled = getenv("VULKAN_SIM_HOST_PROFILE");
  if (enabled == NULL || enabled[0] == '\0' || strcmp(enabled, "0") == 0 ||
      strcasecmp(enabled, "false") == 0 || strcasecmp(enabled, "off") == 0 ||
      strcasecmp(enabled, "no") == 0)
    return false;
  const char *mode = getenv("VULKAN_SIM_HOST_PROFILE_MODE");
  return mode != NULL && strcasecmp(mode, "window") == 0;
}

bool read_owner_queue_profile_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

const char *read_owner_queue_profile_output_path_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE_OUTPUT");
  return value != NULL && value[0] != '\0' ? value : NULL;
}

enum owner_queue_candidate_mode {
  kOwnerQueueCandidateOff = 0,
  kOwnerQueueCandidateStatic = 1,
};

owner_queue_candidate_mode read_owner_queue_candidate_mode_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CANDIDATE");
  if (value == NULL || value[0] == '\0' || strcmp(value, "0") == 0 ||
      strcasecmp(value, "off") == 0)
    return kOwnerQueueCandidateOff;
  if (strcasecmp(value, "static") == 0)
    return kOwnerQueueCandidateStatic;
  fprintf(stderr,
          "VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CANDIDATE must be "
          "off or static; dynamic failed the Phase-A qualification gate\n");
  abort();
}

bool read_owner_local_execution_enabled_once() {
  const char *value =
      getenv("VULKAN_SIM_HOST_MULTI_SM_OWNER_LOCAL_EXECUTION_CANDIDATE");
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "0") != 0 && strcasecmp(value, "false") != 0 &&
         strcasecmp(value, "off") != 0 && strcasecmp(value, "no") != 0;
}

unsigned read_worker_count_once() {
  const char *value = getenv("VULKAN_SIM_HOST_MULTI_SM_WORKERS");
  if (value == NULL || value[0] == '\0') return 2;
  errno = 0;
  char *end = NULL;
  const unsigned long parsed = strtoul(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' || parsed < 1 ||
      parsed > 256) {
    fprintf(stderr,
            "VULKAN_SIM_HOST_MULTI_SM_WORKERS must be an integer in [1,256] "
            "when the parallel candidate is enabled\n");
    abort();
  }
  return static_cast<unsigned>(parsed);
}

const bool g_enabled_value = read_enabled_once();
const bool g_icnt_descriptors_enabled_value =
    g_enabled_value && read_icnt_descriptors_enabled_once();
const bool g_rt_lsu_pending_proposals_enabled_value =
    g_icnt_descriptors_enabled_value &&
    read_rt_lsu_pending_proposals_enabled_once();
const bool g_frontend_overlap_enabled_value =
    g_rt_lsu_pending_proposals_enabled_value &&
    read_frontend_overlap_enabled_once();
const bool g_full_frontend_overlap_enabled_value =
    g_frontend_overlap_enabled_value &&
    read_full_frontend_overlap_enabled_once();
const bool g_full_core_overlap_enabled_value =
    g_full_frontend_overlap_enabled_value &&
    read_full_core_overlap_enabled_once();
const bool g_execution_overlap_enabled_value =
    g_full_frontend_overlap_enabled_value &&
    (read_execution_overlap_enabled_once() ||
     g_full_core_overlap_enabled_value);
const bool g_writeback_overlap_enabled_value =
    g_full_frontend_overlap_enabled_value &&
    (read_writeback_overlap_enabled_once() ||
     g_execution_overlap_enabled_value ||
     g_full_core_overlap_enabled_value);
const bool g_scheduler_profile_enabled_value =
    g_full_core_overlap_enabled_value &&
    (read_scheduler_profile_enabled_once() ||
     read_host_window_profile_enabled_once());
const bool g_owner_queue_profile_requested_value =
    read_owner_queue_profile_enabled_once();
const bool g_owner_queue_profile_enabled_value =
    g_scheduler_profile_enabled_value &&
    g_owner_queue_profile_requested_value;
const char *const g_owner_queue_profile_output_path_value =
    read_owner_queue_profile_output_path_once();
const bool g_owner_local_execution_enabled_value =
    g_full_core_overlap_enabled_value &&
    read_owner_local_execution_enabled_once();
const owner_queue_candidate_mode g_owner_queue_candidate_mode_value =
    read_owner_queue_candidate_mode_once();
const bool g_owner_queue_static_candidate_enabled_value =
    g_owner_queue_candidate_mode_value == kOwnerQueueCandidateStatic;
const unsigned g_worker_count =
    g_enabled_value ? read_worker_count_once() : 2;

const unsigned kOwnerQueueProfileWorkerOptionCount = 7;
const unsigned kOwnerQueueProfileWorkerOptions
    [kOwnerQueueProfileWorkerOptionCount] = {1, 2, 4, 5, 8, 12, 16};

struct owner_queue_profile_scope {
  uint64_t calls;
  uint64_t total_owner_wall_ns;
  uint64_t actual_critical_wall_ns;
  uint64_t static_cyclic_wall_ns[kOwnerQueueProfileWorkerOptionCount];
  uint64_t dynamic_fifo_wall_ns[kOwnerQueueProfileWorkerOptionCount];
  uint64_t ideal_lpt_wall_ns[kOwnerQueueProfileWorkerOptionCount];
  uint64_t work_lower_bound_ns[kOwnerQueueProfileWorkerOptionCount];
};

uint64_t owner_queue_list_makespan(const std::vector<uint64_t> &durations,
                                   unsigned workers) {
  assert(workers != 0);
  std::vector<uint64_t> loads(workers, 0);
  for (size_t rank = 0; rank < durations.size(); ++rank) {
    unsigned selected = 0;
    for (unsigned worker = 1; worker < workers; ++worker) {
      if (loads[worker] < loads[selected]) selected = worker;
    }
    loads[selected] += durations[rank];
  }
  return *std::max_element(loads.begin(), loads.end());
}

uint64_t owner_queue_static_makespan(
    const std::vector<uint64_t> &durations, unsigned workers) {
  assert(workers != 0);
  std::vector<uint64_t> loads(workers, 0);
  for (size_t rank = 0; rank < durations.size(); ++rank)
    loads[rank % workers] += durations[rank];
  return *std::max_element(loads.begin(), loads.end());
}

class ordered_worker_pool {
  struct instruction_completion_proposal {
    void *context;
    uint64_t pc;
    uint64_t weighted_latency;
    unsigned instruction_type;
    uint64_t latency;
    instruction_completion_commit_callback commit_callback;
  };

 public:
  explicit ordered_worker_pool(unsigned count)
      : worker_count_(count), stopping_(false), generation_(0), task_count_(0),
        next_rank_(0), finished_workers_(0), dispatch_ordered_(true),
        dispatch_count_logical_tasks_(false), dispatch_parallel_(false),
        ticks_(0), tasks_(0),
        worker_tasks_(count, 0), instruction_proposals_(0),
        instruction_delta_(0), instruction_commit_ticks_(0),
        instruction_last_update_proposals_(0),
        instruction_last_update_commit_ticks_(0),
        non_instruction_proposals_(0), non_instruction_delta_(0),
        non_instruction_commit_ticks_(0), instruction_context_errors_(0),
        icnt_capacity_queries_(0), icnt_capacity_full_(0),
        icnt_descriptor_proposals_(0), icnt_descriptor_commits_(0),
        icnt_descriptor_commit_ticks_(0), icnt_descriptor_errors_(0),
        rt_lsu_pending_proposals_(0), rt_lsu_pending_commit_ticks_(0),
        rt_lsu_pending_errors_(0), parallel_task_bodies_(0),
        active_parallel_bodies_(0), tick_parallel_max_active_(0),
        parallel_overlap_ticks_(0), parallel_max_active_(0),
        instruction_completion_proposals_(0),
        owner_local_functional_executions_(0), stable_next_rank_(0),
        stable_owner_next_rank_(0), scheduler_dispatch_calls_(0),
        scheduler_dispatch_wall_ns_(0), scheduler_dispatch_cpu_ns_(0),
        scheduler_coordinator_wait_calls_(0),
        scheduler_coordinator_wait_wall_ns_(0),
        scheduler_coordinator_wait_cpu_ns_(0), scheduler_commit_calls_(0),
        scheduler_commit_wall_ns_(0), scheduler_commit_cpu_ns_(0),
        scheduler_worker_generations_(0), scheduler_worker_active_wall_ns_(0),
        scheduler_worker_active_cpu_ns_(0),
        scheduler_worker_critical_wall_ns_(0),
        scheduler_worker_completion_wall_ns_(0),
        scheduler_worker_launch_imbalance_wall_ns_(0),
        scheduler_coordinator_post_completion_wall_ns_(0),
        window_scheduler_dispatch_calls_(0),
        window_scheduler_dispatch_wall_ns_(0),
        window_scheduler_dispatch_cpu_ns_(0),
        window_scheduler_coordinator_wait_calls_(0),
        window_scheduler_coordinator_wait_wall_ns_(0),
        window_scheduler_coordinator_wait_cpu_ns_(0),
        window_scheduler_commit_calls_(0),
        window_scheduler_commit_wall_ns_(0),
        window_scheduler_commit_cpu_ns_(0),
        window_scheduler_worker_generations_(0),
        window_scheduler_worker_active_wall_ns_(0),
        window_scheduler_worker_active_cpu_ns_(0),
        window_scheduler_worker_critical_wall_ns_(0),
        window_scheduler_worker_completion_wall_ns_(0),
        window_scheduler_worker_launch_imbalance_wall_ns_(0),
        window_scheduler_coordinator_post_completion_wall_ns_(0),
        worker_generation_wall_ns_(count, 0),
        worker_generation_cpu_ns_(count, 0),
        worker_generation_end_wall_ns_(count, 0),
        worker_active_wall_ns_(count, 0), worker_active_cpu_ns_(count, 0),
        stable_owner_wait_calls_(0), stable_owner_wait_wall_ns_(0),
        stable_owner_wait_cpu_ns_(0), owner_queue_profile_all_(),
        owner_queue_profile_all_cpu_(), owner_queue_profile_window_(),
        owner_queue_profile_window_cpu_(),
        owner_queue_owner_wall_ns_(count, 0),
        owner_queue_owner_cpu_ns_(count, 0),
        owner_queue_window_owner_wall_ns_(count, 0),
        owner_queue_window_owner_cpu_ns_(count, 0) {
    assert(count >= 1);
    if (g_owner_queue_profile_requested_value &&
        !g_scheduler_profile_enabled_value) {
      fprintf(stderr,
              "VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE requires the "
              "scheduler or window host profiler\n");
      abort();
    }
    if (g_owner_queue_profile_enabled_value &&
        g_owner_queue_profile_output_path_value != NULL) {
      FILE *profile_output =
          fopen(g_owner_queue_profile_output_path_value, "w");
      if (profile_output == NULL) {
        fprintf(stderr,
                "cannot open VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_"
                "PROFILE_OUTPUT '%s': %s\n",
                g_owner_queue_profile_output_path_value, strerror(errno));
        abort();
      }
      fclose(profile_output);
    }
    if (g_owner_queue_static_candidate_enabled_value) {
      if (!g_enabled_value || !g_full_core_overlap_enabled_value ||
          !g_owner_local_execution_enabled_value) {
        fprintf(stderr,
                "VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CANDIDATE=static "
                "requires parallel full-core owner-local execution\n");
        abort();
      }
      printf("VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CONFIG schema=1 "
             "mode=static workers=%u default_off=1 "
             "mapping=owner_rank_mod_worker\n",
             count);
      fflush(stdout);
    }
    for (unsigned worker = 0; worker < count; ++worker) {
      threads_.push_back(
          std::thread(&ordered_worker_pool::worker_loop, this, worker));
    }
  }

  ~ordered_worker_pool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
      generation_++;
    }
    start_cv_.notify_all();
    turn_cv_.notify_all();
    for (size_t i = 0; i < threads_.size(); ++i) threads_[i].join();
  }

  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    assert(finished_workers_ == 0);
    ticks_ = 0;
    tasks_ = 0;
    for (size_t i = 0; i < worker_tasks_.size(); ++i) worker_tasks_[i] = 0;
    instruction_proposals_ = 0;
    instruction_delta_ = 0;
    instruction_commit_ticks_ = 0;
    instruction_last_update_proposals_ = 0;
    instruction_last_update_commit_ticks_ = 0;
    non_instruction_proposals_ = 0;
    non_instruction_delta_ = 0;
    non_instruction_commit_ticks_ = 0;
    instruction_context_errors_ = 0;
    icnt_capacity_queries_ = 0;
    icnt_capacity_full_ = 0;
    icnt_descriptor_proposals_ = 0;
    icnt_descriptor_commits_ = 0;
    icnt_descriptor_commit_ticks_ = 0;
    icnt_descriptor_errors_ = 0;
    rt_lsu_pending_waiters_by_owner_.assign(
        rt_lsu_pending_waiters_by_owner_.size(), 0);
    rt_lsu_pending_proposals_ = 0;
    rt_lsu_pending_commit_ticks_ = 0;
    rt_lsu_pending_errors_ = 0;
    parallel_task_bodies_.store(0, std::memory_order_relaxed);
    active_parallel_bodies_.store(0, std::memory_order_relaxed);
    tick_parallel_max_active_.store(0, std::memory_order_relaxed);
    parallel_overlap_ticks_ = 0;
    parallel_max_active_ = 0;
    instruction_completion_proposals_ = 0;
    owner_local_functional_executions_.store(0, std::memory_order_relaxed);
    scheduler_dispatch_calls_ = 0;
    scheduler_dispatch_wall_ns_ = 0;
    scheduler_dispatch_cpu_ns_ = 0;
    scheduler_coordinator_wait_calls_ = 0;
    scheduler_coordinator_wait_wall_ns_ = 0;
    scheduler_coordinator_wait_cpu_ns_ = 0;
    scheduler_commit_calls_ = 0;
    scheduler_commit_wall_ns_ = 0;
    scheduler_commit_cpu_ns_ = 0;
    scheduler_worker_generations_ = 0;
    scheduler_worker_active_wall_ns_ = 0;
    scheduler_worker_active_cpu_ns_ = 0;
    scheduler_worker_critical_wall_ns_ = 0;
    scheduler_worker_completion_wall_ns_ = 0;
    scheduler_worker_launch_imbalance_wall_ns_ = 0;
    scheduler_coordinator_post_completion_wall_ns_ = 0;
    window_scheduler_dispatch_calls_ = 0;
    window_scheduler_dispatch_wall_ns_ = 0;
    window_scheduler_dispatch_cpu_ns_ = 0;
    window_scheduler_coordinator_wait_calls_ = 0;
    window_scheduler_coordinator_wait_wall_ns_ = 0;
    window_scheduler_coordinator_wait_cpu_ns_ = 0;
    window_scheduler_commit_calls_ = 0;
    window_scheduler_commit_wall_ns_ = 0;
    window_scheduler_commit_cpu_ns_ = 0;
    window_scheduler_worker_generations_ = 0;
    window_scheduler_worker_active_wall_ns_ = 0;
    window_scheduler_worker_active_cpu_ns_ = 0;
    window_scheduler_worker_critical_wall_ns_ = 0;
    window_scheduler_worker_completion_wall_ns_ = 0;
    window_scheduler_worker_launch_imbalance_wall_ns_ = 0;
    window_scheduler_coordinator_post_completion_wall_ns_ = 0;
    std::fill(worker_generation_wall_ns_.begin(),
              worker_generation_wall_ns_.end(), 0);
    std::fill(worker_generation_cpu_ns_.begin(),
              worker_generation_cpu_ns_.end(), 0);
    std::fill(worker_generation_end_wall_ns_.begin(),
              worker_generation_end_wall_ns_.end(), 0);
    std::fill(worker_active_wall_ns_.begin(),
              worker_active_wall_ns_.end(), 0);
    std::fill(worker_active_cpu_ns_.begin(), worker_active_cpu_ns_.end(), 0);
    stable_owner_wait_calls_.store(0, std::memory_order_relaxed);
    stable_owner_wait_wall_ns_.store(0, std::memory_order_relaxed);
    stable_owner_wait_cpu_ns_.store(0, std::memory_order_relaxed);
    owner_queue_profile_all_ = owner_queue_profile_scope();
    owner_queue_profile_all_cpu_ = owner_queue_profile_scope();
    owner_queue_profile_window_ = owner_queue_profile_scope();
    owner_queue_profile_window_cpu_ = owner_queue_profile_scope();
    std::fill(owner_queue_owner_wall_ns_.begin(),
              owner_queue_owner_wall_ns_.end(), 0);
    std::fill(owner_queue_owner_cpu_ns_.begin(),
              owner_queue_owner_cpu_ns_.end(), 0);
    std::fill(owner_queue_window_owner_wall_ns_.begin(),
              owner_queue_window_owner_wall_ns_.end(), 0);
    std::fill(owner_queue_window_owner_cpu_ns_.begin(),
              owner_queue_window_owner_cpu_ns_.end(), 0);
  }

  ordered_tick_commit run(
      unsigned task_count, const std::function<void(unsigned)> &task) {
    prepare_run(task_count);
    dispatch(task, true, true, false);
    return finish_run();
  }

  ordered_tick_commit run_phased(
      unsigned task_count,
      const std::function<void(unsigned)> &ordered_prefix,
      const std::function<void(unsigned)> &parallel_body,
      const std::function<void(unsigned)> &ordered_suffix) {
    prepare_run(task_count);
    dispatch(ordered_prefix, true, true, false);
    if (!has_failure()) dispatch(parallel_body, false, false, true);
    if (!has_failure()) dispatch(ordered_suffix, true, false, false);
    return finish_run();
  }

  ordered_tick_commit run_coordinator_phased(
      unsigned task_count,
      const std::function<void(unsigned)> &ordered_prefix,
      const std::function<void(unsigned)> &parallel_body,
      const std::function<void(unsigned)> &ordered_suffix) {
    prepare_run(task_count);
    run_coordinator_phase(task_count, ordered_prefix, true);
    if (!has_failure()) dispatch(parallel_body, false, false, true);
    if (!has_failure())
      run_coordinator_phase(task_count, ordered_suffix, false);
    return finish_run();
  }

  ordered_tick_commit run_parallel(
      unsigned task_count, const std::function<void(unsigned)> &parallel_body) {
    if (g_owner_queue_static_candidate_enabled_value) {
      if (task_count < worker_count_) abort();
    } else {
      assert(task_count == worker_count_);
    }
    prepare_run(task_count);
    dispatch(parallel_body, false, true, true);
    return finish_run();
  }

  void run_in_stable_rank_section(const std::function<void()> &task) {
    if (!g_task_active || !g_task_parallel) abort();
    const unsigned rank = g_task_rank;
    while (stable_next_rank_.load(std::memory_order_acquire) != rank)
      std::this_thread::yield();
    // The stable-rank middle retains coordinator semantics even though the
    // owning worker executes it.  Shared-effect helpers must therefore use
    // their legacy ordered paths rather than the parallel proposal paths.
    g_task_parallel = false;
    std::exception_ptr failure;
    try {
      task();
    } catch (...) {
      failure = std::current_exception();
    }
    g_task_parallel = true;
    stable_next_rank_.fetch_add(1, std::memory_order_release);
    if (failure) std::rethrow_exception(failure);
  }

  void run_in_stable_owner_section(const std::function<void()> &task) {
    if (!g_task_active || !g_task_parallel || g_task_rank >= task_count_)
      abort();
    wait_for_stable_owner_turn(g_task_rank);
    g_task_parallel = false;
    std::exception_ptr failure;
    try {
      task();
    } catch (...) {
      failure = std::current_exception();
    }
    g_task_parallel = true;
    if (failure) std::rethrow_exception(failure);
  }

  void note_owner_local_functional_execution() {
    if (!g_task_active || !g_task_parallel || g_task_rank >= task_count_)
      abort();
    owner_local_functional_executions_.fetch_add(1,
                                                 std::memory_order_relaxed);
  }

  bool propose_instruction_completion(
      void *context, uint64_t pc, uint64_t weighted_latency,
      unsigned instruction_type, uint64_t latency,
      instruction_completion_commit_callback commit_callback) {
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL || context == NULL || commit_callback == NULL)
      return false;
    instruction_completion_proposal completion = {};
    completion.context = context;
    completion.pc = pc;
    completion.weighted_latency = weighted_latency;
    completion.instruction_type = instruction_type;
    completion.latency = latency;
    completion.commit_callback = commit_callback;
    proposal->instruction_completions.push_back(completion);
    return true;
  }

  bool propose_functional_instruction_observation(
      void *context, int kernel_count, bool classification_enabled,
      unsigned instruction_classification, unsigned space_classification,
      unsigned opcode, unsigned shader,
      functional_instruction_observation_commit_callback commit_callback) {
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL || context == NULL || commit_callback == NULL)
      return false;
    if (!proposal->functional_observation_valid) {
      proposal->functional_observation_valid = true;
      proposal->functional_observation_context = context;
      proposal->functional_observation_kernel_count = kernel_count;
      proposal->functional_observation_commit_callback = commit_callback;
    } else if (proposal->functional_observation_context != context ||
               proposal->functional_observation_kernel_count != kernel_count ||
               proposal->functional_observation_commit_callback !=
                   commit_callback) {
      abort();
    }
    proposal->functional_instruction_count++;
    if (!classification_enabled) return true;
    proposal->functional_classification_enabled = true;
    const unsigned classification_bin =
        instruction_classification < kInstructionClassificationBins
            ? instruction_classification
            : kInstructionClassificationBins - 1;
    proposal->instruction_classification_counts[classification_bin]++;
    if (space_classification != 0) {
      const unsigned space_bin =
          space_classification < kInstructionClassificationBins
              ? space_classification
              : kInstructionClassificationBins - 1;
      proposal->instruction_classification_counts[space_bin]++;
    }
    const unsigned opcode_bin =
        opcode < kInstructionOpcodeBins ? opcode
                                        : kInstructionOpcodeBins - 1;
    proposal->instruction_opcode_counts[opcode_bin]++;
    if (shader < kInstructionShaderCount &&
        instruction_classification <
            kInstructionShaderClassificationBins) {
      proposal->instruction_shader_class_counts
          [shader][instruction_classification]++;
    }
    return true;
  }

  bool propose_global_instruction_delta(unsigned sid, unsigned active_count) {
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL) return false;
    proposal->delta += active_count;
    proposal->proposals++;
    proposal->last_sid = sid;
    return true;
  }

  bool propose_global_instruction_last_update(unsigned sid) {
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL) return false;
    proposal->instruction_last_update_proposals++;
    proposal->instruction_last_update_sid = sid;
    return true;
  }

  bool propose_non_instruction_progress(unsigned sid) {
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL) return false;
    proposal->non_instruction_delta++;
    proposal->non_instruction_proposals++;
    proposal->non_instruction_last_sid = sid;
    return true;
  }

  bool update_rt_lsu_pending_waiters(unsigned owner_hw_sid,
                                     uint64_t pending_waiters,
                                     uint64_t *coordinator_total) {
    if (!g_rt_lsu_pending_proposals_enabled_value) return false;
    if (coordinator_total == NULL) {
      std::lock_guard<std::mutex> lock(mutex_);
      rt_lsu_pending_errors_++;
      abort();
    }
    if (!g_task_active) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (owner_hw_sid >= rt_lsu_pending_waiters_by_owner_.size()) {
        rt_lsu_pending_errors_++;
        abort();
      }
      rt_lsu_pending_waiters_by_owner_[owner_hw_sid] = pending_waiters;
      *coordinator_total = 0;
      for (size_t owner = 0;
           owner < rt_lsu_pending_waiters_by_owner_.size(); ++owner) {
        *coordinator_total += rt_lsu_pending_waiters_by_owner_[owner];
      }
      rt_lsu_pending_proposals_++;
      rt_lsu_pending_commit_ticks_++;
      return true;
    }
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL || owner_hw_sid >= task_count_) {
      std::lock_guard<std::mutex> lock(mutex_);
      rt_lsu_pending_errors_++;
      abort();
    }
    bool updated = false;
    for (size_t index = 0;
         index < proposal->rt_lsu_pending_by_owner.size(); ++index) {
      if (proposal->rt_lsu_pending_by_owner[index].owner_hw_sid ==
          owner_hw_sid) {
        proposal->rt_lsu_pending_by_owner[index].pending_waiters =
            pending_waiters;
        updated = true;
        break;
      }
    }
    if (!updated) {
      rt_lsu_pending_proposal owner_proposal = {};
      owner_proposal.owner_hw_sid = owner_hw_sid;
      owner_proposal.pending_waiters = pending_waiters;
      proposal->rt_lsu_pending_by_owner.push_back(owner_proposal);
    }
    proposal->rt_lsu_pending_proposals++;
    *coordinator_total = UINT64_MAX;
    return true;
  }

  bool query_icnt_injection_buffer_full(unsigned source,
                                        unsigned packet_size, bool *full) {
    if (!g_icnt_descriptors_enabled_value) return false;
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL || full == NULL ||
        !proposal->icnt_snapshot_valid ||
        proposal->icnt_source != source || packet_size == 0) {
      std::lock_guard<std::mutex> lock(mutex_);
      icnt_descriptor_errors_++;
      abort();
    }
    const uint64_t units = icnt_units(packet_size, proposal->icnt_unit_bytes);
    *full = units > proposal->icnt_free_units;
    proposal->icnt_capacity_queries++;
    if (*full) proposal->icnt_capacity_full++;
    return true;
  }

  bool propose_icnt_injection(
      unsigned source, unsigned destination, void *data,
      unsigned packet_size, uint64_t origin_cycle, unsigned request_uid,
      unsigned access_type, bool texture, void *commit_context,
      icnt_descriptor_commit_callback commit_callback) {
    if (!g_icnt_descriptors_enabled_value) return false;
    task_instruction_proposal *proposal = current_proposal();
    if (proposal == NULL || !proposal->icnt_snapshot_valid ||
        proposal->icnt_source != source || data == NULL ||
        packet_size == 0) {
      std::lock_guard<std::mutex> lock(mutex_);
      icnt_descriptor_errors_++;
      abort();
    }
    const uint64_t units = icnt_units(packet_size, proposal->icnt_unit_bytes);
    if (units > proposal->icnt_free_units) {
      std::lock_guard<std::mutex> lock(mutex_);
      icnt_descriptor_errors_++;
      abort();
    }
    icnt_injection_descriptor descriptor = {};
    descriptor.source = source;
    descriptor.destination = destination;
    descriptor.data = data;
    descriptor.packet_size = packet_size;
    descriptor.origin_cycle = origin_cycle;
    descriptor.source_sequence = proposal->icnt_descriptors.size();
    descriptor.request_uid = request_uid;
    descriptor.access_type = access_type;
    descriptor.texture = texture;
    descriptor.commit_context = commit_context;
    descriptor.commit_callback = commit_callback;
    proposal->icnt_descriptors.push_back(descriptor);
    proposal->icnt_free_units -= units;
    return true;
  }

  void report(FILE *output) {
    if (output == NULL) return;
    std::lock_guard<std::mutex> lock(mutex_);
    fprintf(output,
            "VULKAN_SIM_HOST_MULTI_SM_WORKERS schema=1 mode=%s "
            "workers=%u ticks=%llu tasks=%llu parallel_task_bodies=%llu "
            "parallel_overlap_ticks=%llu parallel_max_active=%u "
            "order_errors=0 instruction_proposals=%llu "
            "instruction_delta=%llu instruction_commit_ticks=%llu "
            "instruction_last_update_proposals=%llu "
            "instruction_last_update_commit_ticks=%llu "
            "non_instruction_proposals=%llu non_instruction_delta=%llu "
            "non_instruction_commit_ticks=%llu "
            "instruction_context_errors=%llu "
            "icnt_descriptors=%u icnt_capacity_queries=%llu "
            "icnt_capacity_full=%llu icnt_descriptor_proposals=%llu "
            "icnt_descriptor_commits=%llu "
            "icnt_descriptor_commit_ticks=%llu "
            "icnt_descriptor_errors=%llu "
            "rt_lsu_pending_proposals_enabled=%u "
            "rt_lsu_pending_proposals=%llu "
            "rt_lsu_pending_commit_ticks=%llu "
            "rt_lsu_pending_errors=%llu frontend_overlap=%u "
            "full_frontend_overlap=%u writeback_overlap=%u "
            "execution_overlap=%u full_core_overlap=%u "
            "owner_local_execution=%u "
            "owner_local_functional_executions=%llu "
            "instruction_completion_proposals=%llu worker_tasks=",
            g_full_core_overlap_enabled_value
                ? "parallel_full_core"
                : (g_execution_overlap_enabled_value
                ? "parallel_execution_ordered_issue"
                : (g_writeback_overlap_enabled_value
                ? "pipelined_writeback_frontend"
                : (g_full_frontend_overlap_enabled_value
                ? "phased_full_frontend"
                : (g_frontend_overlap_enabled_value ? "phased_frontend"
                                                    : "ordered_turn")))),
            worker_count_, static_cast<unsigned long long>(ticks_),
            static_cast<unsigned long long>(tasks_),
            static_cast<unsigned long long>(
                parallel_task_bodies_.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(parallel_overlap_ticks_),
            parallel_max_active_,
            static_cast<unsigned long long>(instruction_proposals_),
            static_cast<unsigned long long>(instruction_delta_),
            static_cast<unsigned long long>(instruction_commit_ticks_),
            static_cast<unsigned long long>(
                instruction_last_update_proposals_),
            static_cast<unsigned long long>(
                instruction_last_update_commit_ticks_),
            static_cast<unsigned long long>(non_instruction_proposals_),
            static_cast<unsigned long long>(non_instruction_delta_),
            static_cast<unsigned long long>(non_instruction_commit_ticks_),
            static_cast<unsigned long long>(instruction_context_errors_),
            g_icnt_descriptors_enabled_value ? 1u : 0u,
            static_cast<unsigned long long>(icnt_capacity_queries_),
            static_cast<unsigned long long>(icnt_capacity_full_),
            static_cast<unsigned long long>(icnt_descriptor_proposals_),
            static_cast<unsigned long long>(icnt_descriptor_commits_),
            static_cast<unsigned long long>(icnt_descriptor_commit_ticks_),
            static_cast<unsigned long long>(icnt_descriptor_errors_),
            g_rt_lsu_pending_proposals_enabled_value ? 1u : 0u,
            static_cast<unsigned long long>(rt_lsu_pending_proposals_),
            static_cast<unsigned long long>(rt_lsu_pending_commit_ticks_),
            static_cast<unsigned long long>(rt_lsu_pending_errors_),
            g_frontend_overlap_enabled_value ? 1u : 0u,
            g_full_frontend_overlap_enabled_value ? 1u : 0u,
            g_writeback_overlap_enabled_value ? 1u : 0u,
            g_execution_overlap_enabled_value ? 1u : 0u,
            g_full_core_overlap_enabled_value ? 1u : 0u,
            g_owner_local_execution_enabled_value ? 1u : 0u,
            static_cast<unsigned long long>(
                owner_local_functional_executions_.load(
                    std::memory_order_relaxed)),
            static_cast<unsigned long long>(
                instruction_completion_proposals_));
    for (size_t i = 0; i < worker_tasks_.size(); ++i) {
      fprintf(output, "%s%llu", i == 0 ? "" : ",",
              static_cast<unsigned long long>(worker_tasks_[i]));
    }
    fprintf(output, "\n");
    if (g_scheduler_profile_enabled_value) {
      fprintf(output,
              "VULKAN_SIM_HOST_MULTI_SM_SCHEDULER_PROFILE schema=2 "
              "dispatch_calls=%llu dispatch_wall_ns=%llu "
              "dispatch_cpu_ns=%llu coordinator_wait_calls=%llu "
              "coordinator_wait_wall_ns=%llu "
              "coordinator_wait_cpu_ns=%llu commit_calls=%llu "
              "commit_wall_ns=%llu commit_cpu_ns=%llu "
              "worker_generations=%llu worker_active_wall_ns=%llu "
              "worker_active_cpu_ns=%llu "
              "worker_critical_wall_ns=%llu "
              "worker_completion_wall_ns=%llu "
              "worker_launch_imbalance_wall_ns=%llu "
              "coordinator_post_completion_wall_ns=%llu "
              "stable_owner_wait_calls=%llu "
              "stable_owner_wait_wall_ns=%llu "
              "stable_owner_wait_cpu_ns=%llu\n",
              static_cast<unsigned long long>(scheduler_dispatch_calls_),
              static_cast<unsigned long long>(scheduler_dispatch_wall_ns_),
              static_cast<unsigned long long>(scheduler_dispatch_cpu_ns_),
              static_cast<unsigned long long>(
                  scheduler_coordinator_wait_calls_),
              static_cast<unsigned long long>(
                  scheduler_coordinator_wait_wall_ns_),
              static_cast<unsigned long long>(
                  scheduler_coordinator_wait_cpu_ns_),
              static_cast<unsigned long long>(scheduler_commit_calls_),
              static_cast<unsigned long long>(scheduler_commit_wall_ns_),
              static_cast<unsigned long long>(scheduler_commit_cpu_ns_),
              static_cast<unsigned long long>(scheduler_worker_generations_),
              static_cast<unsigned long long>(scheduler_worker_active_wall_ns_),
              static_cast<unsigned long long>(scheduler_worker_active_cpu_ns_),
              static_cast<unsigned long long>(
                  scheduler_worker_critical_wall_ns_),
              static_cast<unsigned long long>(
                  scheduler_worker_completion_wall_ns_),
              static_cast<unsigned long long>(
                  scheduler_worker_launch_imbalance_wall_ns_),
              static_cast<unsigned long long>(
                  scheduler_coordinator_post_completion_wall_ns_),
              static_cast<unsigned long long>(
                  stable_owner_wait_calls_.load(std::memory_order_relaxed)),
              static_cast<unsigned long long>(
                  stable_owner_wait_wall_ns_.load(std::memory_order_relaxed)),
              static_cast<unsigned long long>(
                  stable_owner_wait_cpu_ns_.load(std::memory_order_relaxed)));
      fprintf(output,
              "VULKAN_SIM_HOST_MULTI_SM_WINDOW_SCHEDULER_PROFILE schema=1 "
              "dispatch_calls=%llu dispatch_wall_ns=%llu "
              "dispatch_cpu_ns=%llu coordinator_wait_calls=%llu "
              "coordinator_wait_wall_ns=%llu "
              "coordinator_wait_cpu_ns=%llu commit_calls=%llu "
              "commit_wall_ns=%llu commit_cpu_ns=%llu "
              "worker_generations=%llu worker_active_wall_ns=%llu "
              "worker_active_cpu_ns=%llu "
              "worker_critical_wall_ns=%llu "
              "worker_completion_wall_ns=%llu "
              "worker_launch_imbalance_wall_ns=%llu "
              "coordinator_post_completion_wall_ns=%llu\n",
              static_cast<unsigned long long>(
                  window_scheduler_dispatch_calls_),
              static_cast<unsigned long long>(
                  window_scheduler_dispatch_wall_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_dispatch_cpu_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_coordinator_wait_calls_),
              static_cast<unsigned long long>(
                  window_scheduler_coordinator_wait_wall_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_coordinator_wait_cpu_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_commit_calls_),
              static_cast<unsigned long long>(
                  window_scheduler_commit_wall_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_commit_cpu_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_worker_generations_),
              static_cast<unsigned long long>(
                  window_scheduler_worker_active_wall_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_worker_active_cpu_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_worker_critical_wall_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_worker_completion_wall_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_worker_launch_imbalance_wall_ns_),
              static_cast<unsigned long long>(
                  window_scheduler_coordinator_post_completion_wall_ns_));
      fprintf(output,
              "VULKAN_SIM_HOST_MULTI_SM_SCHEDULER_WORKERS schema=1 "
              "active_wall_ns=");
      for (size_t i = 0; i < worker_active_wall_ns_.size(); ++i) {
        fprintf(output, "%s%llu", i == 0 ? "" : ",",
                static_cast<unsigned long long>(worker_active_wall_ns_[i]));
      }
      fprintf(output, " active_cpu_ns=");
      for (size_t i = 0; i < worker_active_cpu_ns_.size(); ++i) {
        fprintf(output, "%s%llu", i == 0 ? "" : ",",
                static_cast<unsigned long long>(worker_active_cpu_ns_[i]));
      }
      fprintf(output, "\n");
      if (g_owner_queue_profile_enabled_value) {
        FILE *owner_profile_output = output;
        if (g_owner_queue_profile_output_path_value != NULL) {
          owner_profile_output =
              fopen(g_owner_queue_profile_output_path_value, "w");
          if (owner_profile_output == NULL) {
            fprintf(stderr,
                    "cannot open VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_"
                    "PROFILE_OUTPUT '%s': %s\n",
                    g_owner_queue_profile_output_path_value, strerror(errno));
            abort();
          }
        }
        report_owner_queue_profile_scope(
            owner_profile_output, "all", "wall", owner_queue_profile_all_,
            owner_queue_owner_wall_ns_, owner_queue_owner_cpu_ns_);
        report_owner_queue_profile_scope(
            owner_profile_output, "all", "cpu", owner_queue_profile_all_cpu_,
            owner_queue_owner_wall_ns_, owner_queue_owner_cpu_ns_);
        report_owner_queue_profile_scope(
            owner_profile_output, "window", "wall",
            owner_queue_profile_window_,
            owner_queue_window_owner_wall_ns_,
            owner_queue_window_owner_cpu_ns_);
        report_owner_queue_profile_scope(
            owner_profile_output, "window", "cpu",
            owner_queue_profile_window_cpu_,
            owner_queue_window_owner_wall_ns_,
            owner_queue_window_owner_cpu_ns_);
        if (owner_profile_output != output) fclose(owner_profile_output);
      }
    }
  }

 private:
  void report_owner_queue_profile_scope(
      FILE *output, const char *scope_name, const char *metric_name,
      const owner_queue_profile_scope &scope,
      const std::vector<uint64_t> &owner_wall_ns,
      const std::vector<uint64_t> &owner_cpu_ns) const {
    fprintf(output,
            "VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE schema=1 "
            "scope=%s metric=%s calls=%llu owners=%zu worker_options=",
            scope_name, metric_name,
            static_cast<unsigned long long>(scope.calls),
            owner_wall_ns.size());
    for (unsigned option = 0;
         option < kOwnerQueueProfileWorkerOptionCount; ++option)
      fprintf(output, "%s%u", option == 0 ? "" : ",",
              kOwnerQueueProfileWorkerOptions[option]);
    fprintf(output, " total_owner_wall_ns=%llu actual_critical_wall_ns=%llu "
                    "static_cyclic_wall_ns=",
            static_cast<unsigned long long>(scope.total_owner_wall_ns),
            static_cast<unsigned long long>(scope.actual_critical_wall_ns));
    for (unsigned option = 0;
         option < kOwnerQueueProfileWorkerOptionCount; ++option)
      fprintf(output, "%s%llu", option == 0 ? "" : ",",
              static_cast<unsigned long long>(
                  scope.static_cyclic_wall_ns[option]));
    fprintf(output, " dynamic_fifo_wall_ns=");
    for (unsigned option = 0;
         option < kOwnerQueueProfileWorkerOptionCount; ++option)
      fprintf(output, "%s%llu", option == 0 ? "" : ",",
              static_cast<unsigned long long>(
                  scope.dynamic_fifo_wall_ns[option]));
    fprintf(output, " ideal_lpt_wall_ns=");
    for (unsigned option = 0;
         option < kOwnerQueueProfileWorkerOptionCount; ++option)
      fprintf(output, "%s%llu", option == 0 ? "" : ",",
              static_cast<unsigned long long>(
                  scope.ideal_lpt_wall_ns[option]));
    fprintf(output, " work_lower_bound_ns=");
    for (unsigned option = 0;
         option < kOwnerQueueProfileWorkerOptionCount; ++option)
      fprintf(output, "%s%llu", option == 0 ? "" : ",",
              static_cast<unsigned long long>(
                  scope.work_lower_bound_ns[option]));
    fprintf(output, " owner_wall_ns=");
    for (size_t owner = 0; owner < owner_wall_ns.size(); ++owner)
      fprintf(output, "%s%llu", owner == 0 ? "" : ",",
              static_cast<unsigned long long>(owner_wall_ns[owner]));
    fprintf(output, " owner_cpu_ns=");
    for (size_t owner = 0; owner < owner_cpu_ns.size(); ++owner)
      fprintf(output, "%s%llu", owner == 0 ? "" : ",",
              static_cast<unsigned long long>(owner_cpu_ns[owner]));
    fprintf(output, "\n");
  }

  void record_owner_queue_profile_scope(
      owner_queue_profile_scope *scope,
      const std::vector<uint64_t> &durations) {
    assert(scope != NULL && !durations.empty());
    uint64_t total = 0;
    uint64_t maximum = 0;
    for (size_t rank = 0; rank < durations.size(); ++rank) {
      total += durations[rank];
      maximum = std::max(maximum, durations[rank]);
    }
    scope->calls++;
    scope->total_owner_wall_ns += total;
    scope->actual_critical_wall_ns += maximum;

    std::vector<uint64_t> lpt_durations = durations;
    std::sort(lpt_durations.begin(), lpt_durations.end(),
              std::greater<uint64_t>());
    for (unsigned option = 0;
         option < kOwnerQueueProfileWorkerOptionCount; ++option) {
      const unsigned workers = kOwnerQueueProfileWorkerOptions[option];
      scope->static_cyclic_wall_ns[option] +=
          owner_queue_static_makespan(durations, workers);
      scope->dynamic_fifo_wall_ns[option] +=
          owner_queue_list_makespan(durations, workers);
      scope->ideal_lpt_wall_ns[option] +=
          owner_queue_list_makespan(lpt_durations, workers);
      scope->work_lower_bound_ns[option] +=
          std::max(maximum, (total + workers - 1) / workers);
    }
  }

  void record_owner_queue_profile(bool window_scheduler, bool ordered,
                                  bool parallel) {
    if (!g_owner_queue_profile_enabled_value || ordered || !parallel) return;
    if (task_count_ != worker_count_ || task_count_ != 16 ||
        owner_queue_owner_wall_ns_.size() != task_count_) {
      fprintf(stderr,
              "VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE requires "
              "one-to-one 16-owner profiling\n");
      abort();
    }
    const std::vector<uint64_t> durations = worker_generation_wall_ns_;
    record_owner_queue_profile_scope(&owner_queue_profile_all_, durations);
    record_owner_queue_profile_scope(&owner_queue_profile_all_cpu_,
                                     worker_generation_cpu_ns_);
    for (unsigned owner = 0; owner < task_count_; ++owner) {
      owner_queue_owner_wall_ns_[owner] +=
          worker_generation_wall_ns_[owner];
      owner_queue_owner_cpu_ns_[owner] +=
          worker_generation_cpu_ns_[owner];
    }
    if (!window_scheduler) return;
    record_owner_queue_profile_scope(&owner_queue_profile_window_,
                                     durations);
    record_owner_queue_profile_scope(&owner_queue_profile_window_cpu_,
                                     worker_generation_cpu_ns_);
    for (unsigned owner = 0; owner < task_count_; ++owner) {
      owner_queue_window_owner_wall_ns_[owner] +=
          worker_generation_wall_ns_[owner];
      owner_queue_window_owner_cpu_ns_[owner] +=
          worker_generation_cpu_ns_[owner];
    }
  }

  void run_coordinator_phase(unsigned task_count,
                             const std::function<void(unsigned)> &task,
                             bool count_logical_tasks) {
    for (unsigned rank = 0; rank < task_count; ++rank) {
      g_task_active = true;
      g_task_parallel = false;
      g_task_rank = rank;
      try {
        task(rank);
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!failure_) failure_ = std::current_exception();
      }
      g_task_active = false;
      if (count_logical_tasks)
        worker_tasks_[rank % worker_count_]++;
      if (has_failure()) return;
    }
  }

  void prepare_run(unsigned task_count) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      assert(finished_workers_ == 0);
      assert(!task_);
      task_count_ = task_count;
      next_rank_ = 0;
      failure_ = std::exception_ptr();
      ticks_++;
      tasks_ += task_count;
      task_instruction_proposals_.assign(task_count,
                                         task_instruction_proposal());
      if (g_rt_lsu_pending_proposals_enabled_value &&
          rt_lsu_pending_waiters_by_owner_.size() != task_count) {
        rt_lsu_pending_waiters_by_owner_.assign(task_count, 0);
      }
      if (g_icnt_descriptors_enabled_value) {
        for (unsigned rank = 0; rank < task_count; ++rank) {
          task_instruction_proposal &proposal =
              task_instruction_proposals_[rank];
          icnt_get_input_buffer_snapshot(
              rank, &proposal.icnt_free_units,
              &proposal.icnt_unit_bytes);
          proposal.icnt_source = rank;
          proposal.icnt_snapshot_valid = true;
        }
      }
    }
  }

  bool has_failure() {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<bool>(failure_);
  }

  void dispatch(const std::function<void(unsigned)> &task, bool ordered,
                bool count_logical_tasks, bool parallel) {
    const bool window_scheduler =
        g_scheduler_profile_enabled_value &&
        host_multi_sm_causal_window::worker_window_active();
    const uint64_t dispatch_wall_start =
        g_scheduler_profile_enabled_value ? scheduler_monotonic_ns() : 0;
    const uint64_t dispatch_cpu_start =
        g_scheduler_profile_enabled_value ? scheduler_thread_cpu_ns() : 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      assert(finished_workers_ == 0);
      assert(!task_);
      task_ = task;
      next_rank_ = 0;
      dispatch_ordered_ = ordered;
      dispatch_count_logical_tasks_ = count_logical_tasks;
      dispatch_parallel_ = parallel;
      if (parallel) {
        stable_next_rank_.store(0, std::memory_order_relaxed);
        stable_owner_next_rank_.store(0, std::memory_order_relaxed);
        active_parallel_bodies_.store(0, std::memory_order_relaxed);
        tick_parallel_max_active_.store(0, std::memory_order_relaxed);
      }
      generation_++;
    }
    start_cv_.notify_all();

    const uint64_t wait_wall_start =
        g_scheduler_profile_enabled_value ? scheduler_monotonic_ns() : 0;
    const uint64_t wait_cpu_start =
        g_scheduler_profile_enabled_value ? scheduler_thread_cpu_ns() : 0;
    if (g_scheduler_profile_enabled_value) {
      const uint64_t dispatch_wall_ns =
          wait_wall_start - dispatch_wall_start;
      const uint64_t dispatch_cpu_ns = wait_cpu_start - dispatch_cpu_start;
      scheduler_dispatch_calls_++;
      scheduler_dispatch_wall_ns_ += dispatch_wall_ns;
      scheduler_dispatch_cpu_ns_ += dispatch_cpu_ns;
      if (window_scheduler) {
        window_scheduler_dispatch_calls_++;
        window_scheduler_dispatch_wall_ns_ += dispatch_wall_ns;
        window_scheduler_dispatch_cpu_ns_ += dispatch_cpu_ns;
      }
    }

    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock,
                  [this] { return finished_workers_ == worker_count_; });
    if (g_scheduler_profile_enabled_value) {
      const uint64_t wait_wall_end = scheduler_monotonic_ns();
      const uint64_t wait_cpu_end = scheduler_thread_cpu_ns();
      scheduler_coordinator_wait_calls_++;
      const uint64_t wait_wall_ns = wait_wall_end - wait_wall_start;
      const uint64_t wait_cpu_ns = wait_cpu_end - wait_cpu_start;
      scheduler_coordinator_wait_wall_ns_ += wait_wall_ns;
      scheduler_coordinator_wait_cpu_ns_ += wait_cpu_ns;
      if (window_scheduler) {
        window_scheduler_coordinator_wait_calls_++;
        window_scheduler_coordinator_wait_wall_ns_ += wait_wall_ns;
        window_scheduler_coordinator_wait_cpu_ns_ += wait_cpu_ns;
      }
      uint64_t tick_worker_critical_wall_ns = 0;
      uint64_t tick_worker_latest_end_wall_ns = 0;
      for (unsigned worker = 0; worker < worker_count_; ++worker) {
        const uint64_t active_wall = worker_generation_wall_ns_[worker];
        const uint64_t active_cpu = worker_generation_cpu_ns_[worker];
        scheduler_worker_active_wall_ns_ += active_wall;
        scheduler_worker_active_cpu_ns_ += active_cpu;
        if (window_scheduler) {
          window_scheduler_worker_active_wall_ns_ += active_wall;
          window_scheduler_worker_active_cpu_ns_ += active_cpu;
        }
        worker_active_wall_ns_[worker] += active_wall;
        worker_active_cpu_ns_[worker] += active_cpu;
        if (active_wall > tick_worker_critical_wall_ns)
          tick_worker_critical_wall_ns = active_wall;
        if (worker_generation_end_wall_ns_[worker] >
            tick_worker_latest_end_wall_ns)
          tick_worker_latest_end_wall_ns =
              worker_generation_end_wall_ns_[worker];
      }
      record_owner_queue_profile(window_scheduler, ordered, parallel);
      scheduler_worker_generations_ += worker_count_;
      scheduler_worker_critical_wall_ns_ +=
          tick_worker_critical_wall_ns;
      if (window_scheduler) {
        window_scheduler_worker_generations_ += worker_count_;
        window_scheduler_worker_critical_wall_ns_ +=
            tick_worker_critical_wall_ns;
      }
      const uint64_t tick_worker_completion_wall_ns =
          tick_worker_latest_end_wall_ns > wait_wall_start
              ? tick_worker_latest_end_wall_ns - wait_wall_start
              : 0;
      scheduler_worker_completion_wall_ns_ +=
          tick_worker_completion_wall_ns;
      if (window_scheduler)
        window_scheduler_worker_completion_wall_ns_ +=
            tick_worker_completion_wall_ns;
      if (tick_worker_completion_wall_ns > tick_worker_critical_wall_ns)
        scheduler_worker_launch_imbalance_wall_ns_ +=
            tick_worker_completion_wall_ns - tick_worker_critical_wall_ns;
      if (window_scheduler &&
          tick_worker_completion_wall_ns > tick_worker_critical_wall_ns)
        window_scheduler_worker_launch_imbalance_wall_ns_ +=
            tick_worker_completion_wall_ns - tick_worker_critical_wall_ns;
      if (wait_wall_end > tick_worker_latest_end_wall_ns)
        scheduler_coordinator_post_completion_wall_ns_ +=
            wait_wall_end - tick_worker_latest_end_wall_ns;
      if (window_scheduler && wait_wall_end > tick_worker_latest_end_wall_ns)
        window_scheduler_coordinator_post_completion_wall_ns_ +=
            wait_wall_end - tick_worker_latest_end_wall_ns;
    }
    finished_workers_ = 0;
    task_ = std::function<void(unsigned)>();
    if (parallel) {
      const unsigned tick_max =
          tick_parallel_max_active_.load(std::memory_order_relaxed);
      if (tick_max >= 2) parallel_overlap_ticks_++;
      if (tick_max > parallel_max_active_) parallel_max_active_ = tick_max;
    }
  }

  ordered_tick_commit finish_run() {
    const bool window_scheduler =
        g_scheduler_profile_enabled_value &&
        host_multi_sm_causal_window::worker_window_active();
    const uint64_t commit_wall_start =
        g_scheduler_profile_enabled_value ? scheduler_monotonic_ns() : 0;
    const uint64_t commit_cpu_start =
        g_scheduler_profile_enabled_value ? scheduler_thread_cpu_ns() : 0;
    std::unique_lock<std::mutex> lock(mutex_);
    const std::exception_ptr failure = failure_;
    ordered_tick_commit commit;
    bool has_rt_lsu_pending_proposals = false;
    for (unsigned rank = 0; rank < task_instruction_proposals_.size();
         ++rank) {
      const task_instruction_proposal &proposal =
          task_instruction_proposals_[rank];
      commit.delta += proposal.delta;
      commit.proposals += proposal.proposals;
      if (proposal.proposals != 0) {
        commit.last_sid = proposal.last_sid;
        commit.has_proposals = true;
      }
      commit.instruction_last_update_proposals +=
          proposal.instruction_last_update_proposals;
      if (proposal.instruction_last_update_proposals != 0) {
        commit.instruction_last_update_sid =
            proposal.instruction_last_update_sid;
        commit.has_instruction_last_update = true;
      }
      commit.non_instruction_delta += proposal.non_instruction_delta;
      commit.non_instruction_proposals += proposal.non_instruction_proposals;
      if (proposal.non_instruction_proposals != 0) {
        commit.non_instruction_last_sid = proposal.non_instruction_last_sid;
        commit.has_non_instruction_progress = true;
      }
      if (!proposal.rt_lsu_pending_by_owner.empty()) {
        if (!g_rt_lsu_pending_proposals_enabled_value) {
          rt_lsu_pending_errors_++;
          abort();
        }
        for (size_t index = 0;
             index < proposal.rt_lsu_pending_by_owner.size(); ++index) {
          const rt_lsu_pending_proposal &owner_proposal =
              proposal.rt_lsu_pending_by_owner[index];
          if (owner_proposal.owner_hw_sid >=
              rt_lsu_pending_waiters_by_owner_.size()) {
            rt_lsu_pending_errors_++;
            abort();
          }
          rt_lsu_pending_waiters_by_owner_[owner_proposal.owner_hw_sid] =
              owner_proposal.pending_waiters;
        }
        rt_lsu_pending_proposals_ += proposal.rt_lsu_pending_proposals;
        has_rt_lsu_pending_proposals = true;
      }
      for (size_t index = 0;
           index < proposal.instruction_completions.size(); ++index) {
        const instruction_completion_proposal &completion =
            proposal.instruction_completions[index];
        completion.commit_callback(
            completion.context, completion.pc,
            completion.weighted_latency, completion.instruction_type,
            completion.latency);
        instruction_completion_proposals_++;
      }
      if (proposal.functional_observation_valid) {
        proposal.functional_observation_commit_callback(
            proposal.functional_observation_context,
            proposal.functional_observation_kernel_count,
            proposal.functional_instruction_count,
            proposal.functional_classification_enabled,
            proposal.instruction_classification_counts,
            proposal.instruction_opcode_counts,
            proposal.instruction_shader_class_counts);
      }
      icnt_capacity_queries_ += proposal.icnt_capacity_queries;
      icnt_capacity_full_ += proposal.icnt_capacity_full;
      icnt_descriptor_proposals_ += proposal.icnt_descriptors.size();
    }
    instruction_proposals_ += commit.proposals;
    instruction_delta_ += commit.delta;
    if (commit.has_proposals) instruction_commit_ticks_++;
    instruction_last_update_proposals_ +=
        commit.instruction_last_update_proposals;
    if (commit.has_instruction_last_update)
      instruction_last_update_commit_ticks_++;
    non_instruction_proposals_ += commit.non_instruction_proposals;
    non_instruction_delta_ += commit.non_instruction_delta;
    if (commit.has_non_instruction_progress) non_instruction_commit_ticks_++;
    if (has_rt_lsu_pending_proposals) {
      for (size_t owner = 0;
           owner < rt_lsu_pending_waiters_by_owner_.size(); ++owner) {
        commit.rt_lsu_pending_waiters +=
            rt_lsu_pending_waiters_by_owner_[owner];
      }
      commit.has_rt_lsu_pending_waiters = true;
      rt_lsu_pending_commit_ticks_++;
    }
    lock.unlock();
    if (failure) std::rethrow_exception(failure);
    uint64_t committed_descriptors = 0;
    if (g_icnt_descriptors_enabled_value) {
      std::vector<icnt_injection_descriptor *> descriptors;
      for (unsigned rank = 0; rank < task_instruction_proposals_.size();
           ++rank) {
        task_instruction_proposal &proposal =
            task_instruction_proposals_[rank];
        for (size_t index = 0; index < proposal.icnt_descriptors.size();
             ++index)
          descriptors.push_back(&proposal.icnt_descriptors[index]);
      }
      std::stable_sort(
          descriptors.begin(), descriptors.end(),
          [](const icnt_injection_descriptor *left,
             const icnt_injection_descriptor *right) {
            if (left->origin_cycle != right->origin_cycle)
              return left->origin_cycle < right->origin_cycle;
            if (left->source != right->source)
              return left->source < right->source;
            return left->source_sequence < right->source_sequence;
          });
      for (size_t index = 0; index < descriptors.size(); ++index) {
        icnt_injection_descriptor &descriptor = *descriptors[index];
        if (host_multi_sm_causal_window_shadow::enabled()) {
          descriptor.source_sequence =
              host_multi_sm_causal_window_shadow::record_request(
                  descriptor.origin_cycle, descriptor.source,
                  descriptor.request_uid, descriptor.access_type,
                  descriptor.texture);
          static_cast<mem_fetch *>(descriptor.data)
              ->set_host_multi_sm_causal_window_injection(
                  descriptor.origin_cycle, descriptor.source,
                  descriptor.source_sequence);
        }
        if (descriptor.commit_callback != NULL) {
          descriptor.commit_callback(
              descriptor.commit_context, descriptor.data,
              descriptor.packet_size, descriptor.origin_cycle);
        }
        if (host_multi_sm_causal_window::worker_window_active()) {
          icnt_push_local_deferred(
              descriptor.source, descriptor.destination, descriptor.data,
              descriptor.packet_size, descriptor.origin_cycle + 1);
        } else {
          ::icnt_push(descriptor.source, descriptor.destination,
                      descriptor.data, descriptor.packet_size);
        }
        committed_descriptors++;
      }
      icnt_descriptor_commits_ += committed_descriptors;
      if (committed_descriptors != 0) icnt_descriptor_commit_ticks_++;
    }
    if (g_scheduler_profile_enabled_value) {
      const uint64_t commit_wall_ns =
          scheduler_monotonic_ns() - commit_wall_start;
      const uint64_t commit_cpu_ns =
          scheduler_thread_cpu_ns() - commit_cpu_start;
      scheduler_commit_calls_++;
      scheduler_commit_wall_ns_ += commit_wall_ns;
      scheduler_commit_cpu_ns_ += commit_cpu_ns;
      if (window_scheduler) {
        window_scheduler_commit_calls_++;
        window_scheduler_commit_wall_ns_ += commit_wall_ns;
        window_scheduler_commit_cpu_ns_ += commit_cpu_ns;
      }
    }
    return commit;
  }
  struct icnt_injection_descriptor {
    unsigned source;
    unsigned destination;
    void *data;
    unsigned packet_size;
    uint64_t origin_cycle;
    uint64_t source_sequence;
    unsigned request_uid;
    unsigned access_type;
    bool texture;
    void *commit_context;
    icnt_descriptor_commit_callback commit_callback;
  };

  struct rt_lsu_pending_proposal {
    unsigned owner_hw_sid;
    uint64_t pending_waiters;
  };

  struct alignas(64) task_instruction_proposal {
    task_instruction_proposal()
        : delta(0), proposals(0), last_sid(0),
          instruction_last_update_proposals(0),
          instruction_last_update_sid(0), non_instruction_delta(0),
          non_instruction_proposals(0), non_instruction_last_sid(0),
          rt_lsu_pending_proposals(0),
          icnt_snapshot_valid(false), icnt_source(0), icnt_free_units(0),
          icnt_unit_bytes(0), icnt_capacity_queries(0),
          icnt_capacity_full(0), functional_observation_valid(false),
          functional_observation_context(NULL),
          functional_observation_kernel_count(0),
          functional_observation_commit_callback(NULL),
          functional_instruction_count(0),
          functional_classification_enabled(false) {
      memset(instruction_classification_counts, 0,
             sizeof(instruction_classification_counts));
      memset(instruction_opcode_counts, 0,
             sizeof(instruction_opcode_counts));
      memset(instruction_shader_class_counts, 0,
             sizeof(instruction_shader_class_counts));
    }

    uint64_t delta;
    uint64_t proposals;
    unsigned last_sid;
    uint64_t instruction_last_update_proposals;
    unsigned instruction_last_update_sid;
    uint64_t non_instruction_delta;
    uint64_t non_instruction_proposals;
    unsigned non_instruction_last_sid;
    uint64_t rt_lsu_pending_proposals;
    std::vector<rt_lsu_pending_proposal> rt_lsu_pending_by_owner;
    std::vector<instruction_completion_proposal> instruction_completions;
    bool icnt_snapshot_valid;
    unsigned icnt_source;
    unsigned icnt_free_units;
    unsigned icnt_unit_bytes;
    uint64_t icnt_capacity_queries;
    uint64_t icnt_capacity_full;
    std::vector<icnt_injection_descriptor> icnt_descriptors;
    bool functional_observation_valid;
    void *functional_observation_context;
    int functional_observation_kernel_count;
    functional_instruction_observation_commit_callback
        functional_observation_commit_callback;
    uint64_t functional_instruction_count;
    bool functional_classification_enabled;
    uint64_t instruction_classification_counts
        [kInstructionClassificationBins];
    uint64_t instruction_opcode_counts[kInstructionOpcodeBins];
    uint64_t instruction_shader_class_counts
        [kInstructionShaderCount]
        [kInstructionShaderClassificationBins];
  };

  static uint64_t icnt_units(unsigned packet_size, unsigned unit_bytes) {
    if (unit_bytes == 0) return 1;
    return packet_size / unit_bytes +
           (packet_size % unit_bytes != 0 ? 1 : 0);
  }

  task_instruction_proposal *current_proposal() {
    if (!g_task_active || g_task_rank >= task_instruction_proposals_.size()) {
      std::lock_guard<std::mutex> lock(mutex_);
      instruction_context_errors_++;
      return NULL;
    }
    return &task_instruction_proposals_[g_task_rank];
  }

  void worker_loop(unsigned worker) {
    uint64_t observed_generation = 0;
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex_);
      start_cv_.wait(lock, [this, observed_generation] {
        return stopping_ || generation_ != observed_generation;
      });
      if (stopping_) return;
      observed_generation = generation_;
      const unsigned count = task_count_;
      const bool ordered = dispatch_ordered_;
      const bool count_logical_tasks = dispatch_count_logical_tasks_;
      const bool parallel = dispatch_parallel_;
      const std::function<void(unsigned)> task = task_;
      lock.unlock();

      const uint64_t worker_wall_start =
          g_scheduler_profile_enabled_value ? scheduler_monotonic_ns() : 0;
      const uint64_t worker_cpu_start =
          g_scheduler_profile_enabled_value ? scheduler_thread_cpu_ns() : 0;

      for (unsigned rank = worker; rank < count;
           rank += worker_count_) {
        if (ordered) {
          lock.lock();
          turn_cv_.wait(
              lock, [this, rank] { return stopping_ || next_rank_ == rank; });
          if (stopping_) return;
          lock.unlock();
        }

        g_task_active = true;
        g_task_parallel = parallel;
        g_task_rank = rank;
        if (parallel) {
          const unsigned active = active_parallel_bodies_.fetch_add(
                                      1, std::memory_order_relaxed) +
                                  1;
          unsigned observed =
              tick_parallel_max_active_.load(std::memory_order_relaxed);
          while (active > observed &&
                 !tick_parallel_max_active_.compare_exchange_weak(
                     observed, active, std::memory_order_relaxed,
                     std::memory_order_relaxed)) {
          }
        }
        try {
          task(rank);
        } catch (...) {
          lock.lock();
          if (!failure_) failure_ = std::current_exception();
          lock.unlock();
        }
        if (parallel) {
          active_parallel_bodies_.fetch_sub(1, std::memory_order_relaxed);
          parallel_task_bodies_.fetch_add(1, std::memory_order_relaxed);
          if (g_full_core_overlap_enabled_value &&
              !g_owner_local_execution_enabled_value) {
            wait_for_stable_owner_turn(rank);
            stable_owner_next_rank_.fetch_add(1, std::memory_order_release);
          }
        }
        g_task_parallel = false;
        g_task_active = false;

        lock.lock();
        if (count_logical_tasks) worker_tasks_[worker]++;
        if (ordered) next_rank_++;
        lock.unlock();
        if (ordered) turn_cv_.notify_all();
      }

      if (g_scheduler_profile_enabled_value) {
        const uint64_t worker_wall_end = scheduler_monotonic_ns();
        const uint64_t worker_cpu_end = scheduler_thread_cpu_ns();
        worker_generation_wall_ns_[worker] =
            worker_wall_end - worker_wall_start;
        worker_generation_cpu_ns_[worker] =
            worker_cpu_end - worker_cpu_start;
        worker_generation_end_wall_ns_[worker] = worker_wall_end;
      }

      lock.lock();
      finished_workers_++;
      const bool last = finished_workers_ == worker_count_;
      lock.unlock();
      if (last) done_cv_.notify_one();
    }
  }

  void wait_for_stable_owner_turn(unsigned rank) {
    if (stable_owner_next_rank_.load(std::memory_order_acquire) == rank)
      return;
    const uint64_t wall_start =
        g_scheduler_profile_enabled_value ? scheduler_monotonic_ns() : 0;
    const uint64_t cpu_start =
        g_scheduler_profile_enabled_value ? scheduler_thread_cpu_ns() : 0;
    while (stable_owner_next_rank_.load(std::memory_order_acquire) != rank)
      std::this_thread::yield();
    if (g_scheduler_profile_enabled_value) {
      stable_owner_wait_calls_.fetch_add(1, std::memory_order_relaxed);
      stable_owner_wait_wall_ns_.fetch_add(
          scheduler_monotonic_ns() - wall_start, std::memory_order_relaxed);
      stable_owner_wait_cpu_ns_.fetch_add(
          scheduler_thread_cpu_ns() - cpu_start, std::memory_order_relaxed);
    }
  }

  std::mutex mutex_;
  std::condition_variable start_cv_;
  std::condition_variable turn_cv_;
  std::condition_variable done_cv_;
  const unsigned worker_count_;
  bool stopping_;
  uint64_t generation_;
  unsigned task_count_;
  unsigned next_rank_;
  unsigned finished_workers_;
  bool dispatch_ordered_;
  bool dispatch_count_logical_tasks_;
  bool dispatch_parallel_;
  std::function<void(unsigned)> task_;
  std::exception_ptr failure_;
  std::vector<std::thread> threads_;
  uint64_t ticks_;
  uint64_t tasks_;
  std::vector<uint64_t> worker_tasks_;
  std::vector<task_instruction_proposal> task_instruction_proposals_;
  uint64_t instruction_proposals_;
  uint64_t instruction_delta_;
  uint64_t instruction_commit_ticks_;
  uint64_t instruction_last_update_proposals_;
  uint64_t instruction_last_update_commit_ticks_;
  uint64_t non_instruction_proposals_;
  uint64_t non_instruction_delta_;
  uint64_t non_instruction_commit_ticks_;
  uint64_t instruction_context_errors_;
  uint64_t icnt_capacity_queries_;
  uint64_t icnt_capacity_full_;
  uint64_t icnt_descriptor_proposals_;
  uint64_t icnt_descriptor_commits_;
  uint64_t icnt_descriptor_commit_ticks_;
  uint64_t icnt_descriptor_errors_;
  std::vector<uint64_t> rt_lsu_pending_waiters_by_owner_;
  uint64_t rt_lsu_pending_proposals_;
  uint64_t rt_lsu_pending_commit_ticks_;
  uint64_t rt_lsu_pending_errors_;
  std::atomic<uint64_t> parallel_task_bodies_;
  std::atomic<unsigned> active_parallel_bodies_;
  std::atomic<unsigned> tick_parallel_max_active_;
  uint64_t parallel_overlap_ticks_;
  unsigned parallel_max_active_;
  uint64_t instruction_completion_proposals_;
  std::atomic<uint64_t> owner_local_functional_executions_;
  std::atomic<unsigned> stable_next_rank_;
  std::atomic<unsigned> stable_owner_next_rank_;
  uint64_t scheduler_dispatch_calls_;
  uint64_t scheduler_dispatch_wall_ns_;
  uint64_t scheduler_dispatch_cpu_ns_;
  uint64_t scheduler_coordinator_wait_calls_;
  uint64_t scheduler_coordinator_wait_wall_ns_;
  uint64_t scheduler_coordinator_wait_cpu_ns_;
  uint64_t scheduler_commit_calls_;
  uint64_t scheduler_commit_wall_ns_;
  uint64_t scheduler_commit_cpu_ns_;
  uint64_t scheduler_worker_generations_;
  uint64_t scheduler_worker_active_wall_ns_;
  uint64_t scheduler_worker_active_cpu_ns_;
  uint64_t scheduler_worker_critical_wall_ns_;
  uint64_t scheduler_worker_completion_wall_ns_;
  uint64_t scheduler_worker_launch_imbalance_wall_ns_;
  uint64_t scheduler_coordinator_post_completion_wall_ns_;
  uint64_t window_scheduler_dispatch_calls_;
  uint64_t window_scheduler_dispatch_wall_ns_;
  uint64_t window_scheduler_dispatch_cpu_ns_;
  uint64_t window_scheduler_coordinator_wait_calls_;
  uint64_t window_scheduler_coordinator_wait_wall_ns_;
  uint64_t window_scheduler_coordinator_wait_cpu_ns_;
  uint64_t window_scheduler_commit_calls_;
  uint64_t window_scheduler_commit_wall_ns_;
  uint64_t window_scheduler_commit_cpu_ns_;
  uint64_t window_scheduler_worker_generations_;
  uint64_t window_scheduler_worker_active_wall_ns_;
  uint64_t window_scheduler_worker_active_cpu_ns_;
  uint64_t window_scheduler_worker_critical_wall_ns_;
  uint64_t window_scheduler_worker_completion_wall_ns_;
  uint64_t window_scheduler_worker_launch_imbalance_wall_ns_;
  uint64_t window_scheduler_coordinator_post_completion_wall_ns_;
  std::vector<uint64_t> worker_generation_wall_ns_;
  std::vector<uint64_t> worker_generation_cpu_ns_;
  std::vector<uint64_t> worker_generation_end_wall_ns_;
  std::vector<uint64_t> worker_active_wall_ns_;
  std::vector<uint64_t> worker_active_cpu_ns_;
  std::atomic<uint64_t> stable_owner_wait_calls_;
  std::atomic<uint64_t> stable_owner_wait_wall_ns_;
  std::atomic<uint64_t> stable_owner_wait_cpu_ns_;
  owner_queue_profile_scope owner_queue_profile_all_;
  owner_queue_profile_scope owner_queue_profile_all_cpu_;
  owner_queue_profile_scope owner_queue_profile_window_;
  owner_queue_profile_scope owner_queue_profile_window_cpu_;
  std::vector<uint64_t> owner_queue_owner_wall_ns_;
  std::vector<uint64_t> owner_queue_owner_cpu_ns_;
  std::vector<uint64_t> owner_queue_window_owner_wall_ns_;
  std::vector<uint64_t> owner_queue_window_owner_cpu_ns_;
};

ordered_worker_pool *g_pool = NULL;

void destroy_pool() {
  delete g_pool;
  g_pool = NULL;
}

ordered_worker_pool &pool() {
  if (g_pool == NULL) {
    g_pool = new ordered_worker_pool(g_worker_count);
    if (atexit(destroy_pool) != 0) abort();
  }
  return *g_pool;
}

}  // namespace

const bool g_enabled = g_enabled_value;

unsigned worker_count() { return g_worker_count; }

void reset() {
  if (!enabled() || g_pool == NULL) return;
  g_pool->reset();
}

ordered_tick_commit run_ordered(
    unsigned task_count, const std::function<void(unsigned)> &task) {
  if (!enabled()) {
    for (unsigned rank = 0; rank < task_count; ++rank) task(rank);
    return ordered_tick_commit();
  }
  return pool().run(task_count, task);
}

ordered_tick_commit run_ordered_parallel_ordered(
    unsigned task_count,
    const std::function<void(unsigned)> &ordered_prefix,
    const std::function<void(unsigned)> &parallel_body,
    const std::function<void(unsigned)> &ordered_suffix) {
  if (!enabled()) {
    for (unsigned rank = 0; rank < task_count; ++rank) ordered_prefix(rank);
    for (unsigned rank = 0; rank < task_count; ++rank) parallel_body(rank);
    for (unsigned rank = 0; rank < task_count; ++rank) ordered_suffix(rank);
    return ordered_tick_commit();
  }
  return pool().run_phased(task_count, ordered_prefix, parallel_body,
                           ordered_suffix);
}

ordered_tick_commit run_coordinator_parallel_coordinator(
    unsigned task_count,
    const std::function<void(unsigned)> &ordered_prefix,
    const std::function<void(unsigned)> &parallel_body,
    const std::function<void(unsigned)> &ordered_suffix) {
  if (!enabled()) {
    for (unsigned rank = 0; rank < task_count; ++rank) ordered_prefix(rank);
    for (unsigned rank = 0; rank < task_count; ++rank) parallel_body(rank);
    for (unsigned rank = 0; rank < task_count; ++rank) ordered_suffix(rank);
    return ordered_tick_commit();
  }
  return pool().run_coordinator_phased(task_count, ordered_prefix,
                                       parallel_body, ordered_suffix);
}

ordered_tick_commit run_parallel(
    unsigned task_count, const std::function<void(unsigned)> &parallel_body) {
  if (!enabled()) {
    for (unsigned rank = 0; rank < task_count; ++rank) parallel_body(rank);
    return ordered_tick_commit();
  }
  return pool().run_parallel(task_count, parallel_body);
}

bool propose_global_instruction_delta(unsigned sid, unsigned active_count) {
  if (!enabled() || g_pool == NULL) return false;
  return g_pool->propose_global_instruction_delta(sid, active_count);
}

bool propose_global_instruction_last_update(unsigned sid) {
  if (!enabled() || g_pool == NULL) return false;
  return g_pool->propose_global_instruction_last_update(sid);
}

bool propose_non_instruction_progress(unsigned sid) {
  if (!enabled() || g_pool == NULL) return false;
  return g_pool->propose_non_instruction_progress(sid);
}

bool icnt_descriptors_enabled() {
  return g_icnt_descriptors_enabled_value;
}

bool rt_lsu_pending_proposals_enabled() {
  return g_rt_lsu_pending_proposals_enabled_value;
}

bool frontend_overlap_enabled() {
  return g_frontend_overlap_enabled_value;
}

bool full_frontend_overlap_enabled() {
  return g_full_frontend_overlap_enabled_value;
}

bool writeback_overlap_enabled() {
  return g_writeback_overlap_enabled_value;
}

bool execution_overlap_enabled() {
  return g_execution_overlap_enabled_value;
}

bool full_core_overlap_enabled() {
  return g_full_core_overlap_enabled_value;
}

bool owner_local_execution_enabled() {
  return g_owner_local_execution_enabled_value;
}

bool owner_queue_static_candidate_enabled() {
  return g_owner_queue_static_candidate_enabled_value;
}

bool parallel_task_active() {
  return g_task_active && g_task_parallel;
}

bool current_parallel_owner(unsigned *owner) {
  if (!owner_local_execution_enabled() || !parallel_task_active() ||
      owner == NULL)
    return false;
  *owner = g_task_rank;
  return true;
}

void note_owner_local_functional_execution() {
  if (!owner_local_execution_enabled() || g_pool == NULL) return;
  g_pool->note_owner_local_functional_execution();
}

bool propose_functional_instruction_observation(
    void *context, int kernel_count, bool classification_enabled,
    unsigned instruction_classification, unsigned space_classification,
    unsigned opcode, unsigned shader,
    functional_instruction_observation_commit_callback commit_callback) {
  if (!owner_local_execution_enabled() || g_pool == NULL) return false;
  return g_pool->propose_functional_instruction_observation(
      context, kernel_count, classification_enabled,
      instruction_classification, space_classification, opcode, shader,
      commit_callback);
}

void run_in_stable_rank_section(const std::function<void()> &task) {
  if (!enabled() || g_pool == NULL) {
    task();
    return;
  }
  g_pool->run_in_stable_rank_section(task);
}

void run_in_stable_owner_section(const std::function<void()> &task) {
  if (!enabled() || g_pool == NULL) {
    task();
    return;
  }
  g_pool->run_in_stable_owner_section(task);
}

bool propose_instruction_completion(
    void *context, uint64_t pc, uint64_t weighted_latency,
    unsigned instruction_type, uint64_t latency,
    instruction_completion_commit_callback commit_callback) {
  if (!writeback_overlap_enabled() || g_pool == NULL) return false;
  return g_pool->propose_instruction_completion(
      context, pc, weighted_latency, instruction_type, latency,
      commit_callback);
}

bool update_rt_lsu_pending_waiters(unsigned owner_hw_sid,
                                   uint64_t pending_waiters,
                                   uint64_t *coordinator_total) {
  if (!rt_lsu_pending_proposals_enabled() || g_pool == NULL) return false;
  return g_pool->update_rt_lsu_pending_waiters(
      owner_hw_sid, pending_waiters, coordinator_total);
}

bool query_icnt_injection_buffer_full(unsigned source, unsigned packet_size,
                                      bool *full) {
  if (!icnt_descriptors_enabled() || g_pool == NULL) return false;
  return g_pool->query_icnt_injection_buffer_full(source, packet_size, full);
}

bool propose_icnt_injection(
    unsigned source, unsigned destination, void *data,
    unsigned packet_size, uint64_t origin_cycle, unsigned request_uid,
    unsigned access_type, bool texture, void *commit_context,
    icnt_descriptor_commit_callback commit_callback) {
  if (!icnt_descriptors_enabled() || g_pool == NULL) return false;
  return g_pool->propose_icnt_injection(source, destination, data,
                                        packet_size, origin_cycle, request_uid,
                                        access_type, texture, commit_context,
                                        commit_callback);
}

void report(FILE *output) {
  if (!enabled() || g_pool == NULL) return;
  g_pool->report(output);
}

}  // namespace host_multi_sm_workers
