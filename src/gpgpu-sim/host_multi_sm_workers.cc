#include "host_multi_sm_workers.h"

#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "icnt_wrapper.h"

namespace host_multi_sm_workers {
namespace {

thread_local bool g_task_active = false;
thread_local unsigned g_task_rank = 0;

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
const unsigned g_worker_count =
    g_enabled_value ? read_worker_count_once() : 2;

class ordered_worker_pool {
 public:
  explicit ordered_worker_pool(unsigned count)
      : worker_count_(count), stopping_(false), generation_(0), task_count_(0),
        next_rank_(0), finished_workers_(0), ticks_(0), tasks_(0),
        worker_tasks_(count, 0), instruction_proposals_(0),
        instruction_delta_(0), instruction_commit_ticks_(0),
        instruction_last_update_proposals_(0),
        instruction_last_update_commit_ticks_(0),
        non_instruction_proposals_(0), non_instruction_delta_(0),
        non_instruction_commit_ticks_(0), instruction_context_errors_(0),
        icnt_capacity_queries_(0), icnt_capacity_full_(0),
        icnt_descriptor_proposals_(0), icnt_descriptor_commits_(0),
        icnt_descriptor_commit_ticks_(0), icnt_descriptor_errors_(0) {
    assert(count >= 1);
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
  }

  ordered_tick_commit run(
      unsigned task_count, const std::function<void(unsigned)> &task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      assert(finished_workers_ == 0);
      assert(!task_);
      task_count_ = task_count;
      task_ = task;
      next_rank_ = 0;
      failure_ = std::exception_ptr();
      ticks_++;
      tasks_ += task_count;
      task_instruction_proposals_.assign(task_count,
                                         task_instruction_proposal());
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
      generation_++;
    }
    start_cv_.notify_all();

    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock,
                  [this] { return finished_workers_ == worker_count_; });
    finished_workers_ = 0;
    task_ = std::function<void(unsigned)>();
    const std::exception_ptr failure = failure_;
    ordered_tick_commit commit;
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
    lock.unlock();
    if (failure) std::rethrow_exception(failure);
    uint64_t committed_descriptors = 0;
    if (g_icnt_descriptors_enabled_value) {
      // The caller is the coordinator's CORE loop.  Preserve source-rank and
      // source-local order here, before the next clock-domain step can advance
      // the network.
      for (unsigned rank = 0; rank < task_instruction_proposals_.size();
           ++rank) {
        const task_instruction_proposal &proposal =
            task_instruction_proposals_[rank];
        for (size_t index = 0; index < proposal.icnt_descriptors.size();
             ++index) {
          const icnt_injection_descriptor &descriptor =
              proposal.icnt_descriptors[index];
          ::icnt_push(descriptor.source, descriptor.destination,
                      descriptor.data, descriptor.packet_size);
          committed_descriptors++;
        }
      }
      icnt_descriptor_commits_ += committed_descriptors;
      if (committed_descriptors != 0) icnt_descriptor_commit_ticks_++;
    }
    return commit;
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

  bool propose_icnt_injection(unsigned source, unsigned destination,
                              void *data, unsigned packet_size) {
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
    proposal->icnt_descriptors.push_back(descriptor);
    proposal->icnt_free_units -= units;
    return true;
  }

  void report(FILE *output) {
    if (output == NULL) return;
    std::lock_guard<std::mutex> lock(mutex_);
    fprintf(output,
            "VULKAN_SIM_HOST_MULTI_SM_WORKERS schema=1 mode=ordered_turn "
            "workers=%u ticks=%llu tasks=%llu parallel_task_bodies=0 "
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
            "icnt_descriptor_errors=%llu worker_tasks=",
            worker_count_, static_cast<unsigned long long>(ticks_),
            static_cast<unsigned long long>(tasks_),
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
            static_cast<unsigned long long>(icnt_descriptor_errors_));
    for (size_t i = 0; i < worker_tasks_.size(); ++i) {
      fprintf(output, "%s%llu", i == 0 ? "" : ",",
              static_cast<unsigned long long>(worker_tasks_[i]));
    }
    fprintf(output, "\n");
  }

 private:
  struct icnt_injection_descriptor {
    unsigned source;
    unsigned destination;
    void *data;
    unsigned packet_size;
  };

  struct alignas(64) task_instruction_proposal {
    task_instruction_proposal()
        : delta(0), proposals(0), last_sid(0),
          instruction_last_update_proposals(0),
          instruction_last_update_sid(0), non_instruction_delta(0),
          non_instruction_proposals(0), non_instruction_last_sid(0),
          icnt_snapshot_valid(false), icnt_source(0), icnt_free_units(0),
          icnt_unit_bytes(0), icnt_capacity_queries(0),
          icnt_capacity_full(0) {}

    uint64_t delta;
    uint64_t proposals;
    unsigned last_sid;
    uint64_t instruction_last_update_proposals;
    unsigned instruction_last_update_sid;
    uint64_t non_instruction_delta;
    uint64_t non_instruction_proposals;
    unsigned non_instruction_last_sid;
    bool icnt_snapshot_valid;
    unsigned icnt_source;
    unsigned icnt_free_units;
    unsigned icnt_unit_bytes;
    uint64_t icnt_capacity_queries;
    uint64_t icnt_capacity_full;
    std::vector<icnt_injection_descriptor> icnt_descriptors;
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
      lock.unlock();

      for (unsigned rank = worker; rank < count;
           rank += worker_count_) {
        lock.lock();
        turn_cv_.wait(lock,
                      [this, rank] { return stopping_ || next_rank_ == rank; });
        if (stopping_) return;
        lock.unlock();

        g_task_active = true;
        g_task_rank = rank;
        try {
          task_(rank);
        } catch (...) {
          lock.lock();
          if (!failure_) failure_ = std::current_exception();
          lock.unlock();
        }
        g_task_active = false;

        lock.lock();
        worker_tasks_[worker]++;
        next_rank_++;
        lock.unlock();
        turn_cv_.notify_all();
      }

      lock.lock();
      finished_workers_++;
      const bool last = finished_workers_ == worker_count_;
      lock.unlock();
      if (last) done_cv_.notify_one();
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

bool query_icnt_injection_buffer_full(unsigned source, unsigned packet_size,
                                      bool *full) {
  if (!icnt_descriptors_enabled() || g_pool == NULL) return false;
  return g_pool->query_icnt_injection_buffer_full(source, packet_size, full);
}

bool propose_icnt_injection(unsigned source, unsigned destination, void *data,
                            unsigned packet_size) {
  if (!icnt_descriptors_enabled() || g_pool == NULL) return false;
  return g_pool->propose_icnt_injection(source, destination, data,
                                        packet_size);
}

void report(FILE *output) {
  if (!enabled() || g_pool == NULL) return;
  g_pool->report(output);
}

}  // namespace host_multi_sm_workers
