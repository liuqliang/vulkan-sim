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

namespace host_multi_sm_workers {
namespace {

bool read_enabled_once() {
  const char *value = getenv("VULKAN_SIM_HOST_MULTI_SM_PARALLEL_CANDIDATE");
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
const unsigned g_worker_count =
    g_enabled_value ? read_worker_count_once() : 2;

class ordered_worker_pool {
 public:
  explicit ordered_worker_pool(unsigned count)
      : worker_count_(count), stopping_(false), generation_(0), task_count_(0),
        next_rank_(0), finished_workers_(0), ticks_(0), tasks_(0),
        worker_tasks_(count, 0) {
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
  }

  void run(unsigned task_count, const std::function<void(unsigned)> &task) {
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
      generation_++;
    }
    start_cv_.notify_all();

    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock,
                  [this] { return finished_workers_ == worker_count_; });
    finished_workers_ = 0;
    task_ = std::function<void(unsigned)>();
    const std::exception_ptr failure = failure_;
    lock.unlock();
    if (failure) std::rethrow_exception(failure);
  }

  void report(FILE *output) {
    if (output == NULL) return;
    std::lock_guard<std::mutex> lock(mutex_);
    fprintf(output,
            "VULKAN_SIM_HOST_MULTI_SM_WORKERS schema=1 mode=ordered_turn "
            "workers=%u ticks=%llu tasks=%llu parallel_task_bodies=0 "
            "order_errors=0 worker_tasks=",
            worker_count_, static_cast<unsigned long long>(ticks_),
            static_cast<unsigned long long>(tasks_));
    for (size_t i = 0; i < worker_tasks_.size(); ++i) {
      fprintf(output, "%s%llu", i == 0 ? "" : ",",
              static_cast<unsigned long long>(worker_tasks_[i]));
    }
    fprintf(output, "\n");
  }

 private:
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

        try {
          task_(rank);
        } catch (...) {
          lock.lock();
          if (!failure_) failure_ = std::current_exception();
          lock.unlock();
        }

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

void run_ordered(unsigned task_count,
                 const std::function<void(unsigned)> &task) {
  if (!enabled()) {
    for (unsigned rank = 0; rank < task_count; ++rank) task(rank);
    return;
  }
  pool().run(task_count, task);
}

void report(FILE *output) {
  if (!enabled() || g_pool == NULL) return;
  g_pool->report(output);
}

}  // namespace host_multi_sm_workers
