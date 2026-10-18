#ifndef HOST_WORK_NOTIFICATION_H
#define HOST_WORK_NOTIFICATION_H

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>

// One host simulation waiter. Queue state and stopped_ share the caller's
// queue mutex; checking the predicate and sleeping are therefore atomic with
// respect to enqueue/notify and exit. This carries no simulated GPU event.
class host_work_notification {
 public:
  host_work_notification() : stopped_(false) {
    check(pthread_cond_init(&condition_, NULL));
  }
  ~host_work_notification() { check(pthread_cond_destroy(&condition_)); }
  host_work_notification(const host_work_notification &) = delete;
  host_work_notification &operator=(const host_work_notification &) = delete;

  template <typename Ready>
  bool wait(pthread_mutex_t *queue_mutex, Ready ready) {
    check(pthread_mutex_lock(queue_mutex));
    while (!stopped_ && !ready())
      check(pthread_cond_wait(&condition_, queue_mutex));
    const bool run = !stopped_;
    check(pthread_mutex_unlock(queue_mutex));
    return run;
  }

  // Called after queue publication, while the queue mutex remains held.
  void notify_locked() { check(pthread_cond_signal(&condition_)); }

  void stop(pthread_mutex_t *queue_mutex) {
    check(pthread_mutex_lock(queue_mutex));
    stopped_ = true;
    check(pthread_cond_broadcast(&condition_));
    check(pthread_mutex_unlock(queue_mutex));
  }

  // No prior waiter may remain when a simulation thread is restarted.
  void reset(pthread_mutex_t *queue_mutex) {
    check(pthread_mutex_lock(queue_mutex));
    stopped_ = false;
    check(pthread_mutex_unlock(queue_mutex));
  }

 private:
  static void check(int error) {
    if (error) { errno = error; std::perror("host work notification"); std::abort(); }
  }
  pthread_cond_t condition_;
  bool stopped_;
};

#endif
