#include "host_work_notification.h"

#include <cassert>
#include <deque>
#include <semaphore.h>
#include <thread>
#include <vector>
#include <time.h>

static double cpu_seconds() {
  timespec t;
  assert(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main() {
  pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
  host_work_notification notification;
  sem_t evaluated;
  assert(sem_init(&evaluated, 0, 0) == 0);
  double idle_cpu = 0;
  std::thread idle([&] {
    const double start = cpu_seconds();
    assert(!notification.wait(&mutex, [&] { sem_post(&evaluated); return false; }));
    idle_cpu = cpu_seconds() - start;
  });
  sem_wait(&evaluated);
  pthread_mutex_lock(&mutex);
  notification.notify_locked(); // spurious wake cannot produce work
  pthread_mutex_unlock(&mutex);
  sem_wait(&evaluated);
  timespec pause = {0, 150000000};
  nanosleep(&pause, NULL);
  notification.stop(&mutex); // shutdown while empty
  idle.join();
  assert(idle_cpu < .05); // a blocked waiter must not busy-spin for 150ms
  notification.stop(&mutex); // idempotent shutdown

  std::deque<unsigned> queue;
  pthread_cond_t progress = PTHREAD_COND_INITIALIZER;
  const unsigned items = 2000;
  std::vector<unsigned> seen(items, 0);
  unsigned consumed = 0;
  auto publish = [&](unsigned value) {
    pthread_mutex_lock(&mutex);
    queue.push_back(value);
    notification.notify_locked();
    pthread_mutex_unlock(&mutex);
  };
  for (unsigned pass = 0; pass < 3; ++pass) {
    notification.reset(&mutex); // restart only after the old waiter joined
    consumed = 0;
    std::fill(seen.begin(), seen.end(), 0);
    publish(0); // notify before any waiter exists
    std::thread worker([&] {
      while (notification.wait(&mutex, [&] { return !queue.empty(); })) {
        pthread_mutex_lock(&mutex);
        assert(!queue.empty());
        const unsigned value = queue.front();
        queue.pop_front();
        assert(value < items && ++seen[value] == 1);
        ++consumed;
        pthread_cond_signal(&progress);
        pthread_mutex_unlock(&mutex);
      }
    });
    std::vector<std::thread> producers;
    for (unsigned owner = 0; owner < 4; ++owner)
      producers.emplace_back([&, owner] {
        for (unsigned i = 1 + owner; i < items; i += 4) publish(i);
      });
    for (auto &thread : producers) thread.join();
    pthread_mutex_lock(&mutex);
    while (consumed != items) pthread_cond_wait(&progress, &mutex);
    assert(queue.empty());
    for (auto value : seen) assert(value == 1);
    pthread_mutex_unlock(&mutex);
    notification.stop(&mutex);
    worker.join();
  }
  assert(sem_destroy(&evaluated) == 0);
  assert(pthread_cond_destroy(&progress) == 0);
  assert(pthread_mutex_destroy(&mutex) == 0);
  std::printf("HOST_IDLE_WAIT fixture=pass restarts=3 items=6000 idle_cpu=%.6f\n", idle_cpu);
}
