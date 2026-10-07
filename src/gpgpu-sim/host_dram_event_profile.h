#ifndef HOST_DRAM_EVENT_PROFILE_H
#define HOST_DRAM_EVENT_PROFILE_H

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

// Observation only: these counters must never supply model time or credits.
namespace host_dram_event_profile {
bool enabled();
void initialize_output();
FILE *open_output(FILE *fallback);
void close_output(FILE *output, FILE *fallback);

enum event {
  latency_admit, request_enter, scheduler_transfer, bank_assign,
  column_read, column_write, row_activate, row_precharge,
  beat_return, request_complete, response_drain, timer_expire, event_count
};
enum tick_class { event_tick, quiet_tick, timer_only_tick, live_wait_tick, class_count };

struct histogram {
  uint64_t runs = 0, ticks = 0, maximum = 0;
  uint64_t bins[64] = {};
  void add(uint64_t length) {
    assert(length != 0);
    unsigned bin = 0;
    for (uint64_t n = length; n > 1; n >>= 1) ++bin;
    ++runs; ticks += length;
    if (length > maximum) maximum = length;
    ++bins[bin];
  }
};

struct category {
  uint64_t ticks = 0, samples = 0, cpu_ns = 0;
  histogram streaks;
};

struct counters {
  uint64_t ticks = 0, events[event_count] = {};
  uint64_t live_requests = 0, valid_beats = 0;
  uint64_t padding_only_ticks = 0;
  category classes[class_count];
  unsigned flags = 0, pending_flags = 0;
  unsigned current_class = class_count;
  uint64_t current_run = 0;
  bool open = false, sampled = false;
  uint64_t start_ns = 0;

  static uint64_t cpu_time() {
    timespec time;
    const int result = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
    assert(result == 0);
    return uint64_t(time.tv_sec) * 1000000000ULL + time.tv_nsec;
  }
  void mark(event kind, uint64_t count = 1) {
    assert(kind < event_count && count != 0);
    events[kind] += count;
    (open ? flags : pending_flags) |= 1u << kind;
  }
  void enter_request() { ++live_requests; mark(request_enter); }
  void complete_request() {
    assert(live_requests != 0); --live_requests; mark(request_complete);
  }
  void push_beat(bool write) {
    ++valid_beats; mark(write ? column_write : column_read);
  }
  void pop_beat() {
    assert(valid_beats != 0); --valid_beats; mark(beat_return);
  }
  void begin(unsigned channel, bool fifo_has_nodes) {
    assert(!open);
    open = true; flags = pending_flags; pending_flags = 0;
    if (fifo_has_nodes && valid_beats == 0) ++padding_only_ticks;
    // Offset channels; still a deterministic sample, not an unbiased estimator.
    sampled = ((ticks + uint64_t(channel) * 17) % 256) == 0;
    if (sampled) start_ns = cpu_time();
  }
  void end(bool external_work, bool timers_after_decrement) {
    assert(open);
    const uint64_t elapsed = sampled ? cpu_time() - start_ns : 0;
    unsigned kind = flags != 0 ? event_tick :
        (live_requests != 0 || valid_beats != 0 || external_work) ? live_wait_tick :
        timers_after_decrement ? timer_only_tick : quiet_tick;
    ++ticks; ++classes[kind].ticks;
    if (sampled) { ++classes[kind].samples; classes[kind].cpu_ns += elapsed; }
    if (kind != current_class) {
      if (current_run != 0) classes[current_class].streaks.add(current_run);
      current_class = kind; current_run = 0;
    }
    ++current_run;
    open = false;
  }
  counters snapshot() const {
    assert(!open && pending_flags == 0);
    counters result = *this;
    if (current_run != 0) result.classes[current_class].streaks.add(current_run);
    return result;
  }
};
}  // namespace host_dram_event_profile
#endif
