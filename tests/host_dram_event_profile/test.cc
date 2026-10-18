#include "../../src/gpgpu-sim/host_dram_event_profile.h"
#include "../../src/gpgpu-sim/delayqueue.h"
#include <string.h>

using namespace host_dram_event_profile;
int main(int argc, char **argv) {
  counters value;
  if (argc == 2 && strcmp(argv[1], "bad-beat") == 0) {
    value.pop_beat();
    return 1;
  }
  // The actual production delay queue remains nonempty with only NULL nodes.
  fifo_pipeline<int> delayed("padding", 7, 8);
  for (unsigned i = 0; i < 16; ++i) {
    assert(!delayed.empty() && delayed.top() == NULL);
    assert(delayed.pop() == NULL);
    value.begin(0, !delayed.empty()); value.end(false, false);
  }
  counters s = value.snapshot();
  assert(s.ticks == 16 && s.padding_only_ticks == 16 && s.valid_beats == 0);
  assert(s.classes[quiet_tick].streaks.runs == 1);
  assert(s.classes[quiet_tick].streaks.ticks == 16);
  assert(s.classes[quiet_tick].streaks.bins[4] == 1);
  assert(value.snapshot().classes[quiet_tick].streaks.runs == 1);
  assert(s.classes[quiet_tick].samples == 1);

  value.begin(0, true); value.enter_request(); value.push_beat(false);
  value.mark(timer_expire, 2); value.end(false, true);
  value.begin(0, false); value.end(false, false);  // genuine live wait
  value.begin(0, false); value.pop_beat(); value.complete_request();
  value.end(false, true);
  value.begin(0, true); value.end(false, true);  // timer-only interval
  value.begin(0, true); value.mark(timer_expire); value.end(false, false);
  value.begin(0, true); value.end(false, false);
  s = value.snapshot();
  assert(s.live_requests == 0 && s.valid_beats == 0);
  assert(s.events[request_enter] == 1 && s.events[request_complete] == 1);
  assert(s.events[column_read] == 1 && s.events[beat_return] == 1);
  assert(s.events[timer_expire] == 3);
  assert(s.classes[event_tick].ticks == 3);
  assert(s.classes[live_wait_tick].ticks == 1);
  assert(s.classes[timer_only_tick].ticks == 1);
  assert(s.classes[quiet_tick].streaks.runs == 2);
  assert(s.classes[quiet_tick].streaks.ticks == 17);
  // Outside-tick observations are carried to the next observed tick.
  value.enter_request(); value.begin(0, true); value.end(false, false);
  assert(value.snapshot().classes[event_tick].ticks == 4);
  value.begin(0, true); value.complete_request(); value.end(false, false);
  // Deterministic alternating classes and report copies must preserve closure.
  for (unsigned i = 0; i < 10000; ++i) {
    value.begin(3, true);
    if (i % 3 == 0) value.mark(bank_assign);
    value.end(i % 3 == 1, i % 3 == 2);
  }
  s = value.snapshot();
  uint64_t total = 0;
  for (unsigned k = 0; k < class_count; ++k) {
    total += s.classes[k].ticks;
    assert(s.classes[k].ticks == s.classes[k].streaks.ticks);
    uint64_t runs = 0;
    for (unsigned b = 0; b < 64; ++b) runs += s.classes[k].streaks.bins[b];
    assert(runs == s.classes[k].streaks.runs);
  }
  assert(total == s.ticks);
}
