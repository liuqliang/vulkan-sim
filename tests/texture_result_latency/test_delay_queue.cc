#include "gpgpu-sim/texture_result_delay.h"
#include "gpgpu-sim/texture_unified_l1tex_candidate.h"

#include <cassert>
#include <cstdio>

int main() {
  assert(texture_unified_l1tex_candidate::kL1HitCompletionDelay == 48);
  assert(texture_unified_l1tex_candidate::kL1MissCompletionDelay == 38);

  texture_result_delay_queue<int> disabled(0);
  assert(!disabled.enabled());
  assert(disabled.empty());

  texture_result_delay_queue<int> delay(38);
  assert(delay.enabled());
  assert(delay.latency() == 38);
  assert(delay.capacity() == 38);

  texture_result_delay_queue<int> multi_entry_per_cycle(48, 192);
  assert(multi_entry_per_cycle.latency() == 48);
  assert(multi_entry_per_cycle.capacity() == 192);
  for (unsigned value = 0; value < 4; ++value)
    multi_entry_per_cycle.push(static_cast<int>(value), 0);
  assert(!multi_entry_per_cycle.ready(47));
  for (unsigned value = 0; value < 4; ++value)
    assert(multi_entry_per_cycle.pop(48) == static_cast<int>(value));

  for (unsigned cycle = 0; cycle < 38; ++cycle) {
    assert(!delay.ready(cycle));
    delay.push(static_cast<int>(cycle), cycle);
  }
  assert(delay.full());
  assert(!delay.ready(37));

  for (unsigned cycle = 38; cycle < 76; ++cycle) {
    assert(delay.ready(cycle));
    assert(delay.pop(cycle) == static_cast<int>(cycle - 38));
    assert(!delay.full());
    delay.push(static_cast<int>(cycle), cycle);
    assert(delay.full());
  }

  // Backpressure retains ready entries and prevents unbounded growth.
  assert(delay.ready(76));
  assert(delay.size() == 38);
  for (unsigned cycle = 76; cycle < 114; ++cycle)
    assert(delay.pop(cycle) == static_cast<int>(cycle - 38));
  assert(delay.empty());

  std::puts("texture result delay queue PASS");
  return 0;
}
