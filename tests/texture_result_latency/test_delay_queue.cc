#include "gpgpu-sim/texture_result_delay.h"

#include <cassert>
#include <cstdio>

int main() {
  texture_result_delay_queue<int> disabled(0);
  assert(!disabled.enabled());
  assert(disabled.empty());

  texture_result_delay_queue<int> delay(38);
  assert(delay.enabled());
  assert(delay.latency() == 38);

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
