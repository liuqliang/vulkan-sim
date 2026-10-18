#include "rtcore_replay_work_frames.h"
#include <cassert>
#include <cstdio>

static volatile unsigned observed;
template<bool Outline>
__attribute__((noinline)) unsigned service(bool ready, unsigned &commits) {
  const auto apply = [&]() __attribute__((always_inline)) {
    volatile unsigned char staged[786432];
    staged[0] = 17;
    staged[sizeof(staged) - 1] = 29;
    observed = staged[0] + staged[sizeof(staged) - 1];
    ++commits;
    return unsigned(observed);
  };
  if (!ready) return 0;
  return rtcore::replay_work_frames::invoke<Outline>::run(apply);
}

int main() {
  unsigned commits = 0;
  for (unsigned i = 0; i < 1000; ++i) {
    assert(service<false>(false, commits) == 0);
    assert(service<true>(false, commits) == 0);
  }
  assert(commits == 0);
  assert(service<false>(true, commits) == 46);
  assert(service<true>(true, commits) == 46);
  assert(commits == 2);
  // The synchronous outlined call must preserve reference return and unwinding.
  const auto reference = [&]() -> unsigned & { return commits; };
  rtcore::replay_work_frames::invoke<true>::run(reference) = 5;
  assert(commits == 5);
  struct guard { unsigned &n; ~guard() { ++n; } };
  const auto failed = [&]() { guard g{commits}; throw 7; };
  try { rtcore::replay_work_frames::invoke<true>::run(failed); assert(false); }
  catch (int e) { assert(e == 7 && commits == 6); }
  std::puts("PASS work frame: empty, side effects, borrowed reference, unwind");
}
