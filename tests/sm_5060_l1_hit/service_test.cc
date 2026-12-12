// Build with c++ -std=c++14. Compare the actual reservation state against an
// explicit list of waiting transfers, including same-cycle slot reuse.
#include "../../src/gpgpu-sim/sm_5060_l1_hit.h"
#include <cassert>
#include <deque>
#include <random>

using namespace sm_5060_l1;

static void test_shapes() {
  line_word_groups across, within, narrow, upper_only;
  for (unsigned lane = 0; lane < 32; ++lane) {
    across[lane % 16][lane / 16] |= 3;   // Duplicate each word across halves.
    within[lane / 2][lane / 16] |= 3;    // Duplicate it within one half.
    narrow[lane % 16][0] |= 1;
    if (lane >= 16) upper_only[0][1] |= 3;
  }
  const shape a = service_shape(across, 2), b = service_shape(within, 2);
  assert(a.tag_rounds == 4 && b.tag_rounds == 4);
  assert(a.data_rounds == 32 && b.data_rounds == 16);
  assert(service_shape(narrow, 1).data_rounds == 16);
  assert(service_shape(upper_only, 2).data_rounds == 1);
}

static void test_admission(bool buffered) {
  pipeline actual;
  std::mt19937 rng(5060);
  std::deque<uint64_t> queued;
  uint64_t tag_free = 0, data_free = 0;
  shape request{1, 32};
  for (uint64_t now = 0; now < 100000; ++now) {
    const uint64_t tag_done = now + request.tag_rounds - 1;
    // A tag in progress makes no reservation here until a new instruction
    // can issue. Expire slots only against an accepted instruction's end.
    unsigned waiting = 0;
    for (uint64_t start : queued) waiting += start > tag_done;
    const bool allowed = now >= tag_free &&
        (tag_done >= data_free || (buffered && waiting < 2));
    assert(actual.available(now, request, buffered) == allowed);
    if (!allowed) continue;
    const uint64_t start = std::max(tag_done, data_free);
    const uint64_t due = start + 27 + 2 * (request.data_rounds - 1);
    assert(actual.accept(now, request, 27, buffered) == due);
    while (!queued.empty() && queued.front() <= tag_done) queued.pop_front();
    if (start > tag_done) queued.push_back(start);
    assert(queued.size() <= (buffered ? 2u : 0u));
    tag_free = now + request.tag_rounds;
    data_free = start + request.data_rounds;
    assert(actual.next_tag == tag_free && actual.next_data == data_free);
    request = {1u + static_cast<unsigned>(rng() % 32),
               1u + static_cast<unsigned>(rng() % 32)};
  }
}

static void test_warp_readout() {
  pipeline stages;
  const shape scattered{1, 32};
  uint64_t warp0 = 0, warp1 = 0;
  assert(stages.accept(0, scattered, 27, true, &warp0) == 89);
  assert(stages.accept(1, scattered, 27, true, &warp0) == 152);
  assert(stages.next_data == 64 && warp0 == 126);
  assert(stages.accept(2, scattered, 27, true, &warp1) == 153);
  assert(stages.next_data == 96 && warp1 == 127);
  // A single dependent load arrives after its parent's result.
  assert(stages.accept(153, scattered, 27, true, &warp0) == 242);

  pipeline single;
  uint64_t ready = 0;
  assert(single.accept(0, {1, 1}, 27, true, &ready) == 27);
  assert(single.accept(1, {1, 1}, 27, true, &ready) == 28);
}

int main() {
  test_shapes();
  test_admission(false);
  test_admission(true);
  test_warp_readout();
}
