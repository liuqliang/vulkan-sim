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

static void test_return_arbitration() {
  data_path path;
  uint64_t warp0 = 0, warp1 = 0;
  assert(path.grant(0, 20, 4, warp0) == 26);
  assert(path.accept_return(19));  // A future grant leaves the earlier gap free.
  assert(!path.accept_return(20));
  assert(!path.can_grant(20));
  assert(!path.accept_return(20));  // Retry in the same cycle.
  assert(path.accept_return(21));
  assert(path.grant(21, 23, 3, warp1) == 27);
  for (unsigned t = 23; t < 28; ++t) assert(!path.accept_return(t));
  assert(!path.accept_return(28));
  assert(path.accept_return(29));
  assert(!path.accept_return(29));
  assert(path.accept_return(30));

  data_path burst;
  for (unsigned i = 0; i < 5; ++i) {
    uint64_t ready = 0;
    burst.grant(i, 30, 32, ready);
  }
  assert(!burst.can_grant(75));
  assert(burst.can_grant(76));

  data_path streams;
  warp0 = warp1 = 0;
  for (unsigned i = 0; i < 4; ++i)
    assert(streams.grant(i, 30 + i, 32, warp0) == 92 + 64 * i);
  assert(streams.grant(4, 45, 32, warp1) == 107);
  assert(!streams.accept_return(46));  // Both halves in use.
  assert(!streams.accept_return(109));
  assert(streams.accept_return(110));
}

static void test_load_issue() {
  load_issue a, b;
  assert(a.ready(0) && b.ready(0));
  a.reserve(2);
  assert(!a.ready(5) && b.ready(5));
  b.reserve(5);
  assert(a.ready(6) && !b.ready(6));
  a.reserve(6);
  assert(!a.ready(9) && b.ready(9));
  a = {};
  assert(a.ready(0));
}

static void test_source_admission() {
  data_path single;
  uint64_t ready = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const uint64_t now = i * 8;
    assert(single.can_grant(now, 40));
    single.grant(now, now + 28, 32, ready, 40);
  }
  // A late second owner must wait too. First result at 90 frees at 74.
  assert(!single.can_grant(73, 40) && !single.can_grant(73, 2));
  assert(single.can_grant(74, 2));
  assert(single.can_grant(73));  // Mixed short traffic keeps its fifth place.
  data_path mixed;
  uint64_t wa = 0, wb = 0;
  for (unsigned i = 0; i < 6; ++i) {
    const uint64_t now = i * 8;
    const unsigned owner = i % 2 ? 39 : 7;
    assert(mixed.can_grant(now, owner));
    mixed.grant(now, now + 28, 32, i % 2 ? wa : wb, owner);
  }
  assert(!mixed.can_grant(73, 7) && !mixed.can_grant(73));
  assert(mixed.can_grant(74, 7) && !mixed.can_grant(74));
  assert(!mixed.accept_return(74));
  assert(!mixed.can_grant(74, 7));
  assert(mixed.accept_return(420));
  assert(mixed.can_grant(420, 7));

  // Four reservations remain on the second stream after the first drains.
  data_path drain;
  wa = wb = 0;
  drain.grant(0, 28, 32, wa, 1);
  for (unsigned i = 1; i <= 4; ++i)
    drain.grant(i * 8, i * 8 + 28, 32, wb, 2);
  assert(drain.can_grant(73, 3));
  assert(!drain.can_grant(74, 3));
  assert(drain.can_grant(82, 3));
}

int main() {
  test_load_issue();
  test_source_admission();
  test_return_arbitration();
  test_shapes();
  test_admission(false);
  test_admission(true);
  test_warp_readout();
}
