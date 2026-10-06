#include "rtcore_backend_v1_node_schedule.h"
#include <cassert>
#include <cstdio>
#include <random>

using rtcore::backend_v1::node_schedule;
using rtcore::backend_v1::protocol_status;
static const auto ok = protocol_status::ok;

static void single() {
  node_schedule s;
  assert(s.reserve(0) == 0);
  assert(s.accept_raw(0, 0) == ok);
  assert(s.final_inputs(0, 0) == ok);
  for (unsigned c = 0; c <= 48; ++c) {
    node_schedule::events e;
    assert(s.tick(c, &e) == ok);
    if (e.numeric_start >= 0) assert(c == 1);
    if (e.started == node_schedule::prep) assert(c == 2);
    if (e.completed == node_schedule::prep) assert(c == 11);
    if (e.started == node_schedule::final) assert(c == 43);
    if (e.completed == node_schedule::final) assert(c == 47);
    assert(s.result_ready(0, c) == (c == 48));
  }
  for(auto counter:s.observed_stages) assert(counter==1);
  assert(s.occupied() == 1);
  assert(s.capture_complete(0, 48) == ok);
  assert(s.capture_complete(0, 48) != ok);
  assert(s.reserve(48) == 1); // The just-released slot cannot be reused.
  assert(s.reserve(49) == 0);
  assert(s.accept_raw(0, 48) != ok); // Cycle regression after reservation.
  assert(s.cancel(0, 49) == ok);
  assert(s.cancel(1, 49) == ok);
  assert(s.occupied() == 0);
  assert(s.observed_acquires == 3 && s.observed_releases == 3 && !s.observed_flow_invalid);
}

static void contention() {
  node_schedule s;
  for (unsigned i = 0; i != 3; ++i) {
    assert(s.reserve(0) == int(i));
    assert(s.accept_raw(i, 0) == ok);
    assert(s.final_inputs(i, 0) == ok);
  }
  assert(s.reserve(0) < 0);
  for (unsigned c = 0; c <= 150; ++c) {
    node_schedule::events e;
    assert(s.tick(c, &e) == ok);
    if (e.numeric_start >= 0) assert(c == 1 + 18 * unsigned(e.numeric_start));
    // C's already-running prep delays A, even when A becomes final-ready.
    if (c == 43) assert(e.started == node_schedule::idle && s.active_fragment() == node_schedule::prep);
    if (c == 48) assert(e.started == node_schedule::final && e.backend_start == 0);
  }
  assert(s.occupied() == 3 && s.reserve(150) < 0);
  for (unsigned i = 0; i != 3; ++i) assert(s.result_ready(i, 150));
  for (unsigned i = 0; i != 3; ++i) assert(s.capture_complete(i, 150) == ok);
  assert(s.reserve(150) < 0);
  assert(s.reserve(151) == 0);
}

static void delayed_input_and_priority() {
  node_schedule s;
  assert(s.reserve(0) == 0 && s.accept_raw(0, 0) == ok);
  // A's final operands arrive at42; B's numeric starts42. Both final(A)
  // and prep(B) become eligible43: final must win.
  for (unsigned c = 0; c <= 100; ++c) {
    if (c == 41) {
      assert(s.reserve(c) == 1 && s.accept_raw(1, c) == ok);
      assert(s.final_inputs(1, c) == ok);
    }
    if (c == 42) assert(s.final_inputs(0, c) == ok);
    node_schedule::events e;
    assert(s.tick(c, &e) == ok);
    if (c == 43) assert(e.started == node_schedule::final && e.backend_start == 0);
    if (c == 48) assert(e.started == node_schedule::prep && e.backend_start == 1);
  }
  assert(s.result_ready(0, 100) && s.result_ready(1, 100));
}

static void randomized() {
  for (unsigned seed = 0; seed < 100; ++seed) {
    std::mt19937 rng(seed);
    node_schedule s;
    unsigned accepted = 0, released = 0;
    uint64_t last_numeric = 0, busy_until = 0;
    bool first_numeric = true;
    std::array<uint64_t,5> stages{};
    for (unsigned c = 0; c < 20000 && released < 100; ++c) {
      if (accepted < 100 && rng() % 3 == 0) {
        const int id = s.reserve(c);
        if (id >= 0) { ++accepted; assert(s.accept_raw(id, c) == ok); }
      }
      for (unsigned id = 0; id < 3; ++id) {
        if (s.live(id) && !s.at(id).final_inputs_ready && rng() % 11 == 0)
          assert(s.final_inputs(id, c) == ok);
      }
      node_schedule::events e;
      assert(s.tick(c, &e) == ok);
      if(e.numeric_start>=0) ++stages[0];
      if(e.started!=node_schedule::idle) ++stages[e.started==node_schedule::prep ? 1 : 3];
      if(e.completed!=node_schedule::idle) ++stages[e.completed==node_schedule::prep ? 2 : 4];
      assert(s.observed_stages==stages);
      if (e.numeric_start >= 0) {
        assert(first_numeric || c - last_numeric >= 18);
        last_numeric = c; first_numeric = false;
      }
      if (e.started != node_schedule::idle) {
        assert(c >= busy_until);
        busy_until = c + (e.started == node_schedule::prep ? 9 : 4) + 1;
        if (e.started == node_schedule::final) {
          const auto &p = s.at(e.backend_start);
          assert(c > p.numeric_start + 41 && c > p.prep_end && p.final_inputs_ready);
        }
      }
      for (unsigned id = 0; id < 3; ++id) {
        if (s.result_ready(id, c) && rng() % 9 == 0) {
          assert(s.capture_complete(id, c) == ok); ++released;
        }
      }
      assert(s.occupied() == accepted - released && s.occupied() <= 3);
      assert(s.observed_acquires == accepted && s.observed_releases == released && !s.observed_flow_invalid);
    }
    assert(accepted == 100 && released == 100 && s.occupied() == 0);
  }
}
static void missing_input() {
  node_schedule s;
  for (unsigned i = 0; i < 3; ++i) {
    assert(s.reserve(0) == int(i) && s.accept_raw(i, 0) == ok);
    if (i) assert(s.final_inputs(i, 0) == ok);
  }
  for (unsigned c = 0; c <= 100; ++c) {
    node_schedule::events e;
    assert(s.tick(c, &e) == ok);
    assert(!s.result_ready(0, c));
  }
  // A's missing data must not lock the shared backend or block B and C.
  assert(s.result_ready(1, 100) && s.result_ready(2, 100));
  assert(s.capture_complete(0, 100) == protocol_status::not_ready);
  assert(s.final_inputs(0, 100) == ok);
  for (unsigned c = 101; c <= 106; ++c) {
    node_schedule::events e;
    assert(s.tick(c, &e) == ok);
    if (c == 101) assert(e.started == node_schedule::final && e.backend_start == 0);
    assert(s.result_ready(0, c) == (c == 106));
  }
}
static void saturated_diagnostics() {
  node_schedule s;
  s.observed_stages.fill(std::numeric_limits<uint64_t>::max());
  assert(s.reserve(0)==0 && s.accept_raw(0,0)==ok && s.final_inputs(0,0)==ok);
  for(unsigned c=0;c<=48;++c) {node_schedule::events e;assert(s.tick(c,&e)==ok);}
  assert(s.result_ready(0,48) && s.observed_flow_invalid && s.capture_complete(0,48)==ok);
}
int main() {
  saturated_diagnostics(); single(); contention(); delayed_input_and_priority(); missing_input(); randomized();
  std::puts("Node schedule PASS: raw1 numeric41/II18 prep9/final4, nonpreemptive final priority, 3 retained positions, next-cycle reuse, 100 randomized drain histories");
}
