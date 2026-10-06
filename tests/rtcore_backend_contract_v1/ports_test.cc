#include "rtcore_backend_v1_ports.h"
#include <cassert>
#include <cstdio>
using namespace rtcore::backend_v1;
int main() {
  using port = capture_port<4>;
  port memory, private_port;
  std::array<port::candidate, 4> candidates{};
  candidates[0] = {true, true, false, 0, 101};
  candidates[1] = {true, true, true, 0, 201};
  candidates[2] = {true, false, true, 0, 301};
  port::selection selected;
  assert(memory.begin_cycle(0) == protocol_status::ok);
  assert(memory.select(candidates, &selected) == protocol_status::ok && selected.source == 1);
  assert(memory.offer(selected, candidates[1]) == protocol_status::ok);
  assert(memory.observed_fires==0 && !memory.observed_invalid);
  // Backpressure locks this packet even though another result becomes ready.
  candidates[1].eligible = false;
  candidates[2].eligible = true;
  assert(memory.begin_cycle(1) == protocol_status::ok);
  assert(memory.select(candidates, &selected) == protocol_status::ok && selected.source == 1 && selected.locked);
  ++candidates[1].fingerprint;
  assert(memory.select(candidates, &selected) == protocol_status::invalid);
  --candidates[1].fingerprint;
  assert(memory.select(candidates, &selected) == protocol_status::ok);
  assert(memory.fire(selected) == protocol_status::ok && memory.cursor() == 2);
  assert(memory.select(candidates, &selected) == protocol_status::backpressure);
  assert(memory.begin_cycle(2) == protocol_status::ok);
  // Unlocked ineligible partial result is skipped, not locked speculatively.
  candidates[2].eligible = false;
  assert(memory.select(candidates, &selected) == protocol_status::ok && selected.source == 0);
  assert(memory.offer(selected, candidates[0]) == protocol_status::ok);
  assert(memory.fire(selected) == protocol_status::ok);
  // Other port uses the original snapshot, not memory's just-produced fire.
  assert(private_port.begin_cycle(2) == protocol_status::ok);
  assert(private_port.select(candidates, &selected) == protocol_status::ok && selected.source == 0);
  assert(private_port.offer(selected, candidates[0]) == protocol_status::ok);
  assert(private_port.fire(selected) == protocol_status::ok);

  assert(memory.observed_fires==2 && private_port.observed_fires==1 && !memory.observed_invalid);
  assert(memory.fire(selected)==protocol_status::invalid && memory.observed_fires==2);
  port wide(2); assert(wide.begin_cycle(0) == protocol_status::ok);
  for (unsigned i = 0; i < 2; ++i) {
    candidates[0].packet = i; candidates[0].fingerprint = 400 + i;
    assert(wide.select(candidates, &selected) == protocol_status::ok);
    assert(wide.offer(selected, candidates[selected.source]) == protocol_status::ok);
    assert(wide.fire(selected) == protocol_status::ok);
  }
  assert(wide.select(candidates, &selected) == protocol_status::backpressure);

  assert(wide.observed_fires==2 && !wide.observed_invalid);
  // Saturated diagnostics cannot refuse a legal functional capture.
  port saturated;saturated.observed_fires=std::numeric_limits<uint64_t>::max();
  assert(saturated.begin_cycle(0)==protocol_status::ok);
  assert(saturated.select(candidates,&selected)==protocol_status::ok);
  assert(saturated.offer(selected,candidates[selected.source])==protocol_status::ok);
  assert(saturated.fire(selected)==protocol_status::ok && saturated.used()==1 && saturated.observed_invalid);
  ordinal_coverage coverage; ordinal_coverage::plan plan{};
  plan[0] = fragments::bit(0); plan[0].merge(fragments::bit(1));
  plan[12] = fragments::bit(70); plan[27] = fragments::bit(71);
  assert(coverage.begin(plan) == protocol_status::ok);
  assert(coverage.complete(fragments::bit(0)) == protocol_status::invalid);
  assert(coverage.capture(fragments::bit(0)) == protocol_status::ok);
  assert(coverage.captured_mask() == 0); // First fragment is insufficient.
  assert(coverage.complete(fragments::bit(0)) == protocol_status::ok);
  assert(coverage.completed_mask() == 0);
  fragments rest = fragments::bit(1); rest.merge(fragments::bit(70)); rest.merge(fragments::bit(71));
  assert(coverage.capture(rest) == protocol_status::ok);
  assert(coverage.captured_mask() == coverage.required_mask());
  assert(coverage.end() == protocol_status::not_ready);
  assert(coverage.complete(rest) == protocol_status::ok);
  assert(coverage.completed_mask() == ((1u << 27) | (1u << 12) | 1u));
  assert(coverage.complete(rest) == protocol_status::duplicate);
  assert(coverage.end() == protocol_status::ok);
  puts("backend ports PASS: eligible-first partial/RR, stable offer, independent ports, width limit, fragmented ordinal ACK coverage");
}
