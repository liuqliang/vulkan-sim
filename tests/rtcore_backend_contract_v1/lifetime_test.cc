#include "rtcore_backend_v1_lifetime.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace rtcore::backend_v1;
int main() {
  slot_pool<2> pool;
  assert(pool.allocate(0) == 0 && pool.allocate(0) == 1 && pool.allocate(0) < 0);
  assert(pool.release(0, 1) == protocol_status::ok);
  assert(pool.allocate(1) < 0 && pool.allocate(2) == 0);
  using lifetime = field_lifetime<>;
  lifetime life; lifetime::matrix need{};
  need[0][0] = fragments::bit(0); need[0][0].merge(fragments::bit(70));
  need[0][1] = fragments::bit(1); // Same value, two independent consumers.
  assert(life.begin(need, 3) == protocol_status::ok);
  lifetime::capture first{0, 0, fragments::bit(0)};
  assert(life.capture_batch(&first, 1, true, 0, 3) == protocol_status::not_ready);
  assert(life.capture_batch(&first, 1, true, 0, 4) == protocol_status::ok);
  assert(life.partial_payload() && life.field_live(0));
  lifetime::capture invalid[] = {{0, 1, fragments::bit(1)}, {0, 0, fragments::bit(99)}};
  assert(life.capture_batch(invalid, 2, false, 0, 5) == protocol_status::invalid);
  assert(life.captured()[0][1].empty()); // Atomic reject cannot partly release.
  lifetime::capture last[] = {{0, 1, fragments::bit(1)}, {0, 0, fragments::bit(70)}};
  assert(life.capture_batch(last, 2, false, 1, 5) == protocol_status::ok);
  assert(life.live() && life.data_complete() && !life.partial_payload());
  assert(life.capture_batch(nullptr, 0, false, 0, 6) == protocol_status::ok && !life.live());
  assert(life.begin(need, 6) == protocol_status::backpressure);
  assert(life.begin(lifetime::matrix{}, 7) == protocol_status::ok);
  assert(life.capture_batch(nullptr, 0, true, 0, 8) == protocol_status::ok && !life.live());

  // Control fields are real consumers but do not create partial-payload
  // priority. Nor does an all-payload-captured result waiting only for K.
  lifetime priority; lifetime::matrix priority_need{};
  priority_need[0][0] = fragments::bit(0); // Control only.
  priority_need[1][1] = fragments::bit(0);
  priority_need[1][1].merge(fragments::bit(1));
  assert(priority.begin(priority_need, 0, 2) == protocol_status::ok);
  lifetime::capture k{0,0,fragments::bit(0)};
  assert(priority.capture_batch(&k, 1, false, 0, 1) == protocol_status::ok);
  assert(!priority.partial_payload());
  lifetime::capture data{1,1,fragments::bit(0)};
  assert(priority.capture_batch(&data, 1, false, 0, 2) == protocol_status::ok);
  assert(priority.partial_payload());
  data.parts = fragments::bit(1);
  assert(priority.capture_batch(&data, 1, false, 0, 3) == protocol_status::ok);
  assert(priority.live() && !priority.partial_payload());
  assert(priority.capture_batch(nullptr, 0, true, 0, 2) == protocol_status::not_ready);
  assert(priority.capture_batch(nullptr, 0, true, 0, 4) == protocol_status::ok && !priority.live());

  commit_progress rc;
  assert(rc.begin({{3, 1, 0}}, true, 0) == protocol_status::ok);
  assert(rc.save_control(1) == protocol_status::ok);
  assert(rc.ack(0, 1, 2) == protocol_status::invalid);
  assert(rc.captured(0, 3, 2) == protocol_status::ok);
  assert(rc.captured(1, 1, 2) == protocol_status::ok);
  // Source already reusable, but old RC ACK responsibility is still active.
  assert(rc.active() && !rc.publishable(100));
  assert(rc.ack(0, 2, 101) == protocol_status::ok);
  assert(rc.ack(0, 1, 101) == protocol_status::ok);
  assert(rc.ack(1, 1, 101) == protocol_status::ok);
  assert(rc.ack(1, 1, 101) == protocol_status::duplicate);
  assert(!rc.publishable(102));
  assert(rc.complex_complete(102) == protocol_status::ok);
  assert(!rc.publishable(102) && rc.publishable(103));
  assert(rc.end_operation(103) == protocol_status::ok);
  assert(rc.begin({{0, 0, 0}}, false, 103) == protocol_status::backpressure);
  assert(rc.begin({{0, 0, 0}}, false, 104) == protocol_status::ok);

  // Independent boolean oracle over randomized consumer capture orders.
  for (unsigned seed = 0; seed < 100; ++seed) {
    std::mt19937 rng(seed); lifetime x; lifetime::matrix plan{};
    for (unsigned f=0; f<8; ++f) for (unsigned c=0; c<4; ++c) plan[f][c]=fragments::bit(c);
    assert(x.begin(plan, 0) == protocol_status::ok);
    bool got[8][4] = {}; unsigned remaining=32;
    for (uint64_t cycle=1; remaining; ++cycle) {
      unsigned f=rng()%8,c=rng()%4;
      if (got[f][c]) continue;
      lifetime::capture e{f,c,fragments::bit(c)};
      assert(x.capture_batch(&e,1,true,0,cycle)==protocol_status::ok);
      got[f][c]=true; --remaining;
      assert(x.live()==(remaining!=0));
      for (unsigned j=0;j<8;++j) {
        bool expect=false;for(unsigned k=0;k<4;++k) expect|=!got[j][k];
        assert(x.field_live(j)==expect);
      }
    }
  }
  puts("backend lifetime PASS: no-refill, shared fields, fragment coverage, atomic multiport capture, locked offer, late ACK, zero writes, 100 randomized ledgers");
}
