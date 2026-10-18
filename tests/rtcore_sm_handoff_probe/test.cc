#include "rtcore_backend_v1_handoff_probe.h"
#include <cassert>
#include <random>
using rtcore::backend_v1::handoff_probe;
int main() {
  // Different worker UID allocation and time origins must not change the
  // injected refusal sequence for the same owner-local offer order.
  handoff_probe serial, parallel;
  for (unsigned ordinal=0; ordinal<100; ++ordinal) {
    handoff_probe::key a(2,ordinal+10), b(2,ordinal+9000);
    uint64_t tick=ordinal*20;
    for (;;) {
      auto left=serial.present(a,17,tick);
      auto right=parallel.present(b,29,tick+1000);
      assert(left==right);
      if (left==handoff_probe::Allow) {
        assert(serial.accept(a,17,tick));
        assert(parallel.accept(b,29,tick+1000));
        break;
      }
      ++tick;
    }
  }
  assert(serial.rejected==parallel.rejected && serial.live.empty() && parallel.live.empty());
  handoff_probe p;
  handoff_probe::key k(3,17);
  assert(p.present(k,0xabcdef,10)==handoff_probe::Refuse);
  assert(p.present(k,0xabcdee,11)==handoff_probe::Invalid);
  assert(p.present(k,0xabcdef,9)==handoff_probe::Invalid);
  assert(!p.accept(k,0xabcdef,10));
  assert(!p.wait(k));
  uint64_t cycle=11;
  while (p.present(k,0xabcdef,cycle)==handoff_probe::Refuse) ++cycle;
  assert(p.wait(k));
  assert(p.present(k,0xabcdef,++cycle)==handoff_probe::Allow);
  assert(!p.accept(k,0xabcdee,cycle));
  assert(p.accept(k,0xabcdef,cycle));
  assert(!p.accept(k,0xabcdef,cycle));
  assert(p.live.empty() && p.presented==p.accepted && p.natural_waits==1);
  std::mt19937 rng(19057);
  // Interleaved ready warps across owners, additional real writeback waits and
  // changed/late packets. Test stable offers and exactly one consume separately
  // from injection's pseudo-random choice of a refusal count.
  for (unsigned history=0;history<100;++history) {
    handoff_probe model;
    unsigned consumed=0; bool done[50]{};
    for (uint64_t tick=0;consumed<50;++tick) {
      assert(tick<10000);
      // External per-warp offers retain their bytes through refused service.
      unsigned uid=unsigned(tick%50);
      handoff_probe::key key(uid%4,uid);
      if (done[uid]) continue;
      const uint64_t data=uint64_t(history)*1000+uid;
      const auto result=model.present(key,data,tick);
      assert(result!=handoff_probe::Invalid);
      if (result==handoff_probe::Refuse) {
        assert(model.live.at(key).refusals>=1 && model.live.at(key).refusals<=7);
        assert(!model.accept(key,data,tick));
      } else if (rng()%3==0) {
        assert(model.wait(key));
      } else {
        assert(model.accept(key,data,tick)); done[uid]=true; ++consumed;
      }
      assert(model.accepted==consumed && model.live.size()==model.presented-consumed);
    }
    assert(model.live.empty() && model.presented==50 && model.accepted==50 && model.rejected>=50);
  }
}
