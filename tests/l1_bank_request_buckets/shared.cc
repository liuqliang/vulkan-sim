#include "shared_l1_bank_frontend.h"

#include <cstdio>
#include <array>
#include <tuple>
#include <random>
#include <set>

static std::vector<std::array<uint64_t,3>> service_history(unsigned seed,bool observe) {
  shared_l1_bank_frontend q;q.configure(4,1+seed%5);
  std::mt19937 rng(seed);std::vector<std::array<uint64_t,3>> history;
  unsigned actual_trials=0,observed_trials=0,actual_accepts=0,observed_accepts=0;
  for(unsigned id=0;id<128;++id) {
    const unsigned bank=rng()%4;const bool write=rng()%2;
    q.enqueue(bank,id/8,write,[&,id](uint64_t cycle) {
      const bool accepted=rng()%4!=0;++actual_trials;actual_accepts+=accepted;
      history.push_back({cycle,id,unsigned(accepted)});return accepted;
    });
  }
  for(uint64_t cycle=0;q.pending();++cycle) {
    assert(cycle<1000);std::set<unsigned> banks;int direction=-1;
    std::function<void(unsigned,bool,bool)> observation;
    if(observe) observation=[&](unsigned bank,bool write,bool accepted) {
      assert(bank<4 && banks.insert(bank).second);
      if(direction<0) direction=write;else assert(direction==int(write));
      ++observed_trials;observed_accepts+=accepted;
    };
    const unsigned accepted=q.cycle(cycle,observation);assert(accepted<=4);
    assert(q.cycle(cycle,observation)==0);
  }
  assert(actual_accepts==128);
  if(observe) assert(actual_trials==observed_trials && actual_accepts==observed_accepts);
  else assert(!observed_trials && !observed_accepts);
  return history;
}
int main() {
  for(unsigned seed=1;seed<=100;++seed) assert(service_history(seed,false)==service_history(seed,true));
  shared_l1_bank_frontend receiver;
  receiver.configure(4, 2);
  std::vector<unsigned> order;
  unsigned tries = 0;
  receiver.enqueue(0, 0, false, [&](uint64_t) {
    ++tries;
    if (tries == 1) return false;
    order.push_back(10);  // RT read
    return true;
  });
  receiver.enqueue(0, 0, true, [&](uint64_t) {
    order.push_back(20);  // LSU write behind the RT request, no source priority
    return true;
  });
  receiver.enqueue(1, 0, false, [&](uint64_t) {
    order.push_back(30);  // independent LSU read progresses during bank 0 retry
    return true;
  });
  assert(receiver.cycle(0) == 0);  // no enqueue-to-service bypass
  assert(receiver.cycle(1) == 0);
  assert(receiver.cycle(2) == 0);
  assert(receiver.cycle(3) == 1 && order[0] == 30);
  assert(receiver.cycle(3) == 0);  // no second service on LSU subcycles
  assert(receiver.cycle(4) == 1 && order[1] == 10);
  assert(receiver.cycle(5) == 1 && order[2] == 20);
  assert(receiver.pending() == 0);

  // The instruction FIFO has already staged the global accesses. They can
  // enter the receiver next cycle, but cannot pass an older RT bank entry.
  shared_l1_bank_frontend staged;
  staged.configure(4, 2);
  std::vector<unsigned> sequence;
  staged.enqueue(0, 0, false, [&](uint64_t) { sequence.push_back(1); return true; });
  staged.enqueue(0, 0, false, [&](uint64_t t) {
    sequence.push_back(2);
    return t >= 5;
  }, true);
  staged.enqueue(1, 0, false, [&](uint64_t) { sequence.push_back(3); return true; }, true);
  staged.enqueue(0, 0, true, [&](uint64_t) { sequence.push_back(4); return true; }, true);
  assert(staged.cycle(0) == 0);
  assert(staged.cycle(1) == 1 && sequence.back() == 3);
  assert(staged.cycle(2) == 0);
  assert(staged.cycle(3) == 1 && sequence.back() == 1);
  assert(staged.cycle(4) == 0 && sequence.back() == 2 && staged.staged_pending());
  assert(staged.cycle(5) == 1 && sequence.back() == 2);
  assert(staged.cycle(6) == 1 && sequence.back() == 4 && !staged.pending());
  assert(!staged.staged_pending());

  // Read refusal does not starve a ready write wavefront. Opposite-type
  // requests at different bank heads must never be attempted in the same cycle.
  shared_l1_bank_frontend mixed;
  mixed.configure(4, 1);
  bool allow_read = false;
  unsigned reads = 0, writes = 0;
  mixed.enqueue(0, 0, false, [&](uint64_t) {
    ++reads;
    return allow_read;
  });
  mixed.enqueue(1, 0, true, [&](uint64_t) { ++writes; return true; });
  mixed.enqueue(2, 0, true, [&](uint64_t) { ++writes; return true; });
  mixed.cycle(0);
  mixed.cycle(1);
  assert(mixed.cycle(2) == 0 && reads == 1 && writes == 0);
  assert(mixed.cycle(3) == 2 && reads == 1 && writes == 2);
  allow_read = true;
  assert(mixed.cycle(4) == 1 && mixed.pending() == 0);

  shared_l1_bank_frontend full;
  full.configure(4, 1);
  for (unsigned bank = 0; bank < 4; ++bank)
    full.enqueue(bank, 0, true, [](uint64_t) { return true; });
  full.cycle(0);
  full.cycle(1);
  assert(full.cycle(2) == 4 && full.pending() == 0);

  std::mt19937 rng(928);
  for (unsigned run = 0; run < 100; ++run) {
    shared_l1_bank_frontend q;
    q.configure(4, 1 + rng() % 5);
    std::vector<std::deque<unsigned> > expected(4);
    std::set<unsigned> completed;
    unsigned attempts[4] = {};
    int wavefront_kind = -1;
    for (unsigned i = 0; i < 128; ++i) {
      const unsigned bank = rng() % 4;
      expected[bank].push_back(i);
      // ID carries original source, read/write and origin association. The
      // scheduler sees read/write type, but cannot privilege a source.
      q.enqueue(bank, i / 8, (i % 2) != 0, [&, bank, i](uint64_t cycle) {
        if (wavefront_kind < 0) wavefront_kind = i % 2;
        assert(wavefront_kind == int(i % 2));
        assert(++attempts[bank] == 1);
        assert(expected[bank].front() == i);
        assert(cycle > i / 8);
        if (rng() % 4 == 0) return false;
        expected[bank].pop_front();
        assert(completed.insert(i).second);
        return true;
      });
    }
    for (unsigned cycle = 0; q.pending(); ++cycle) {
      assert(cycle < 1000);
      for (unsigned &n : attempts) n = 0;
      wavefront_kind = -1;
      assert(q.cycle(cycle) <= 4);
      assert(q.cycle(cycle) == 0);
    }
    assert(completed.size() == 128);
    for (const auto &fifo : expected) assert(fifo.empty());
  }
  std::puts("PASS: shared-source FIFO, homogeneous read/write wavefronts, cross-bank progress, "
            "receiver retry, next-cycle visibility, 100 randomized drains");
}
