#ifndef RTCORE_BACKEND_V1_PMU_PROBE_H
#define RTCORE_BACKEND_V1_PMU_PROBE_H
#include "rtcore_backend_v1_pmu.h"

namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// Incremental bring-up observer. Only full-clock and real C02 acceptance are
// wired here. Unfilled opportunities stay UNRESOLVED: no dummy request and no
// inference from old root masks. RT-work qualification is not yet provided.
class reservation_probe {
 public:
  counters counts;
  std::array<uint64_t,TargetCount> raw_accepted{},raw_rejected{},raw_gate_bits{};
  uint64_t clocks=0,unclocked_frames=0;
  bool invalid=false;
  static unsigned physical_target(unsigned wire) {
    switch(wire) {
      case 1:return Node;case 2:return Triangle;case 3:return Instance;
      case 4:return FrontierControl;case 5:return Procedural;
      default:return TargetCount;
    }
  }
  void clock(uint64_t cycle) {
    if (!advance(cycle)) return;
    if (clock_seen_) {invalid=true;return;}
    clock_seen_=true;increment(clocks);
  }
  void accept(uint64_t cycle,unsigned wire) {
    const unsigned target=physical_target(wire);
    if (target>=TargetCount) {invalid=true;return;}
    increment(raw_accepted[target]); // Preserve raw facts even if diagnostic ordering fails.
    if (!advance(cycle)) return;
    auto &s=frame_.slots[target][0];
    if (s.accepted) invalid=true; // Never enlarge the denominator to hide two grants.
    s.accepted=true;
  }
  void reject(uint64_t cycle,unsigned wire,uint32_t actual_bits) {
    const unsigned target=physical_target(wire);
    if (target>=TargetCount) {invalid=true;return;}
    increment(raw_rejected[target]);raw_gate_bits[target]|=actual_bits;
    if (!advance(cycle)) return;
    frame_.slots[target][0].winner=true;
    // Raw legacy scope bits are provenance only. Gate-to-physical-holder proof
    // is still missing, so do not turn them into Backend or a seven-family leaf.
  }
  void finish() {if(started_&&!finished_) {flush();finished_=true;}}
 private:
  cycle_facts frame_{};
  uint64_t cycle_=0;
  bool started_=false,clock_seen_=false,finished_=false;
  void increment(uint64_t &value) {
    if (value==std::numeric_limits<uint64_t>::max()) invalid=true;
    else ++value;
  }
  bool advance(uint64_t cycle) {
    if (finished_ || (started_&&cycle<cycle_)) {invalid=true;return false;}
    if (!started_) {started_=true;cycle_=cycle;}
    else if (cycle>cycle_) {flush();frame_=cycle_facts{};clock_seen_=false;cycle_=cycle;}
    return true;
  }
  void flush() {
    if (!clock_seen_) {increment(unclocked_frames);invalid=true;return;}
    if (!counts.sample(cycle_,frame_)) invalid=true;
  }
};
}}}
#endif
