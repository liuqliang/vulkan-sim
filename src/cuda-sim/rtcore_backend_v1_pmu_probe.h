#ifndef RTCORE_BACKEND_V1_PMU_PROBE_H
#define RTCORE_BACKEND_V1_PMU_PROBE_H
#include "rtcore_backend_v1_pmu.h"
#include <algorithm>

namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// Incremental bring-up observer. Only full-clock and real C02 acceptance are
// wired here. Unfilled opportunities stay UNRESOLVED: no dummy request and no
// inference from old root masks. Work uses real owned responsibilities only.
enum work_source : unsigned { ActiveRequest, PendingRC, CompletionRC, ReadTags,
  MemoryBlocks, MemoryQueue, PrivateDelta, BoundarySlots, TerminalPending,
  RootPending, BoundaryPending, WorkSourceCount };
inline const char *work_source_name(unsigned source) {
  static const char *names[WorkSourceCount]={"active_request","pending_rc","completion_rc",
    "read_tags","memory_blocks","memory_queue","private_delta","B_slots",
    "terminal_pending","root_pending","boundary_pending"};
  return source<WorkSourceCount ? names[source] : "invalid";
}
struct work_inventory {
  std::array<uint64_t,WorkSourceCount> live{};
  std::array<uint16_t,7> phases{}; // O/V, excluded from hardware schema/cost.
  std::array<uint16_t,TargetCount> ready{}; // Serialized physical wire order.
  bool active() const {for(auto count:live) if(count) return true;return false;}
  bool operator==(const work_inventory &r) const {return live==r.live&&phases==r.phases&&ready==r.ready;}
};
class reservation_probe {
 public:
  counters counts;
  std::array<uint64_t,TargetCount> raw_accepted{},raw_rejected{},raw_gate_bits{};
  uint64_t clocks=0,unclocked_frames=0;
  bool invalid=false;
  uint64_t work_start_samples=0,work_end_samples=0;
  std::array<uint64_t,WorkSourceCount> work_peaks{},work_start_area{},work_end_area{};
  bool inventory(uint64_t cycle, const work_inventory &inventory, bool end) {
    if (!advance(cycle)) return false;
    auto &seen=end ? work_end_seen_ : work_start_seen_;
    if (seen || !clock_seen_) {invalid=true;return false;}
    seen=true;increment(end ? work_end_samples : work_start_samples);
    frame_.rt_work |= inventory.active();
    auto &area=end ? work_end_area : work_start_area;
    for(unsigned source=0;source<WorkSourceCount;++source) {
      const auto live=inventory.live[source];
      work_peaks[source]=std::max(work_peaks[source],live);
      if (area[source]>std::numeric_limits<uint64_t>::max()-live) invalid=true;
      else area[source]+=live;
    }
    // Return only an observational change flag for compact diagnostics.
    const bool changed=!inventory_seen_ || !(last_inventory_==inventory);
    last_inventory_=inventory;inventory_seen_=true;return changed;
  }
  bool work_qualified() const {return work_start_samples==clocks&&work_end_samples==clocks;}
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
    s.accepted=true;frame_.rt_work=true; // Actual RT reservation is work, including transient ownership.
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
  bool work_start_seen_=false,work_end_seen_=false,inventory_seen_=false;
  work_inventory last_inventory_{};
  void increment(uint64_t &value) {
    if (value==std::numeric_limits<uint64_t>::max()) invalid=true;
    else ++value;
  }
  bool advance(uint64_t cycle) {
    if (finished_ || (started_&&cycle<cycle_)) {invalid=true;return false;}
    if (!started_) {started_=true;cycle_=cycle;}
    else if (cycle>cycle_) {flush();frame_=cycle_facts{};clock_seen_=false;work_start_seen_=false;work_end_seen_=false;cycle_=cycle;}
    return true;
  }
  void flush() {
    if (!clock_seen_) {increment(unclocked_frames);invalid=true;return;}
    if (!counts.sample(cycle_,frame_)) invalid=true;
  }
};
}}}
#endif
