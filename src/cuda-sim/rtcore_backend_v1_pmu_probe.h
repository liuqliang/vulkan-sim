#ifndef RTCORE_BACKEND_V1_PMU_PROBE_H
#define RTCORE_BACKEND_V1_PMU_PROBE_H
#include "rtcore_backend_v1_pmu.h"
#include <algorithm>

namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// Incremental bring-up observer: full-clock, C02, owned-work and partial actual
// input/release gates. Unobserved opportunities stay UNRESOLVED: no dummy request and no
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
// O-only immutable snapshot taken at a REAL rejected input check. A full pool
// releases when ANY compatible holder can release; each holder needs ALL of
// its remaining obligations. Unmapped dependencies stay explicit, not guessed.
struct input_gate_snapshot {
  struct holder {
    std::array<leaf,3> reasons{};
    uint8_t reason_count=0,missing=0;
    bool output_wait=false; // O reference to the shared compatible output pool.
  };
  static constexpr unsigned max_holders=128;
  std::array<holder,max_holders> holders{};
  unsigned holder_count=0;
  static constexpr unsigned max_outputs=8;
  std::array<holder,max_outputs> outputs{};
  unsigned output_count=0;
  bool pool_blocked=false,port_blocked=false,no_supply=false;
  leaf port_reason=ComplexInputPort;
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
  std::array<uint64_t,TargetCount> raw_gate_observations{};
  bool input_gate(uint64_t cycle,unsigned wire,const input_gate_snapshot &snapshot) {
    const unsigned target=physical_target(wire);
    if(target>=TargetCount) {invalid=true;return false;}
    increment(raw_gate_observations[target]);
    if(!advance(cycle)) return false;
    if((!snapshot.pool_blocked&&!snapshot.port_blocked) ||
       (snapshot.pool_blocked&&(!snapshot.holder_count||snapshot.holder_count>snapshot.max_holders))) {
      invalid=true;return false;
    }
    if(snapshot.output_count>snapshot.max_outputs) {invalid=true;return false;}
    for(unsigned h=0;h<snapshot.holder_count+snapshot.output_count;++h) {
      const auto &holder=h<snapshot.holder_count ? snapshot.holders[h] : snapshot.outputs[h-snapshot.holder_count];
      if((holder.output_wait && (!snapshot.output_count || h>=snapshot.holder_count)) || holder.reason_count>3 || (!holder.reason_count&&!holder.missing&&!holder.output_wait)) {invalid=true;return false;}
      for(unsigned reason=0;reason<holder.reason_count;++reason)
        if(holder.reasons[reason]>=LeafCount) {invalid=true;return false;}
    }
    // Preserve the first observed rejection boundary for a target in this
    // clock. Later repeated attempts are raw events, not extra empty Slots.
    frame_.rt_work=true;
    if(gate_seen_[target]) return false;
    gates_[target]=snapshot;gate_seen_[target]=true;
    frame_.slots[target][0].no_supply=snapshot.no_supply;
    return true;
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
  std::array<input_gate_snapshot,TargetCount> gates_{};
  std::array<bool,TargetCount> gate_seen_{};
  graph graph_{};
  static terminal reason_terminal(leaf reason) {
    return reason==MemoryOpaque ? Opaque :
        (reason==PrivateRWPort || reason==ResultCapturePort || reason==ExecPort || reason==NumericII) ? Port : Service;
  }
  void diagnose_gates() {
    if(!graph_.begin_cycle(cycle_)) {invalid=true;return;}
    std::array<graph::id,TargetCount> roots;for(auto &root:roots) root=graph::none;
    for(unsigned target=0;target<TargetCount;++target) if(gate_seen_[target]) {
      const auto &snapshot=gates_[target];const uint64_t prefix=uint64_t(target+1)<<32;
      const auto root=graph_.holder(prefix,And);roots[target]=root;
      graph::id outputs=graph::none;
      if(snapshot.output_count) {
        outputs=graph_.holder(prefix|3,Or);
        for(unsigned output=0;output<snapshot.output_count;++output) {
          const auto &holder=snapshot.outputs[output];const uint64_t key=prefix|(uint64_t(output+1)<<16);
          const auto release=graph_.holder(key,And);graph_.depends(outputs,release);
          for(unsigned reason=0;reason<holder.reason_count;++reason)
            graph_.depends(release,graph_.endpoint(key|uint64_t(reason+1),holder.reasons[reason],reason_terminal(holder.reasons[reason])));
          if(holder.missing) graph_.depends(release,graph_.unobserved(key|4,holder.missing));
        }
      }
      if(snapshot.pool_blocked) {
        const auto pool=graph_.holder(prefix|1,Or);graph_.depends(root,pool);
        for(unsigned h=0;h<snapshot.holder_count;++h) {
          const auto &holder=snapshot.holders[h];const uint64_t key=prefix|(uint64_t(h+1)<<8);
          const auto release=graph_.holder(key,And);graph_.depends(pool,release);
          for(unsigned reason=0;reason<holder.reason_count;++reason)
            graph_.depends(release,graph_.endpoint(key|uint64_t(reason+1),holder.reasons[reason],
              reason_terminal(holder.reasons[reason])));
          if(holder.missing) graph_.depends(release,graph_.unobserved(key|4,holder.missing));
          if(holder.output_wait) graph_.depends(release,outputs);
        }
      }
      if(snapshot.port_blocked) graph_.depends(root,graph_.endpoint(prefix|2,snapshot.port_reason,Port));
      auto &slot=frame_.slots[target][0];slot.acceptance=AcceptBlocked;slot.gate_proof=UniversalNecessary;
    }
    // Build all frozen roots first, then share one owner/cycle memo and budget.
    // Rotate diagnostic order so persistent truncation cannot starve a target.
    for(unsigned offset=0;offset<TargetCount;++offset) {
      const unsigned target=(cycle_%TargetCount+offset)%TargetCount;
      if(roots[target]!=graph::none && !frame_.slots[target][0].accepted)
        frame_.slots[target][0].cause=graph_.trace(roots[target]);
    }
  }
  void increment(uint64_t &value) {
    if (value==std::numeric_limits<uint64_t>::max()) invalid=true;
    else ++value;
  }
  bool advance(uint64_t cycle) {
    if (finished_ || (started_&&cycle<cycle_)) {invalid=true;return false;}
    if (!started_) {started_=true;cycle_=cycle;}
    else if (cycle>cycle_) {flush();frame_=cycle_facts{};clock_seen_=false;work_start_seen_=false;work_end_seen_=false;gate_seen_.fill(false);cycle_=cycle;}
    return true;
  }
  void flush() {
    if (!clock_seen_) {increment(unclocked_frames);invalid=true;return;}
    diagnose_gates();
    if (!counts.sample(cycle_,frame_)) invalid=true;
  }
};
}}}
#endif
