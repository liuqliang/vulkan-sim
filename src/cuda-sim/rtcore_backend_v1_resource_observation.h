#ifndef RTCORE_BACKEND_V1_RESOURCE_OBSERVATION_H
#define RTCORE_BACKEND_V1_RESOURCE_OBSERVATION_H
#include <array>
#include <cstdint>
#include <limits>

namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// O/V: model-visible lease/payload/obligation stocks. Never infer availability,
// new hardware buffers or cost from these software diagnostic rows. In
// particular Instance's prebooked compute position is not a started payload.
enum observed_resource : unsigned {
  RequestBindings, ReadRecords, NodeSharedWork,
  TriangleComputePayload, TrianglePostPayload,
  ProceduralComputePayload, ProceduralPostPayload,
  InstanceComputePayload, InstancePostPayload,
  ComplexInputs, ComplexOutputs, PrivateWriteDelta, MemoryWriteBlocks,
  RCPendingActions, RCReadyCompletions, BoundaryWork,
  WriteCaptureObligations, CapturedAckObligations, ObservedResourceCount
};
inline const char *observed_resource_name(unsigned index) {
  static const char *names[ObservedResourceCount]={
    "request_bindings","read_records","node_shared_work",
    "triangle_compute_payload","triangle_post_payload",
    "procedural_compute_payload","procedural_post_payload",
    "instance_compute_payload","instance_post_payload",
    "Complex_inputs","Complex_outputs","Private_delta","Memory_blocks",
    "RC_pending_actions","RC_ready_completions","B_work",
    "write_capture_obligations","captured_ACK_obligations"};
  return index<ObservedResourceCount ? names[index] : "invalid";
}
struct resource_fact {
  uint64_t acquired=0,released=0;
  uint16_t capacity=0,live=0,prebooked=0;
  bool covered=false,invalid=false;
  bool operator==(const resource_fact &other) const {
    return acquired==other.acquired && released==other.released &&
      capacity==other.capacity && live==other.live && prebooked==other.prebooked &&
      covered==other.covered && invalid==other.invalid;
  }
};
struct resource_snapshot {
  std::array<resource_fact,ObservedResourceCount> facts{};
  bool operator==(const resource_snapshot &other) const {return facts==other.facts;}
};
class resource_observer {
 public:
  struct statistics {
    uint64_t covered_samples=0,uncovered_samples=0,area=0,prebooked_area=0;
    uint16_t peak=0,prebooked_peak=0;
  };
  // Two windows and two boundary points. RTWork qualification is supplied
  // only by the existing whole-cycle owned-work frame at flush.
  std::array<std::array<std::array<statistics,ObservedResourceCount>,2>,2> windows{};
  std::array<resource_fact,ObservedResourceCount> last{};
  bool invalid=false;
  bool observe(const resource_snapshot &snapshot,bool end) {
    const unsigned point=end ? 1 : 0;
    bool changed=!seen_ || !(snapshot==previous_);
    for(unsigned index=0;index<ObservedResourceCount;++index) {
      const auto &fact=snapshot.facts[index];
      const auto &old=last[index];
      if(fact.covered) {
        if(fact.invalid || !fact.capacity || fact.live+unsigned(fact.prebooked)>fact.capacity ||
           fact.released>fact.acquired || fact.acquired-fact.released!=fact.live ||
           (old.covered && (fact.acquired<old.acquired || fact.released<old.released || fact.capacity!=old.capacity))) invalid=true;
        last[index]=fact;
      } else if(old.covered) invalid=true; // No silent reset/disappearance of a live model.
    }
    if(point_seen_[point]) invalid=true;
    snapshots_[point]=snapshot;point_seen_[point]=true;
    previous_=snapshot;seen_=true;return changed;
  }
  void sample(bool work) {
    if(!point_seen_[0] || !point_seen_[1]) {invalid=true;return;}
    for(unsigned window=0;window<2;++window) {
      if(window==1 && !work) continue;
      for(unsigned point=0;point<2;++point)
        for(unsigned index=0;index<ObservedResourceCount;++index) {
          const auto &fact=snapshots_[point].facts[index];auto &stats=windows[window][point][index];
          increment(fact.covered ? stats.covered_samples : stats.uncovered_samples,1);
          if(!fact.covered) continue;
          increment(stats.area,fact.live);increment(stats.prebooked_area,fact.prebooked);
          if(fact.live>stats.peak) stats.peak=fact.live;
          if(fact.prebooked>stats.prebooked_peak) stats.prebooked_peak=fact.prebooked;
        }
    }
    point_seen_.fill(false);
  }
 private:
  std::array<resource_snapshot,2> snapshots_{};
  std::array<bool,2> point_seen_{};
  resource_snapshot previous_{};
  bool seen_=false;
  void increment(uint64_t &counter,uint64_t value) {
    if(value>std::numeric_limits<uint64_t>::max()-counter) invalid=true;
    else counter+=value;
  }
};
}}}
#endif
