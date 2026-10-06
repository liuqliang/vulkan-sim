#ifndef RTCORE_BACKEND_V1_L1_SERVICE_OBSERVATION_H
#define RTCORE_BACKEND_V1_L1_SERVICE_OBSERVATION_H
#include <array>
#include <cstdint>
#include <limits>
namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// O/V only. C11 observes both producers at the actual common bank service;
// C12 observes RT transactions at existing LSU return service points. These
// event units do not enter the Scheduler Operation Slot denominator.
enum l1_service_kind : unsigned {
  L1LSUEnqueue,L1RTEnqueue,L1Trials,L1Accept,L1Refuse,L1ReadTrials,L1WriteTrials,
  RTFIFO,RTFill,RTL1Return,RTBypass,RTAck,L1ServiceCount
};
inline const char *l1_service_name(unsigned index) {
  static const char *names[L1ServiceCount]={"C11_LSU_enqueue","C11_RT_enqueue",
    "C11_receiver_trial","C11_receiver_accept","C11_receiver_refuse",
    "C11_read_trial","C11_write_trial","C12_RT_FIFO","C12_RT_fill",
    "C12_RT_L1_return","C12_RT_bypass","C12_RT_ACK"};
  return index<L1ServiceCount ? names[index] : "invalid";
}
struct l1_service_snapshot {
  std::array<uint64_t,L1ServiceCount> counts{};
  std::array<bool,L1ServiceCount> covered{};
  bool invalid=false;
  bool operator==(const l1_service_snapshot &other) const {
    return counts==other.counts && covered==other.covered && invalid==other.invalid;
  }
};
class l1_service_observer {
 public:
  struct statistics {uint64_t events=0,covered_cycles=0,uncovered_cycles=0;};
  std::array<std::array<statistics,L1ServiceCount>,2> windows{};
  l1_service_snapshot last{};
  bool invalid=false;
  bool observe(const l1_service_snapshot &snapshot,bool end) {
    const unsigned point=end ? 1 : 0;
    if(point_seen_[point] || snapshot.invalid) invalid=true;
    point_seen_[point]=true;
    const bool changed=!seen_ || !(snapshot==last);
    for(unsigned index=0;index<L1ServiceCount;++index) {
      if(snapshot.covered[index]) {
        if(snapshot.counts[index]<last.counts[index]) invalid=true;
        else add(delta_[index],snapshot.counts[index]-last.counts[index]);
      } else if(last.covered[index] || snapshot.counts[index]) invalid=true;
    }
    last=snapshot;seen_=true;return changed;
  }
  void sample(bool work) {
    if(!point_seen_[0] || !point_seen_[1]) invalid=true;
    for(unsigned window=0;window<2;++window) {
      if(window==1 && !work) continue;
      for(unsigned index=0;index<L1ServiceCount;++index) {
        auto &stats=windows[window][index];add(stats.events,delta_[index]);
        add(last.covered[index] ? stats.covered_cycles : stats.uncovered_cycles,1);
      }
    }
    delta_.fill(0);point_seen_.fill(false);
  }
 private:
  std::array<uint64_t,L1ServiceCount> delta_{};
  std::array<bool,2> point_seen_{};
  bool seen_=false;
  void add(uint64_t &counter,uint64_t amount) {
    if(amount>std::numeric_limits<uint64_t>::max()-counter) invalid=true;
    else counter+=amount;
  }
};
}}}
// Diagnostic readonly cross-layer view. Missing models remain uncovered.
extern "C" void rtcore_backend_observe_l1_services(unsigned owner,
  rtcore::backend_v1::pmu_v2::l1_service_snapshot *snapshot);
#endif
