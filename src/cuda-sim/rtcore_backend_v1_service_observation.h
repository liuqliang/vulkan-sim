#ifndef RTCORE_BACKEND_V1_SERVICE_OBSERVATION_H
#define RTCORE_BACKEND_V1_SERVICE_OBSERVATION_H
#include <array>
#include <cstdint>
#include <limits>
namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// O/V monotonic actual-handshake events, never functional progress or Slots.
template <unsigned Count> struct service_snapshot {
  std::array<uint64_t,Count> counts{};
  std::array<bool,Count> covered{};
  bool invalid=false;
  bool operator==(const service_snapshot<Count> &other) const {
    return counts==other.counts && covered==other.covered && invalid==other.invalid;
  }
};
template <unsigned Count> class service_observer {
 public:
  struct statistics {uint64_t events=0,covered_cycles=0,uncovered_cycles=0;};
  std::array<std::array<statistics,Count>,2> windows{};
  service_snapshot<Count> last{};
  bool invalid=false;
  bool observe(const service_snapshot<Count> &snapshot,bool end) {
    const unsigned point=end ? 1 : 0;
    if(point_seen_[point] || snapshot.invalid) invalid=true;
    point_seen_[point]=true;
    const bool changed=!seen_ || !(snapshot==last);
    for(unsigned index=0;index<Count;++index) {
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
      for(unsigned index=0;index<Count;++index) {
        auto &stats=windows[window][index];add(stats.events,delta_[index]);
        add(last.covered[index] ? stats.covered_cycles : stats.uncovered_cycles,1);
      }
    }
    delta_.fill(0);point_seen_.fill(false);
  }
 private:
  std::array<uint64_t,Count> delta_{};
  std::array<bool,2> point_seen_{};
  bool seen_=false;
  void add(uint64_t &counter,uint64_t amount) {
    if(amount>std::numeric_limits<uint64_t>::max()-counter) invalid=true;
    else counter+=amount;
  }
};
}}}
#endif
