#ifndef RTCORE_BACKEND_V1_EVENTS_H
#define RTCORE_BACKEND_V1_EVENTS_H
#include "rtcore_replay_events.h"
// M/O only: host execution indexes, no change to hardware cycles or resources.
// Deliberately independent of legacy replay/retry and whole-owner skip gates.
namespace rtcore { namespace backend_v1 { namespace events {
inline replay_events::mode_kind mode() {
  static const auto value=[](){
    const char *s=std::getenv("VULKAN_SIM_RTCORE_BACKEND_EVENTS");
    if(!s || !*s || !std::strcmp(s,"off"))return replay_events::off;
    if(!std::strcmp(s,"shadow"))return replay_events::shadow;
    if(!std::strcmp(s,"on"))return replay_events::on;
    replay_events::fail("backend_event_mode");return replay_events::off;
  }();
  return value;
}
// M-only owner-service qualifications, independent and default off so each
// accepted optimization can be ablated without changing hardware parameters.
inline bool owner_gate(const char *name) {
  const char *value=std::getenv(name);
  if(!value || !*value || !std::strcmp(value,"0")) return false;
  if(!std::strcmp(value,"1")) return true;
  replay_events::fail(name);return false;
}
inline bool shared_owner_enabled() {
  static const bool value=owner_gate("VULKAN_SIM_RTCORE_BACKEND_SHARED_OWNER_EVENTS");
  return value;
}
inline bool pmu_owner_enabled() {
  static const bool value=owner_gate("VULKAN_SIM_RTCORE_BACKEND_PMU_OWNER_EVENTS");
  return value;
}
inline replay_events::mode_kind effective_mode(bool backend) {
  return backend ? mode() : replay_events::mode();
}
struct index {
  mutable replay_events::due_calendar calendar{};
  mutable uint64_t queries=0, eligible=0, avoided=0;
  void report(unsigned owner,const char *unit,const char *phase) const {
    std::printf("GPGPU-Sim BACKEND_EVENT_INDEX owner_hw_sid=%u unit=%s phase=%s queries=%llu eligible=%llu avoided=%llu live=%llu\n",owner,unit,phase,
      (unsigned long long)queries,(unsigned long long)eligible,(unsigned long long)avoided,(unsigned long long)calendar.live);
    if(calendar.live)replay_events::fail("backend_calendar_not_drained");
  }
  void insert(unsigned slot,uint64_t due) { calendar.insert(slot,due); }
  void erase(unsigned slot) { calendar.erase(slot); }
  template<class Predicate>
  uint64_t select(uint64_t cycle,unsigned capacity,Predicate predicate) const {
    const uint64_t indexed=calendar.advance(cycle);
    ++queries;eligible+=__builtin_popcountll(indexed);
    if(mode()==replay_events::shadow) {
      uint64_t reference=0;
      for(unsigned i=0;i<capacity;++i)if(predicate(i))reference|=uint64_t{1}<<i;
      if(reference!=indexed)replay_events::fail("backend_due_shadow");
      return replay_events::full_mask(capacity);
    }
    avoided+=capacity-__builtin_popcountll(indexed);
    return indexed;
  }
};
}}}
#endif
