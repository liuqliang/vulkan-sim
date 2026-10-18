#ifndef RTCORE_REPLAY_WORK_FRAMES_H
#define RTCORE_REPLAY_WORK_FRAMES_H
#include "rtcore_replay_events.h"

// M-class host execution metadata. No persistent scratch, model resource,
// timing decision, or new hardware field. Stack-clash protection stays enabled.
namespace rtcore { namespace replay_work_frames {
inline bool enabled() {
  static const bool value = []() {
    const char *s = std::getenv("VULKAN_SIM_RTCORE_REPLAY_WORK_FRAMES");
    if (!s || !*s || !std::strcmp(s, "off")) return false;
    if (!std::strcmp(s, "on")) return true;
    rtcore::replay_events::fail("invalid_work_frames_mode");
    return false;
  }();
  return value;
}
// Separate instantiations ensure the baseline's large local frame does not
// force unconditional stack probing on the candidate entry path. The callable
// borrows only this invocation's locals and never escapes or runs concurrently.
template<bool Outline> struct invoke {
  template<class F>
  static __attribute__((always_inline)) inline auto run(F &work)
      -> decltype(work()) { return work(); }
};
template<> struct invoke<true> {
  template<class F>
  static __attribute__((noinline)) auto run(F &work)
      -> decltype(work()) { return work(); }
};
}}
#endif
