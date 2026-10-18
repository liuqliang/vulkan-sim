#ifndef RTCORE_BACKEND_V1_HANDOFF_PROBE_H
#define RTCORE_BACKEND_V1_HANDOFF_PROBE_H
#include <cstdint>
#include <map>
#include <utility>
namespace rtcore { namespace backend_v1 {
// M/V test-only receiver backpressure. No hardware state or added pipeline
// latency when disabled. The consumer calls accept only after real writeback.
class handoff_probe {
 public:
  struct offer {
    uint64_t fingerprint = 0, first_cycle = 0, last_cycle = 0;
    unsigned refusals = 0, attempts = 0;
  };
  using key = std::pair<unsigned,unsigned>; // existing owner/warp UID, M/V
  enum status { Allow, Refuse, Invalid };
  std::map<key,offer> live;
  uint64_t presented=0, rejected=0, natural_waits=0, accepted=0; // O
  status present(key k, uint64_t fingerprint, uint64_t cycle) {
    auto found=live.find(k);
    if (found==live.end()) {
      offer value; value.fingerprint=fingerprint;
      value.first_cycle=value.last_cycle=cycle;
      // Host-global UIDs and arrival cycles vary with worker scheduling.
      // Use the owner-local offer ordinal so paired modes inject equal stalls.
      uint32_t random=k.first*0x9e3779b9u+uint32_t(presented)*0x85ebca6bu;
      random^=random<<13; random^=random>>17; random^=random<<5;
      value.refusals=1+random%7;
      found=live.emplace(k,value).first; ++presented;
    }
    auto &value=found->second;
    if (value.fingerprint!=fingerprint || cycle<value.last_cycle ||
        (value.attempts && cycle==value.last_cycle)) return Invalid;
    value.last_cycle=cycle;
    if (++value.attempts<=value.refusals) { ++rejected; return Refuse; }
    return Allow;
  }
  bool wait(key k) {
    const auto found=live.find(k);
    if (found==live.end() || found->second.attempts<=found->second.refusals) return false;
    ++natural_waits; return true;
  }
  bool accept(key k, uint64_t fingerprint, uint64_t cycle) {
    const auto found=live.find(k);
    if (found==live.end() || found->second.fingerprint!=fingerprint ||
        found->second.last_cycle!=cycle || found->second.attempts<=found->second.refusals) return false;
    live.erase(found); ++accepted; return true;
  }
};
}}
#endif
