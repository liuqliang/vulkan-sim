#ifndef RTCORE_BACKEND_V1_L1_SERVICE_OBSERVATION_H
#define RTCORE_BACKEND_V1_L1_SERVICE_OBSERVATION_H
#include <array>
#include <cstdint>
#include <limits>
#include "rtcore_backend_v1_service_observation.h"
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
using l1_service_snapshot=service_snapshot<L1ServiceCount>;
using l1_service_observer=service_observer<L1ServiceCount>;
}}}
// Diagnostic readonly cross-layer view. Missing models remain uncovered.
extern "C" void rtcore_backend_observe_l1_services(unsigned owner,
  rtcore::backend_v1::pmu_v2::l1_service_snapshot *snapshot);
#endif
