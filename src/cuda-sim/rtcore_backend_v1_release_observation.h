#ifndef RTCORE_BACKEND_V1_RELEASE_OBSERVATION_H
#define RTCORE_BACKEND_V1_RELEASE_OBSERVATION_H
#include "rtcore_backend_v1_pmu_probe.h"
#include "rtcore_backend_v1_node_schedule.h"

namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// O-only helpers. Inputs are frozen views of native owners/service calendars,
// not inferred reservations, another selector invocation, or hardware fields.
inline void add_release_reason(input_gate_snapshot::holder &h, leaf reason,
                               uint64_t physical_key=0) {
  if(h.reason_count==h.reasons.size()) {h.missing|=Budget;return;}
  h.reason_keys[h.reason_count]=physical_key;
  h.reasons[h.reason_count++]=reason;
}
struct private_release_view {
  bool position_blocked=false,live=false,visible=false,port_blocked=false;
  bool accepted_write=false;
  uint64_t write_due=0;
};
inline input_gate_snapshot::holder private_release(const private_release_view &v,
                                                  uint64_t cycle) {
  input_gate_snapshot::holder h;
  if(v.position_blocked) {
    if(!v.live || !v.visible) add_release_reason(h,ControlService);
    else if(v.accepted_write && cycle<v.write_due)
      add_release_reason(h,PrivateWriteService,(uint64_t{1}<<60)|(uint64_t{3}<<32));
    else h.missing|=HookMissing; // No original grant/refusal fact yet.
  }
  if(v.port_blocked)
    add_release_reason(h,ResultCapturePort,(uint64_t{1}<<60)|(uint64_t{4}<<32));
  if(!v.position_blocked&&!v.port_blocked) h.missing|=HookMissing;
  return h;
}
inline input_gate_snapshot::holder node_execution_release(const node_schedule &s,
                                                          unsigned id,uint64_t cycle) {
  input_gate_snapshot::holder h;
  const auto &p=s.at(id);
  if(p.state==node_schedule::free) {
    // Caller only uses this for an unavailable pool: native reuse exclusion.
    add_release_reason(h,ControlService);return h;
  }
  if(p.state==node_schedule::waiting_raw || p.state==node_schedule::result_held) {
    h.missing|=HookMissing;return h; // Caller attaches real read/payload owners.
  }
  if(p.state==node_schedule::raw_held) {
    add_release_reason(h,cycle<s.numeric_available_cycle() ? NumericII : ControlService);
    return h;
  }
  // Numeric and the integer fragments can progress concurrently. Each is a
  // necessary completion, so preserve both dependencies, never just the first.
  if(cycle<p.numeric_done) add_release_reason(h,NumericService);
  if(!p.prep_done || p.final_started) add_release_reason(h,LocalPostService);
  else if(cycle>=p.numeric_done) {
    if(!p.final_inputs_ready) h.missing|=HookMissing;
    else if(s.active_fragment()!=node_schedule::idle)
      add_release_reason(h,LocalPostService);
    else add_release_reason(h,ControlService); // Native final/reuse service edge.
  }
  return h;
}
}}}
#endif
