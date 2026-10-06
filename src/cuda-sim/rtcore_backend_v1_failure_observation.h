#ifndef RTCORE_BACKEND_V1_FAILURE_OBSERVATION_H
#define RTCORE_BACKEND_V1_FAILURE_OBSERVATION_H
#include "rtcore_backend_v1_resource_observation.h"
namespace rtcore { namespace backend_v1 { namespace pmu_v2 {
// O/V only: frozen *logical* responsibility inventory at fail-fast. Resources
// alias one another; summing these rows is not a physical buffer/cost estimate.
// This is neither drain, cancellation, isolation nor successful reclamation.
struct failure_inventory {
  resource_snapshot resources;
  unsigned covered=0;
  bool valid=true;
  explicit failure_inventory(const resource_snapshot &snapshot):resources(snapshot) {
    for(const auto &r:resources.facts) {
      if(!r.covered) continue;
      ++covered;
      if(r.invalid || !r.capacity || r.live+unsigned(r.prebooked)>r.capacity ||
         r.released>r.acquired || r.acquired-r.released!=r.live) valid=false;
    }
  }
};
}}}
#endif
