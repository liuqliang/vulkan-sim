// Required software execution must not enable unrelated RT backend experiments.
#include "../src/cuda-sim/rtcore_simulator_profile.h"
#include "../src/cuda-sim/sm_local_resources.h"
#include <cassert>
int main() {
  using namespace rtcore::simulator_profile;
  assert(sm_local_params_enabled() && gpu_descriptors_enabled());
  assert(sm_dispatch_instructions_enabled() && sm_dispatch_calls_enabled());
  assert(sm_anyhit_calls_enabled() && sm_intersection_calls_enabled());
  assert(sm_attribute_instructions_enabled() && sm_object_instructions_enabled());
  assert(sm_context_instructions_enabled() && sm_callable_calls_enabled());
  assert(sm_report_body_instructions_enabled() && sm_report_instructions_enabled());
  assert(sm_continuation_lsu_enabled() && sm_local_resources::capacity_check_enabled());
  assert(production_configuration_valid());
  assert(!field_lifetimes_enabled() && !node_schedule_enabled());
  assert(!bounded_memory_reads_enabled() && !common_lsu_response_enabled());
  assert(!shared_l1_bank_ingress_enabled());
}
