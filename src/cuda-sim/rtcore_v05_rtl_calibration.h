#ifndef RTCORE_V05_RTL_CALIBRATION_H
#define RTCORE_V05_RTL_CALIBRATION_H
#include <cstdlib>
#include <cstring>
#include "rtcore_v05_node_timing_driver.h"
#include "rtcore_v05_instance_timing_driver.h"
#include "rtcore_v05_primitive_timing_driver.h"
#include "rtcore_v05_complex_stack_timing.h"
namespace rtcore { namespace v05 { namespace rtl_calibration {
// Explicit, reversible compute-unit projection. Does not claim full RTL resource equivalence.
inline bool enabled() {
  const char *v = std::getenv("VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION");
  return v && std::strcmp(v, "1") == 0;
}
inline void apply(node_timing::config_v0 &c) {
  if (!enabled()) return;
  c.node_unit_count=1; c.node_latency=50; c.node_initiation_interval=18;
  c.node_issue_width=1; c.pipeline_capacity=3; c.result_commit_capacity=3;
  c.result_commit_width=1; c.operation_credit_capacity=3; c.return_restore_latency=1;
}
inline void apply(instance_timing::config_v0 &c) {
  if (!enabled()) return;
  c.instance_unit_count=1; c.instance_latency=38; c.instance_initiation_interval=39;
  c.instance_issue_width=1; c.pipeline_capacity=1;
}
inline void apply(primitive_timing::config_v0 &c) {
  if (!enabled()) return;
  c.primitive_unit_count=1; c.primitive_first_batch_latency=63;
  c.primitive_batch_width=1; c.primitive_batch_interval=1; c.primitive_issue_width=1;
  c.primitive_initiation_interval=65; c.pipeline_capacity=1; c.elastic_pipeline=1;
}
inline void apply(complex_stack_timing::config_v1 &c) {
  if (!enabled()) return;
  c.unit_count=1; c.latency=3; c.initiation_interval=1; c.issue_width=1;
  c.pipeline_capacity=4; c.rtl_operation_timing=1;
}
}}}
#endif
