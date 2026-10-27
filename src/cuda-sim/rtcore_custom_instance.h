#ifndef RTCORE_CUSTOM_INSTANCE_H
#define RTCORE_CUSTOM_INSTANCE_H

#include "rtcore_v05_instance_timing_driver.h"

namespace rtcore {
namespace custom_compute {

// Explicit candidate evaluator for the existing single-compute Instance driver.
// Evaluates a private component instance to determine output and first-ready
// latency. It does not advance GPU time or touch memory/RC/control. The driver
// schedules that latency and holds its compute credit under post backpressure.
// This is valid only for one system compute owner, not Node's concurrent work.
bool evaluate_instance_enter(const v05::typed_instance::enter_input_v0 &input,
                             v05::instance_timing::enter_evaluation_v1 *output,
                             void *unused);

// Prepare-only mode uses the same physical Instance resource, scheduled by its
// normal driver. Input consists of the Context B ray; no matrix is consumed.
bool evaluate_instance_prepare(const v05::typed_instance::enter_input_v0 &,
                              v05::instance_timing::enter_evaluation_v1 *, void *);

}  // namespace custom_compute
}  // namespace rtcore
#endif
