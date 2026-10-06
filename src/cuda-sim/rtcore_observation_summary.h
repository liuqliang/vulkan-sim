#ifndef RTCORE_OBSERVATION_SUMMARY_H
#define RTCORE_OBSERVATION_SUMMARY_H
// Called on the simulator worker before the kernel-limit _Exit path, after
// the preceding kernel completed. Emits observations only; no teardown.
void rtcore_emit_observations_before_process_stop();
// Host-process stop only: keep the completed stream pending until observations
// are flushed, so renderer exit/atexit cannot race the simulator worker.
[[noreturn]] void rtcore_stop_after_kernel_limit(unsigned limit);
#endif
