#ifndef HOST_MULTI_SM_WORKERS_H
#define HOST_MULTI_SM_WORKERS_H

#include <stdint.h>
#include <stdio.h>

#include <functional>

// Default-off persistent host workers for multi-SM bring-up.  The first
// qualification mode executes cluster tasks on worker threads while retaining
// the legacy cluster order with one ordered turn token.
namespace host_multi_sm_workers {

extern const bool g_enabled;
inline bool enabled() { return g_enabled; }

unsigned worker_count();
void reset();
void run_ordered(unsigned task_count,
                 const std::function<void(unsigned)> &task);
void report(FILE *output);

}  // namespace host_multi_sm_workers

#endif
