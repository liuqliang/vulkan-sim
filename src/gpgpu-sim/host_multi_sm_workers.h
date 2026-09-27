#ifndef HOST_MULTI_SM_WORKERS_H
#define HOST_MULTI_SM_WORKERS_H

#include <stdint.h>
#include <stdio.h>

#include <functional>

// Default-off persistent host workers for multi-SM bring-up.  The first
// qualification mode executes cluster tasks on worker threads while retaining
// the legacy cluster order with one ordered turn token.
namespace host_multi_sm_workers {

struct global_instruction_commit {
  global_instruction_commit()
      : delta(0), proposals(0), last_sid(0), has_proposals(false) {}

  uint64_t delta;
  uint64_t proposals;
  unsigned last_sid;
  bool has_proposals;
};

extern const bool g_enabled;
inline bool enabled() { return g_enabled; }

unsigned worker_count();
void reset();
global_instruction_commit run_ordered(
    unsigned task_count, const std::function<void(unsigned)> &task);
bool propose_global_instruction_delta(unsigned sid, unsigned active_count);
void report(FILE *output);

}  // namespace host_multi_sm_workers

#endif
